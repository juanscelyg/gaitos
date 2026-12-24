# Copyright 2026 Juan S. Cely G.
# Licensed under the Apache License, Version 2.0 (see LICENSE)
"""Velocity tracking (cmd_vel) in MJX with the gaitos robot model.

What gaitos does at run time is reproduced here:
 - the MJCF of gaitos_mujoco, with only the foot-ground contacts (the feet of the backend
   file: geoms, or all the collision geoms of a body; a fall is detected by the base height and
   tilt instead);
 - the joint PD of gaitos (PdPassthrough + MujocoHardware): q* clamped to the URDF position
   limits (minus the position_margin of the actuators), tau = kp (q* - q) - kd dq clamped to the
   actuator range and to the URDF effort, applied every physics step; the joints that are not the policy's are
   held as gaitos holds them: the robot joints in default_pose with the `gains` of the policy
   (PolicyController), the model joints gaitos does not know where they start with the
   hold_gains of the backend (MujocoHardware);
 - the PolicyController: observation terms with the same definitions, scales and clipping, and
   the target q* = default + action_scale * clip(action) held for control_dt. With
   randomization.action_delay [s] (a range, per episode, rounded to physics steps) the previous
   target is kept that long into each control step (latency of the robot).
 - external joints (joint_targets, arm_sdk): with env.external_joints, groups of policy joints
   (an arm) are driven from outside now and then, as gaitos does over a controller: a setpoint
   moving to random targets at a limited speed replaces the policy target, handed back blended
   over release_time; the observation term external_joints tells the policy (0..1 per joint).
"""
import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.envs.base import Env, State
from mujoco import mjx

REWARDS = ('tracking_lin_vel', 'tracking_ang_vel', 'lin_vel_z', 'ang_vel_xy', 'orientation',
           'torques', 'action_rate', 'joint_acc', 'feet_air_time', 'stand_still', 'pose', 'alive',
           'feet_slip', 'feet_distance', 'feet_phase', 'arm_swing', 'gait_reference', 'energy',
           'base_height', 'gait_symmetry', 'termination')


def mirror_map(joints):
    """(index, sign) of the mirror of each joint: left_* <-> right_*, with the sign flipped for
    roll and yaw joints (the mirror about the sagittal plane), e.g. waist_yaw -> -waist_yaw"""
    index, sign = [], []
    for j in joints:
        other = (j.replace('left_', 'right_', 1) if j.startswith('left_') else
                 j.replace('right_', 'left_', 1) if j.startswith('right_') else j)
        if other not in joints:
            raise ValueError(f'gait_symmetry: no mirror joint {other} of {j} in policy.joints')
        index.append(joints.index(other))
        sign.append(-1.0 if ('_roll' in j or '_yaw' in j) else 1.0)
    return np.array(index), np.array(sign)


def quat_to_mat(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return jp.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def foot_geoms(model, robot):
    """[[geom ids] per foot]: the named geoms and the collision geoms of the named bodies"""
    out = []
    for name, foot in robot.feet.items():
        ids = []
        for g in foot['geoms']:
            i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g)
            if i < 0:
                raise ValueError(f'foot {name}: no geom {g} in {robot.mjcf}')
            ids.append(i)
        for b in foot['bodies']:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)
            if bid < 0:
                raise ValueError(f'foot {name}: no body {b} in {robot.mjcf}')
            ids += [i for i in range(model.ngeom) if model.geom_bodyid[i] == bid and
                    (model.geom_contype[i] or model.geom_conaffinity[i])]
        if not ids:
            raise ValueError(f'foot {name}: no collision geoms')
        out.append(ids)
    return out


def training_model(spec):
    """MjModel of the gaitos MJCF for MJX: no meshes, only foot-ground contacts, sim_dt; and
    the foot geoms ([[geom ids] per foot])"""
    robot = spec.robot
    ms = mujoco.MjSpec.from_file(robot.mjcf)
    for g in list(ms.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            ms.delete(g)
    for m in list(ms.meshes):
        ms.delete(m)
    ms.option.timestep = float(spec.env['sim_dt'])
    # Joints without an actuator (the fingers of the R1 Dex3-1 model, which gaitos holds where
    # they start): welded, their bodies keep their mass
    actuated = {a.target for a in ms.actuators}
    for j in list(ms.joints):
        if j.type != mujoco.mjtJoint.mjJNT_FREE and j.name not in actuated:
            ms.delete(j)
    model = ms.compile()
    feet = foot_geoms(model, robot)
    in_feet = {g for geoms in feet for g in geoms}
    floors = []
    for i in range(model.ngeom):
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE:
            model.geom_contype[i], model.geom_conaffinity[i] = 1, 0
            floors.append(i)
        elif i in in_feet:
            model.geom_contype[i], model.geom_conaffinity[i] = 0, 1
        else:
            model.geom_contype[i], model.geom_conaffinity[i] = 0, 0
    if not floors:
        raise ValueError(f'{robot.mjcf}: no ground plane')
    return model, feet


def bottom_offset(model, g):
    """Height of the centre of a geom over its lowest point, upright (sphere, capsule: radius;
    box: half height)"""
    if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
        return float(model.geom_size[g, 2])
    return float(model.geom_size[g, 0])


class JoystickEnv(Env):
    def __init__(self, spec):
        self.spec = spec
        e = spec.env
        self.mj_model, foot_geom_ids = training_model(spec)
        self.sys = mjx.put_model(self.mj_model)
        m = self.mj_model
        self.dt = spec.control_dt
        self.n_substeps = int(round(self.dt / e['sim_dt']))
        if abs(self.n_substeps * e['sim_dt'] - self.dt) > 1e-9:
            raise ValueError(f'1 / rate ({self.dt}) is not a multiple of sim_dt ({e["sim_dt"]})')
        if m.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError('the first joint of the model must be the free joint of the base')

        jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in spec.joints]
        missing = [j for j, i in zip(spec.joints, jids) if i < 0]
        if missing:
            raise ValueError(f'joints not in {spec.robot.mjcf}: {missing}')
        act_of = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)
                  if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT}
        no_act = [j for j, i in zip(spec.joints, jids) if i not in act_of]
        if no_act:
            raise ValueError(f'joints without an actuator: {no_act}')
        acts = [act_of[i] for i in jids]
        self.qadr = jp.array([m.jnt_qposadr[i] for i in jids])
        self.dadr = jp.array([m.jnt_dofadr[i] for i in jids])
        self.act = jp.array(acts)

        urdf = spec.robot.limits

        def gear_limit(acts, names=None):
            gear = np.array([m.actuator_gear[a, 0] for a in acts])
            limit = np.array([m.actuator_ctrlrange[a, 1] * gear[k] if m.actuator_ctrllimited[a] else 1e6
                              for k, a in enumerate(acts)])
            if names:    # gaitos clamps the torque to the URDF effort too (R1: 60 Nm hips, knees)
                effort = np.array([urdf.get(n, (0, 0, 0.0))[2] for n in names])
                limit = np.where(effort > 0, np.minimum(limit, effort), limit)
            return jp.array(gear), jp.array(limit)
        self.gear, self.tau_limit = gear_limit(acts, spec.joints)
        margin = spec.robot.position_margin
        self.q_lo = jp.array([urdf[j][0] + margin if j in urdf else -1e9 for j in spec.joints])
        self.q_hi = jp.array([urdf[j][1] - margin if j in urdf else 1e9 for j in spec.joints])

        # Held joints: the other robot joints (default_pose, policy gains) and the actuated model
        # joints that are not robot joints (where they start, backend hold_gains)
        hold_j, hold_q, hold_kp, hold_kd, hold_names = [], [], [], [], []
        for j, q, kp, kd in zip(spec.hold_joints, spec.hold_q, spec.hold_kp, spec.hold_kd):
            i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            if i >= 0 and i in act_of:          # e.g. the R1 head is not in the MuJoCo model
                hold_j.append(i)
                hold_names.append(j)
                hold_q.append(q)
                hold_kp.append(kp)
                hold_kd.append(kd)
        known = set(spec.robot.joints)
        for i, a in sorted(act_of.items()):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i)
            if name not in known:
                hold_j.append(i)
                hold_names.append(name)
                hold_q.append(float(m.qpos0[m.jnt_qposadr[i]]))
                hold_kp.append(spec.robot.hold_gains[0])
                hold_kd.append(spec.robot.hold_gains[1])
        self.hold_qadr = jp.array([m.jnt_qposadr[i] for i in hold_j], dtype=jp.int32)
        self.hold_dadr = jp.array([m.jnt_dofadr[i] for i in hold_j], dtype=jp.int32)
        self.hold_act = jp.array([act_of[i] for i in hold_j], dtype=jp.int32)
        self.hold_q = jp.array(hold_q)
        self.hold_kp, self.hold_kd = jp.array(hold_kp), jp.array(hold_kd)
        self.hold_gear, self.hold_limit = gear_limit([act_of[i] for i in hold_j], hold_names)

        self.base_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, spec.robot.base_body)
        # Feet: [n_feet, max geoms] (padded with the first geom of the foot), the body of each
        width = max(len(g) for g in foot_geom_ids)
        self.feet = jp.array([g + [g[0]] * (width - len(g)) for g in foot_geom_ids])
        self.feet_offset = jp.array([[bottom_offset(m, i) for i in g + [g[0]] * (width - len(g))]
                                     for g in foot_geom_ids])
        self.foot_body = jp.array([int(m.geom_bodyid[g[0]]) for g in foot_geom_ids])
        self.n_feet = len(foot_geom_ids)
        all_feet = [i for g in foot_geom_ids for i in g]
        self.friction_geoms = jp.array(all_feet + [i for i in range(m.ngeom)
                                                   if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE])
        gait = e.get('gait', {})
        offsets = gait.get('offsets', [0.0] * self.n_feet)
        if len(offsets) != self.n_feet:
            raise ValueError(f'env.gait.offsets: {len(offsets)} values for {self.n_feet} feet')
        self.gait_offsets = jp.array(offsets)
        self.gait_duty = float(gait.get('duty', 0.5))
        self.swing_height = float(gait.get('swing_height', 0.08))
        self.phase_period = float(spec.policy.get('phase_period', 0.5))
        pw = spec.rewards.get('pose_weights')
        self.pose_weights = jp.array(np.ones(len(spec.joints)) if pw is None else
                                     np.broadcast_to(np.asarray(pw, dtype=float), (len(spec.joints),)))
        # Arm swing: each [arm joint, leg joint] pair moves in opposition, dq_arm = -gain * dq_leg
        # (joint velocities: shoulder pitch against the hip pitch of the same side). Velocities, not
        # offsets from the default pose: with offsets a fixed posture (hips bent forward, arms held
        # back) earns the whole reward without swinging, and that is what a policy learned.
        sw = e.get('arm_swing', {}) or {}
        pairs = sw.get('pairs', [])
        bad = [j for pair in pairs for j in pair if j not in spec.joints]
        if bad:
            raise ValueError(f'env.arm_swing.pairs: not in policy.joints: {bad}')
        self.swing_arm = jp.array([spec.joints.index(a) for a, _ in pairs], dtype=jp.int32)
        self.swing_leg = jp.array([spec.joints.index(l) for _, l in pairs], dtype=jp.int32)
        self.swing_gain = float(sw.get('gain', 1.0))
        self.swing_sigma = float(sw.get('sigma', 1.0))
        # Gait reference: joint trajectories on the gait phase of each foot (hip, knee, shoulder
        # pitch of each side, in the order of the feet), about the default pose
        gr = e.get('gait_reference', {}) or {}
        ref_j = [j for k in ('hip', 'knee', 'shoulder') for j in gr.get(k, [])]
        bad = [j for j in ref_j if j not in spec.joints]
        if bad:
            raise ValueError(f'env.gait_reference: not in policy.joints: {bad}')
        for k in ('hip', 'knee', 'shoulder'):
            if gr and len(gr.get(k, [])) != self.n_feet:
                raise ValueError(f'env.gait_reference.{k}: one joint per foot ({self.n_feet})')
        self.ref_on = bool(gr)
        if self.ref_on:
            self.ref_hip = jp.array([spec.joints.index(j) for j in gr['hip']], dtype=jp.int32)
            self.ref_knee = jp.array([spec.joints.index(j) for j in gr['knee']], dtype=jp.int32)
            self.ref_shoulder = jp.array([spec.joints.index(j) for j in gr['shoulder']], dtype=jp.int32)
            self.ref_hip_gain = float(gr.get('hip_gain', 0.4))
            self.ref_hip_max = float(gr.get('hip_max', 0.3))
            self.ref_knee_swing = float(gr.get('knee_swing', 0.4))
            self.ref_shoulder_ratio = float(gr.get('shoulder_ratio', 1.0))
            self.ref_shoulder_min = float(gr.get('shoulder_min', 0.0))
            self.ref_sigma = float(gr.get('sigma', 0.05))
            self.ref_walking_only = bool(gr.get('walking_only', False))
        self.base_height_target = float(e.get('base_height_target', 0.0))
        # Gait symmetry: q(t) against the mirror of q(t - phase_period / 2), walking straight
        self.sym_lag = 0
        if spec.rewards.get('gait_symmetry', 0.0):
            self.sym_lag = max(1, int(round(0.5 * self.phase_period / self.dt)))
            mi, ms_ = mirror_map(list(spec.joints))
            self.mirror_index, self.mirror_sign = jp.array(mi), jp.array(ms_)

        self.default_q = jp.array(spec.default_q)
        self.action_scale = jp.array(spec.action_scale)
        self.kp, self.kd = jp.array(spec.kp), jp.array(spec.kd)
        self.max_command = jp.array(spec.max_command)
        q0 = np.array(m.qpos0)
        q0[0:3] = [0.0, 0.0, e['init_height']]
        q0[3:7] = [1.0, 0.0, 0.0, 0.0]
        q0[np.array(self.qadr)] = spec.default_q
        if len(hold_j):
            q0[np.array(self.hold_qadr)] = hold_q
        self.init_q = jp.array(q0)
        c = e['command']
        self.cmd_lo = jp.array([c['vx'][0], c['vy'][0], c['wz'][0]])
        self.cmd_hi = jp.array([c['vx'][1], c['vy'][1], c['wz'][1]])
        self.resample_steps = max(1, int(round(c.get('resample_time', 10.0) / self.dt)))
        r = e.get('randomization', {})
        self.push_steps = int(round(r.get('push_interval', 0.0) / self.dt))
        delay = r.get('action_delay', [0.0, 0.0])
        self.delay_steps = (int(round(delay[0] / e['sim_dt'])), int(round(delay[1] / e['sim_dt'])))
        if not 0 <= self.delay_steps[0] <= self.delay_steps[1] <= self.n_substeps:
            raise ValueError(f'randomization.action_delay {delay}: within [0, 1 / rate]')
        self.push_velocity = float(r.get('push_velocity', 0.0))
        self.noise = e.get('noise', {})

        # External joints: groups (e.g. an arm) of policy joints driven from outside at times
        x = e.get('external_joints', {}) or {}
        groups = x.get('groups', [])
        bad = [j for g in groups for j in g if j not in spec.joints]
        if bad:
            raise ValueError(f'env.external_joints.groups: not in policy.joints: {bad}')
        member = np.zeros((max(len(groups), 1), len(spec.joints)))
        for k, g in enumerate(groups):
            member[k, [spec.joints.index(j) for j in g]] = 1.0
        self.ext_member = jp.array(member)                      # [groups, joints]
        self.ext_groups = len(groups)
        self.ext_probability = float(x.get('probability', 0.0))
        to_steps = lambda r_: (max(1, int(round(r_[0] / self.dt))), max(1, int(round(r_[1] / self.dt))))
        self.ext_interval = to_steps(x.get('interval', [2.0, 5.0]))          # on/off draws
        self.ext_target_interval = to_steps(x.get('target_interval', [0.5, 2.0]))
        self.ext_speed = tuple(float(v) for v in x.get('speed', [0.5, 4.0]))  # [rad/s]
        self.ext_release = float(x.get('release_time', 0.2))                 # [s], as gaitos

    # Brax interface
    @property
    def observation_size(self):
        return self.spec.observation_size

    @property
    def action_size(self):
        return len(self.spec.joints)

    @property
    def backend(self):
        return 'mjx'

    def _sample_command(self, rng):
        """vx, vy, wz uniform in their ranges; with zero_probability all 0, with turn_probability
        only wz (turning in place, at least min_turn) and with lateral_probability only vy (at
        least min_lateral): drawn independently, those pure commands are rare"""
        c = self.spec.env['command']
        k1, k2 = jax.random.split(rng)
        cmd = jax.random.uniform(k1, (3,), minval=self.cmd_lo, maxval=self.cmd_hi)
        u = jax.random.uniform(k2)
        p_zero = c.get('zero_probability', 0.0)
        p_turn = p_zero + c.get('turn_probability', 0.0)
        p_lat = p_turn + c.get('lateral_probability', 0.0)
        at_least = lambda x, m: jp.where(x < 0.0, -1.0, 1.0) * jp.maximum(jp.abs(x), m)
        turn = jp.array([0.0, 0.0, at_least(cmd[2], c.get('min_turn', 0.0))])
        lateral = jp.array([0.0, at_least(cmd[1], c.get('min_lateral', 0.0)), 0.0])
        return jp.where(u < p_zero, jp.zeros(3), jp.where(u < p_turn, turn,
                        jp.where(u < p_lat, lateral, cmd)))

    def gait_reference(self, phase, cmd, moving):
        """Offsets from the default pose of the hip, knee and shoulder pitch of each foot's side
        on its gait phase: in swing (phase < 1 - duty) the hip goes from behind (+A) to the front
        (-A; hip pitch < 0: forward) and the knee bends up to knee_swing and back; in stance the hip
        goes back to +A. A = hip_gain * vx, at most hip_max (walking backwards: the other way). The
        shoulder swings against the hip of its side, ratio * A, at least shoulder_min walking."""
        swing = 1.0 - self.gait_duty
        in_swing = phase < swing
        u = jp.where(in_swing, phase / swing, (phase - swing) / self.gait_duty)
        unit = jp.where(in_swing, jp.cos(jp.pi * u), -jp.cos(jp.pi * u))
        amp = jp.clip(self.ref_hip_gain * cmd[0], -self.ref_hip_max, self.ref_hip_max)
        walking = jp.abs(cmd[0]) > 0.1
        amp_s = jp.sign(amp) * jp.maximum(self.ref_shoulder_ratio * jp.abs(amp),
                                          self.ref_shoulder_min * walking)
        hip = amp * unit
        knee = self.ref_knee_swing * jp.where(in_swing, jp.sin(jp.pi * u), 0.0) * moving
        shoulder = -amp_s * unit
        return hip, knee, shoulder

    def gait_reference_reward(self, q, phase, cmd, moving, own):
        """exp(-mean squared error to the gait reference / sigma), the joints driven from
        outside left out; with walking_only, 0 when moving with |vx| <= 0.1"""
        hip, knee, shoulder = self.gait_reference(phase, cmd, moving)
        idx = jp.concatenate([self.ref_hip, self.ref_knee, self.ref_shoulder])
        ref = self.default_q[idx] + jp.concatenate([hip, knee, shoulder])
        m = own[idx]
        err = jp.sum(m * jp.square(q[idx] - ref)) / jp.maximum(jp.sum(m), 1.0)
        r = jp.exp(-err / self.ref_sigma)
        if self.ref_walking_only:
            # 0 while moving without walking (turning in place, side steps): the reference has no
            # step for them and would pin the hips to the default pose
            r = r * ((jp.abs(cmd[0]) > 0.1) | jp.logical_not(moving))
        return r

    def reset(self, rng):
        rng, k_q, k_cmd, k_kp, k_kd, k_obs, k_delay = jax.random.split(rng, 7)
        n = self.action_size
        jn = self.spec.env.get('init_noise', {}).get('joint_pos', 0.0)
        qpos = self.init_q.at[self.qadr].add(jax.random.uniform(k_q, (n,), minval=-jn, maxval=jn))
        data = mjx.make_data(self.sys).replace(qpos=qpos, qvel=jp.zeros(self.sys.nv))
        data = mjx.forward(self.sys, data)
        r = self.spec.env.get('randomization', {})
        kps, kds = r.get('kp_scale', [1.0, 1.0]), r.get('kd_scale', [1.0, 1.0])
        info = {
            'rng': rng,
            'command': self._sample_command(k_cmd),
            'last_act': jp.zeros(n),
            'step': jp.array(0, dtype=jp.int32),
            'feet_air_time': jp.zeros(self.n_feet),
            'last_contact': jp.zeros(self.n_feet, dtype=bool),
            'kp': self.kp * jax.random.uniform(k_kp, minval=kps[0], maxval=kps[1]),
            'kd': self.kd * jax.random.uniform(k_kd, minval=kds[0], maxval=kds[1]),
            'delay': jax.random.randint(k_delay, (), self.delay_steps[0], self.delay_steps[1] + 1),
            'last_target': self.default_q,
            'last_dq': jp.zeros(n),
            'q_hist': jp.tile(self.default_q, (max(self.sym_lag, 1), 1)),
            # external_joints: 1 for a policy joint driven by an external target (joint_targets,
            # arm_sdk in gaitos), 0 otherwise
            'external': jp.zeros(n),
            'ext_on': jp.zeros(max(self.ext_groups, 1), dtype=bool),
            'ext_weight': jp.zeros(max(self.ext_groups, 1)),
            'ext_timer': jp.ones(max(self.ext_groups, 1), dtype=jp.int32),
            'ext_target_timer': jp.ones(max(self.ext_groups, 1), dtype=jp.int32),
            'ext_setpoint': self.default_q,
            'ext_target': self.default_q,
            'ext_speed': jp.ones(n),
        }
        obs = self.observation(data, info, k_obs)
        metrics = {f'reward/{k}': jp.zeros(()) for k in REWARDS}
        return State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def base_frame(self, data):
        rot = quat_to_mat(data.qpos[3:7])
        v_body = rot.T @ data.qvel[0:3]
        w_body = data.qvel[3:6]       # free joint: angular velocity in the body frame
        gravity = rot.T @ jp.array([0.0, 0.0, -1.0])
        return v_body, w_body, gravity

    def observation(self, data, info, rng):
        """The PolicyController observation (gaitos_policy), with training noise"""
        spec = self.spec
        v, w, g = self.base_frame(data)
        q = data.qpos[self.qadr] - self.default_q
        dq = data.qvel[self.dadr]
        t = info['step'] * self.dt
        phase = 2 * jp.pi * t / spec.policy.get('phase_period', 0.5)
        values = {
            'base_lin_vel': v, 'base_ang_vel': w, 'projected_gravity': g,
            'velocity_command': jp.clip(info['command'], -self.max_command, self.max_command),
            'joint_pos': q, 'joint_vel': dq, 'last_action': info['last_act'],
            'gait_phase': jp.array([jp.sin(phase), jp.cos(phase)]),
            'external_joints': info['external'],
        }
        parts = []
        keys = jax.random.split(rng, len(spec.terms))
        clip = float(spec.policy.get('clip_observations', 100.0))
        for (name, size, scale), k in zip(spec.terms, keys):
            x = values[name]
            n = float(self.noise.get(name, 0.0))
            if n > 0.0:
                x = x + jax.random.uniform(k, (size,), minval=-n, maxval=n)
            parts.append(jp.clip(x * jp.array(scale), -clip, clip))
        return jp.concatenate(parts)

    def external_step(self, info, policy_target, rng):
        """One control step of the external joints: each group is switched on (probability) or
        off at random intervals; on, a setpoint goes to random targets within the joint limits
        at a random speed (gaitos joint_targets), starting from the policy target; off, its
        weight falls to 0 over release_time. Returns the applied target and the new info"""
        G, n = self.ext_groups, self.action_size
        k_on, k_t, k_tt, k_tgt, k_sp = jax.random.split(rng, 5)
        timer = info['ext_timer'] - 1
        draw = timer <= 0
        on = jp.where(draw, jax.random.uniform(k_on, (G,)) < self.ext_probability, info['ext_on'])
        timer = jp.where(draw, jax.random.randint(k_t, (G,), *self.ext_interval), timer)
        started = on & ~info['ext_on'] & (info['ext_weight'] <= 0.0)
        member = self.ext_member > 0.0                                  # [G, n]
        started_j = jp.any(member & started[:, None], axis=0)
        setpoint = jp.where(started_j, policy_target, info['ext_setpoint'])
        # New random targets and speeds
        tt = info['ext_target_timer'] - 1
        new = (tt <= 0) | started
        tt = jp.where(new, jax.random.randint(k_tt, (G,), *self.ext_target_interval), tt)
        new_j = jp.any(member & new[:, None], axis=0)
        tgt = jp.where(new_j, jax.random.uniform(k_tgt, (n,), minval=self.q_lo, maxval=self.q_hi),
                       info['ext_target'])
        speed = jp.where(new_j, jax.random.uniform(k_sp, (n,), minval=self.ext_speed[0],
                                                   maxval=self.ext_speed[1]), info['ext_speed'])
        step = speed * self.dt
        setpoint = setpoint + jp.clip(tgt - setpoint, -step, step)
        # Weight: 1 while on, falling over release_time when handed back
        fall = self.dt / self.ext_release if self.ext_release > 0.0 else 1.0
        weight = jp.where(on, 1.0, jp.clip(info['ext_weight'] - fall, 0.0, 1.0))
        w_j = jp.max(self.ext_member * weight[:, None], axis=0)         # [n]
        return {'target': (1.0 - w_j) * policy_target + w_j * setpoint, 'external': w_j,
                'ext_on': on, 'ext_weight': weight, 'ext_timer': timer, 'ext_target_timer': tt,
                'ext_setpoint': setpoint, 'ext_target': tgt, 'ext_speed': speed}

    def step(self, state, action):
        spec, e, w = self.spec, self.spec.env, self.spec.rewards
        info = dict(state.info)
        rng, k_push, k_cmd, k_obs, k_ext = jax.random.split(info['rng'], 5)
        clip_a = float(spec.policy.get('clip_actions', 1.0))
        a = jp.clip(action, -clip_a, clip_a)
        # PolicyController clamps the target to the joint limits, PdPassthrough to the margin
        policy_target = jp.clip(self.default_q + self.action_scale * a, self.q_lo, self.q_hi)
        ext = self.external_step(info, policy_target, k_ext) if self.ext_groups else {}
        target = ext['target'] if ext else policy_target
        kp, kd = info['kp'], info['kd']
        prev_target, delay = info['last_target'], info['delay']

        def substep(d, i):
            q = d.qpos[self.qadr]
            dq = d.qvel[self.dadr]
            q_star = jp.where(i < delay, prev_target, target)
            tau = jp.clip(kp * (q_star - q) - kd * dq, -self.tau_limit, self.tau_limit)
            ctrl = d.ctrl.at[self.act].set(tau / self.gear)
            if self.hold_act.shape[0]:
                th = self.hold_kp * (self.hold_q - d.qpos[self.hold_qadr]) - self.hold_kd * d.qvel[self.hold_dadr]
                ctrl = ctrl.at[self.hold_act].set(jp.clip(th, -self.hold_limit, self.hold_limit) / self.hold_gear)
            d = d.replace(ctrl=ctrl)
            return mjx.step(self.sys, d), tau

        feet_before = state.pipeline_state.xpos[self.foot_body]
        data, taus = jax.lax.scan(substep, state.pipeline_state, jp.arange(self.n_substeps))
        tau = taus[-1]

        step = info['step'] + 1
        if self.push_steps > 0:
            kick = jax.random.uniform(k_push, (2,), minval=-self.push_velocity, maxval=self.push_velocity)
            push = jp.where(step % self.push_steps == 0, kick, jp.zeros(2))
            data = data.replace(qvel=data.qvel.at[0:2].add(push))

        v, wv, g = self.base_frame(data)
        q = data.qpos[self.qadr]
        dq = data.qvel[self.dadr]
        cmd = info['command']

        # Feet: in contact when the centre of a foot geom is near the ground (flat ground)
        geom_z = data.geom_xpos[self.feet, 2]                   # [n_feet, max geoms]
        contact = jp.min(geom_z, axis=1) < e['contact_height']
        clearance = jp.min(geom_z - self.feet_offset, axis=1)  # lowest point of each foot
        feet_vel = (data.xpos[self.foot_body] - feet_before) / self.dt
        contact_filt = contact | info['last_contact']
        first_contact = (info['feet_air_time'] > 0.0) & contact_filt
        air_time = info['feet_air_time'] + self.dt
        moving = jp.linalg.norm(cmd[:2]) + jp.abs(cmd[2]) > 0.1
        r_air = jp.sum((air_time - 0.1) * first_contact) * moving
        air_time = air_time * ~contact_filt

        fallen = (g[2] > -jp.cos(e['max_tilt'])) | (data.qpos[2] < e['min_base_height'])
        fallen = fallen | jp.any(jp.isnan(data.qpos))
        sigma = w.get('tracking_sigma', 0.25)

        # Gait phase (gait_phase of PolicyController): swing while the phase of a foot is below
        # 1 - duty, with a sine height profile; standing still, both feet down
        phase = jp.mod(step * self.dt / self.phase_period + self.gait_offsets, 1.0)
        swing = 1.0 - self.gait_duty
        z_des = jp.where(phase < swing, self.swing_height * jp.sin(jp.pi * phase / swing), 0.0) * moving
        if self.n_feet == 2:
            # Lateral distance between the feet in the heading frame: below min_feet_distance
            rot = quat_to_mat(data.qpos[3:7])
            yaw = jp.arctan2(rot[1, 0], rot[0, 0])
            d = data.xpos[self.foot_body[0]] - data.xpos[self.foot_body[1]]
            lateral = jp.abs(-jp.sin(yaw) * d[0] + jp.cos(yaw) * d[1])
            r_dist = jp.clip(e.get('min_feet_distance', 0.0) - lateral, 0.0, None)
        else:
            r_dist = jp.zeros(())
        # Joints driven from outside: out of the pose, symmetry, energy and arm swing terms (the
        # policy does not move them)
        own = 1.0 - (ext['external'] > 0.0) if ext else jp.ones(self.action_size)
        dev = jp.sum(own * self.pose_weights * jp.square(q - self.default_q))
        # Arm swing against the legs (velocities); energy; base not lower than the target
        if self.swing_arm.shape[0]:
            err = dq[self.swing_arm] + self.swing_gain * dq[self.swing_leg]
            ok = own[self.swing_arm]          # an arm driven from outside counts as swinging
            r_swing = jp.mean(ok * jp.exp(-jp.square(err) / self.swing_sigma) + (1.0 - ok))
        else:
            r_swing = jp.zeros(())
        r_ref = self.gait_reference_reward(q, phase, cmd, moving, own) if self.ref_on else jp.zeros(())
        q_hist = info['q_hist']
        if self.sym_lag:
            slot = step % self.sym_lag
            past = q_hist[slot]                       # q of sym_lag steps ago
            mirrored = self.mirror_sign * (past[self.mirror_index] - self.default_q[self.mirror_index]) + self.default_q
            straight = (jp.abs(cmd[0]) > 0.1) & (jp.abs(cmd[1]) < 0.1) & (jp.abs(cmd[2]) < 0.1)
            both = own * own[self.mirror_index]
            r_sym = jp.sum(both * jp.square(q - mirrored)) * straight * (step > self.sym_lag)
            q_hist = q_hist.at[slot].set(q)
        else:
            r_sym = jp.zeros(())
        terms = {
            'tracking_lin_vel': jp.exp(-jp.sum(jp.square(cmd[:2] - v[:2])) / sigma),
            'tracking_ang_vel': jp.exp(-jp.square(cmd[2] - wv[2]) / sigma),
            'lin_vel_z': jp.square(v[2]),
            'ang_vel_xy': jp.sum(jp.square(wv[:2])),
            'orientation': jp.sum(jp.square(g[:2])),
            'torques': jp.sum(jp.square(tau)),
            'action_rate': jp.sum(jp.square(a - info['last_act'])),
            'joint_acc': jp.sum(jp.square((dq - info['last_dq']) / self.dt)),
            'feet_air_time': r_air,
            'stand_still': dev * ~moving,
            'pose': dev,
            'alive': jp.ones(()),
            'feet_slip': jp.sum(contact * jp.sum(jp.square(feet_vel[:, :2]), axis=1)),
            'feet_distance': r_dist,
            'feet_phase': jp.exp(-jp.sum(jp.square(clearance - z_des)) / 0.01),
            'arm_swing': r_swing,
            'gait_reference': r_ref,
            'energy': jp.sum(own * jp.abs(tau * dq)),
            'base_height': jp.square(jp.clip(self.base_height_target - data.qpos[2], 0.0, None)),
            'gait_symmetry': r_sym,
            'termination': fallen.astype(jp.float32),
        }
        shaped = sum(w.get(k, 0.0) * terms[k] for k in REWARDS if k != 'termination')
        reward = jp.clip(shaped * self.dt, 0.0, 1e4) + w.get('termination', 0.0) * terms['termination']

        resample = step % self.resample_steps == 0
        info.update(
            rng=rng, last_act=a, last_target=target, last_dq=dq, step=step, q_hist=q_hist,
            **{k: v for k, v in ext.items() if k != 'target'}, feet_air_time=air_time, last_contact=contact,
            command=jp.where(resample, self._sample_command(k_cmd), cmd))
        obs = self.observation(data, info, k_obs)
        # Keep the metrics the Brax wrappers add (e.g. 'reward')
        metrics = {**state.metrics, **{f'reward/{k}': w.get(k, 0.0) * terms[k] for k in REWARDS}}
        reward = jp.nan_to_num(reward)
        return state.replace(pipeline_state=data, obs=obs, reward=reward,
                             done=fallen.astype(jp.float32), metrics=metrics, info=info)


def randomization_fn(env):
    """Brax randomization_fn(sys, rng), per environment: friction (feet and ground together, as
    MuJoCo takes the larger one of a contact), the mass of the base, of the bodies of
    randomization.body_mass and, if the spec gives them,
    the armature, damping and friction loss of the joints of the policy (absolute ranges, each
    joint on its own): the motor models differ between simulators and the robot (the R1 MJCF
    has armature 0.01, its Gazebo URDF none and 10 times the damping)"""
    r = env.spec.env.get('randomization', {})
    f_lo, f_hi = r.get('friction', [1.0, 1.0])
    m_lo, m_hi = r.get('base_mass', [0.0, 0.0])
    joint = {k: r[k] for k in ('armature', 'joint_damping', 'joint_friction') if k in r}
    # Added mass of named bodies, each on its own (e.g. the hands: {left_hand_palm_link: [lo, hi]})
    extra = r.get('body_mass', {}) or {}
    extra_ids, extra_lo, extra_hi = [], [], []
    for name, (lo, hi) in extra.items():
        b = mujoco.mj_name2id(env.mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
        if b < 0:
            raise ValueError(f'randomization.body_mass: no body {name} in {env.spec.robot.mjcf}')
        extra_ids.append(b)
        extra_lo.append(lo)
        extra_hi.append(hi)
    extra_ids, extra_lo, extra_hi = jp.array(extra_ids, dtype=jp.int32), jp.array(extra_lo), jp.array(extra_hi)
    field = {'armature': 'dof_armature', 'joint_damping': 'dof_damping', 'joint_friction': 'dof_frictionloss'}
    dofs = env.dadr

    def fn(sys, rng):
        @jax.vmap
        def sample(key):
            k1, k2, k3, k4 = jax.random.split(key, 4)
            mu = jax.random.uniform(k1, minval=f_lo, maxval=f_hi)
            mass = sys.body_mass.at[env.base_body].add(jax.random.uniform(k2, minval=m_lo, maxval=m_hi))
            if extra_ids.shape[0]:
                mass = mass.at[extra_ids].add(jax.random.uniform(
                    k4, (extra_ids.shape[0],), minval=extra_lo, maxval=extra_hi))
            out = {'geom_friction': sys.geom_friction.at[env.friction_geoms, 0].set(mu),
                   'body_mass': mass}
            for key_j, (name, (lo, hi)) in zip(jax.random.split(k3, max(1, len(joint))), joint.items()):
                v = jax.random.uniform(key_j, (dofs.shape[0],), minval=lo, maxval=hi)
                out[field[name]] = getattr(sys, field[name]).at[dofs].set(v)
            return out
        values = sample(rng)
        in_axes = jax.tree_util.tree_map(lambda _: None, sys)
        in_axes = in_axes.tree_replace({k: 0 for k in values})
        return sys.tree_replace(values), in_axes
    return fn
