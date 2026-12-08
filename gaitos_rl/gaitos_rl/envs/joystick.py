# Copyright 2026 Juan S. Cely G.
# Licensed under the Apache License, Version 2.0 (see LICENSE)
"""Velocity tracking (cmd_vel) in MJX with the gaitos robot model.

What gaitos does at run time is reproduced here:
 - the MJCF of gaitos_mujoco, with only the foot-ground contacts (MJX does not collide boxes
   and cylinders; a fall is detected by the base height and tilt instead);
 - the joint PD of gaitos (PdPassthrough + MujocoHardware): tau = kp (q* - q) - kd dq, clipped
   to the actuator range, applied every physics step;
 - the PolicyController: observation terms with the same definitions, scales and clipping, and
   the target q* = default + action_scale * clip(action) held for control_dt.
"""
import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.envs.base import Env, State
from mujoco import mjx

REWARDS = ('tracking_lin_vel', 'tracking_ang_vel', 'lin_vel_z', 'ang_vel_xy', 'orientation',
           'torques', 'action_rate', 'feet_air_time', 'stand_still', 'pose', 'termination')


def quat_to_mat(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return jp.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def training_model(spec):
    """MjModel of the gaitos MJCF for MJX: no meshes, only foot-ground contacts, sim_dt"""
    robot = spec.robot
    ms = mujoco.MjSpec.from_file(robot.mjcf)
    for g in list(ms.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            ms.delete(g)
    for m in list(ms.meshes):
        ms.delete(m)
    ms.option.timestep = float(spec.env['sim_dt'])
    model = ms.compile()
    feet = {g for geoms in robot.feet.values() for g in geoms}
    floors = []
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE:
            model.geom_contype[i], model.geom_conaffinity[i] = 1, 0
            floors.append(i)
        elif name in feet:
            model.geom_contype[i], model.geom_conaffinity[i] = 0, 1
        else:
            model.geom_contype[i], model.geom_conaffinity[i] = 0, 0
    if not floors:
        raise ValueError(f'{robot.mjcf}: no ground plane')
    return model


class JoystickEnv(Env):
    def __init__(self, spec):
        self.spec = spec
        e = spec.env
        self.mj_model = training_model(spec)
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
        gear = np.array([m.actuator_gear[a, 0] for a in acts])
        limit = np.array([m.actuator_ctrlrange[a, 1] * gear[k] if m.actuator_ctrllimited[a] else 1e6
                          for k, a in enumerate(acts)])
        self.gear, self.tau_limit = jp.array(gear), jp.array(limit)

        self.base_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, spec.robot.base_body)
        feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g[0]) for g in spec.robot.feet.values()]
        self.feet = jp.array(feet)
        self.friction_geoms = jp.array(feet + [i for i in range(m.ngeom)
                                               if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE])

        self.default_q = jp.array(spec.default_q)
        self.action_scale = jp.array(spec.action_scale)
        self.kp, self.kd = jp.array(spec.kp), jp.array(spec.kd)
        self.max_command = jp.array(spec.max_command)
        q0 = np.array(m.qpos0)
        q0[0:3] = [0.0, 0.0, e['init_height']]
        q0[3:7] = [1.0, 0.0, 0.0, 0.0]
        q0[np.array(self.qadr)] = spec.default_q
        self.init_q = jp.array(q0)
        c = e['command']
        self.cmd_lo = jp.array([c['vx'][0], c['vy'][0], c['wz'][0]])
        self.cmd_hi = jp.array([c['vx'][1], c['vy'][1], c['wz'][1]])
        self.resample_steps = max(1, int(round(c.get('resample_time', 10.0) / self.dt)))
        r = e.get('randomization', {})
        self.push_steps = int(round(r.get('push_interval', 0.0) / self.dt))
        self.push_velocity = float(r.get('push_velocity', 0.0))
        self.noise = e.get('noise', {})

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
        k1, k2 = jax.random.split(rng)
        cmd = jax.random.uniform(k1, (3,), minval=self.cmd_lo, maxval=self.cmd_hi)
        zero = jax.random.uniform(k2) < self.spec.env['command'].get('zero_probability', 0.0)
        return jp.where(zero, jp.zeros(3), cmd)

    def reset(self, rng):
        rng, k_q, k_cmd, k_kp, k_kd, k_obs = jax.random.split(rng, 6)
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
            'feet_air_time': jp.zeros(len(self.spec.robot.feet)),
            'last_contact': jp.zeros(len(self.spec.robot.feet), dtype=bool),
            'kp': self.kp * jax.random.uniform(k_kp, minval=kps[0], maxval=kps[1]),
            'kd': self.kd * jax.random.uniform(k_kd, minval=kds[0], maxval=kds[1]),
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

    def step(self, state, action):
        spec, e, w = self.spec, self.spec.env, self.spec.rewards
        info = dict(state.info)
        rng, k_push, k_cmd, k_obs = jax.random.split(info['rng'], 4)
        clip_a = float(spec.policy.get('clip_actions', 1.0))
        a = jp.clip(action, -clip_a, clip_a)
        target = self.default_q + self.action_scale * a
        kp, kd = info['kp'], info['kd']

        def substep(d, _):
            q = d.qpos[self.qadr]
            dq = d.qvel[self.dadr]
            tau = jp.clip(kp * (target - q) - kd * dq, -self.tau_limit, self.tau_limit)
            d = d.replace(ctrl=d.ctrl.at[self.act].set(tau / self.gear))
            return mjx.step(self.sys, d), tau

        data, taus = jax.lax.scan(substep, state.pipeline_state, None, length=self.n_substeps)
        tau = taus[-1]

        step = info['step'] + 1
        if self.push_steps > 0:
            kick = jax.random.uniform(k_push, (2,), minval=-self.push_velocity, maxval=self.push_velocity)
            push = jp.where(step % self.push_steps == 0, kick, jp.zeros(2))
            data = data.replace(qvel=data.qvel.at[0:2].add(push))

        v, wv, g = self.base_frame(data)
        q = data.qpos[self.qadr]
        cmd = info['command']

        # Feet: in contact when the foot geom is near the ground (flat ground)
        contact = data.geom_xpos[self.feet, 2] < e['contact_height']
        contact_filt = contact | info['last_contact']
        first_contact = (info['feet_air_time'] > 0.0) & contact_filt
        air_time = info['feet_air_time'] + self.dt
        moving = jp.linalg.norm(cmd[:2]) + jp.abs(cmd[2]) > 0.1
        r_air = jp.sum((air_time - 0.1) * first_contact) * moving
        air_time = air_time * ~contact_filt

        fallen = (g[2] > -jp.cos(e['max_tilt'])) | (data.qpos[2] < e['min_base_height'])
        fallen = fallen | jp.any(jp.isnan(data.qpos))
        sigma = w.get('tracking_sigma', 0.25)
        dev = jp.sum(jp.square(q - self.default_q))
        terms = {
            'tracking_lin_vel': jp.exp(-jp.sum(jp.square(cmd[:2] - v[:2])) / sigma),
            'tracking_ang_vel': jp.exp(-jp.square(cmd[2] - wv[2]) / sigma),
            'lin_vel_z': jp.square(v[2]),
            'ang_vel_xy': jp.sum(jp.square(wv[:2])),
            'orientation': jp.sum(jp.square(g[:2])),
            'torques': jp.sum(jp.square(tau)),
            'action_rate': jp.sum(jp.square(a - info['last_act'])),
            'feet_air_time': r_air,
            'stand_still': dev * ~moving,
            'pose': dev,
            'termination': fallen.astype(jp.float32),
        }
        shaped = sum(w.get(k, 0.0) * terms[k] for k in REWARDS if k != 'termination')
        reward = jp.clip(shaped * self.dt, 0.0, 1e4) + w.get('termination', 0.0) * terms['termination']

        resample = step % self.resample_steps == 0
        info.update(
            rng=rng, last_act=a, step=step, feet_air_time=air_time, last_contact=contact,
            command=jp.where(resample, self._sample_command(k_cmd), cmd))
        obs = self.observation(data, info, k_obs)
        # Keep the metrics the Brax wrappers add (e.g. 'reward')
        metrics = {**state.metrics, **{f'reward/{k}': w.get(k, 0.0) * terms[k] for k in REWARDS}}
        reward = jp.nan_to_num(reward)
        return state.replace(pipeline_state=data, obs=obs, reward=reward,
                             done=fallen.astype(jp.float32), metrics=metrics, info=info)


def randomization_fn(env):
    """Brax randomization_fn(sys, rng): friction (feet and ground together, as MuJoCo takes the
    larger one of a contact) and the mass of the base, per environment"""
    r = env.spec.env.get('randomization', {})
    f_lo, f_hi = r.get('friction', [1.0, 1.0])
    m_lo, m_hi = r.get('base_mass', [0.0, 0.0])

    def fn(sys, rng):
        @jax.vmap
        def sample(key):
            k1, k2 = jax.random.split(key)
            mu = jax.random.uniform(k1, minval=f_lo, maxval=f_hi)
            friction = sys.geom_friction.at[env.friction_geoms, 0].set(mu)
            mass = sys.body_mass.at[env.base_body].add(jax.random.uniform(k2, minval=m_lo, maxval=m_hi))
            return friction, mass
        friction, mass = sample(rng)
        in_axes = jax.tree_util.tree_map(lambda _: None, sys)
        in_axes = in_axes.tree_replace({'geom_friction': 0, 'body_mass': 0})
        return sys.tree_replace({'geom_friction': friction, 'body_mass': mass}), in_axes
    return fn
