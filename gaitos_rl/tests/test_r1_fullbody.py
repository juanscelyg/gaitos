# Copyright 2026 Juan S. Cely G.
# Licensed under the Apache License, Version 2.0 (see LICENSE)
"""R1 whole body with the Dex3-1 hands (specs/r1_fullbody.yaml): the dex3 model variant, the
welded fingers, the hand masses, the arm swing and the gait symmetry"""
import copy

import jax
import mujoco
import numpy as np
import pytest
from jax import numpy as jp

from gaitos_rl.envs.joystick import mirror_map

pytestmark = pytest.mark.needs_gaitos


@pytest.fixture(scope='module')
def env(r1_fullbody_spec):
    from gaitos_rl.envs import JoystickEnv
    spec = copy.deepcopy(r1_fullbody_spec)
    spec.raw['env']['noise'] = {}
    spec.raw['env']['init_noise'] = {}
    spec.raw['env']['randomization']['push_interval'] = 0.0
    return JoystickEnv(spec)


def test_r1_fullbody_spec_uses_the_dex3_model(r1_fullbody_spec):
    s = r1_fullbody_spec
    assert s.robot.model == 'dex3'
    assert s.robot.mjcf.endswith('scene_dex3.xml')
    assert s.robot.config['robot']['srdf'].endswith('r1_dex3.srdf')
    assert len(s.joints) == 24 and not any('head' in j for j in s.joints)
    assert s.hold_joints == ['head_pitch_joint', 'head_yaw_joint']
    assert s.observation_size == 3 + 3 + 3 + 3 * 24 + 2 + 24    # ... gait_phase, external_joints
    ankle = s.joints.index('left_ankle_pitch_joint')
    assert s.default_q[ankle] == pytest.approx(-0.28)        # the stand pose of r1_dex3.srdf
    assert s.kp[s.joints.index('waist_yaw_joint')] == 300.0


def test_r1_fullbody_fingers_are_welded(env):
    """The finger joints have no actuator: welded in the training model, their mass kept"""
    m = env.mj_model
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
    assert not any('hand' in n for n in names)
    full = mujoco.MjModel.from_xml_path(env.spec.robot.mjcf)
    assert m.body_subtreemass[1] == pytest.approx(full.body_subtreemass[1])
    assert m.body_subtreemass[1] == pytest.approx(30.33, abs=0.05)


def test_r1_fullbody_mirror_map(r1_fullbody_spec):
    """Mirror of a joint: the other side's, with roll and yaw flipped; `stand` is its own mirror"""
    s = r1_fullbody_spec
    index, sign = mirror_map(s.joints)
    j = s.joints
    assert j[index[j.index('left_shoulder_pitch_joint')]] == 'right_shoulder_pitch_joint'
    assert sign[j.index('left_shoulder_pitch_joint')] == 1.0
    assert sign[j.index('left_hip_roll_joint')] == -1.0
    assert j[index[j.index('waist_yaw_joint')]] == 'waist_yaw_joint' and sign[j.index('waist_yaw_joint')] == -1.0
    np.testing.assert_allclose(sign * s.default_q[index], s.default_q)


def test_r1_fullbody_hand_mass_randomization(env):
    from gaitos_rl.envs import randomization_fn
    sys, _ = randomization_fn(env)(env.sys, jax.random.split(jax.random.PRNGKey(0), 16))
    for name, (lo, hi) in env.spec.env['randomization']['body_mass'].items():
        b = mujoco.mj_name2id(env.mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
        added = np.asarray(sys.body_mass)[:, b] - env.mj_model.body_mass[b]
        assert added.min() >= lo - 1e-6 and added.max() <= hi + 1e-6
        assert added.std() > 0.05                               # per environment
    hands = [mujoco.mj_name2id(env.mj_model, mujoco.mjtObj.mjOBJ_BODY, n)
             for n in env.spec.env['randomization']['body_mass']]
    assert np.mean(np.asarray(sys.body_mass)[:, hands[0]] - env.mj_model.body_mass[hands[0]]) != \
        pytest.approx(np.mean(np.asarray(sys.body_mass)[:, hands[1]] - env.mj_model.body_mass[hands[1]]))


def test_r1_fullbody_arm_swing_rewards_the_opposite_arm(r1_fullbody_spec):
    """arm_swing (weight 0 in the spec, gait_reference instead): highest with the shoulder
    swinging against the hip of its side (velocities), and a fixed posture (hip bent, arm held
    back: what the first run learned) earns no more than standing"""
    from gaitos_rl.envs import JoystickEnv
    spec = copy.deepcopy(r1_fullbody_spec)
    spec.raw['env']['noise'] = {}
    spec.raw['env']['init_noise'] = {}
    spec.raw['env']['randomization']['push_interval'] = 0.0
    spec.raw['rewards']['arm_swing'] = 0.3
    env = JoystickEnv(spec)
    state = env.reset(jax.random.PRNGKey(0))
    s = env.spec.joints
    hip, sh = s.index('left_hip_pitch_joint'), s.index('left_shoulder_pitch_joint')
    target = jp.zeros(env.action_size)

    def reward(shoulder_vel, hip_off=0.0, shoulder_off=0.0):
        d = state.pipeline_state
        q = d.qpos.at[env.qadr[hip]].add(hip_off).at[env.qadr[sh]].add(shoulder_off)
        v = jp.zeros_like(d.qvel).at[env.dadr[hip]].set(-2.0).at[env.dadr[sh]].set(shoulder_vel)
        out = env.step(state.replace(pipeline_state=d.replace(qpos=q, qvel=v)), target)
        return float(out.metrics['reward/arm_swing'])
    assert reward(1.6) > reward(0.0) > reward(-1.6)
    assert reward(0.0, hip_off=-0.3, shoulder_off=0.24) <= reward(0.0) + 1e-6


def test_r1_fullbody_trains_a_few_steps(env):
    """reset and steps in jit, finite rewards and observations of the spec size"""
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    state = reset(jax.random.PRNGKey(1))
    assert state.obs.shape == (env.observation_size,)
    for i in range(25):           # past the half period of the symmetry buffer
        state = step(state, jp.zeros(env.action_size))
    assert np.isfinite(float(state.reward))
    assert np.all(np.isfinite(np.asarray(state.obs)))
    assert float(state.done) == 0.0
    for k in ('arm_swing', 'energy', 'base_height', 'gait_symmetry'):
        assert np.isfinite(float(state.metrics[f'reward/{k}']))


def test_r1_fullbody_arms_extends_the_first_phase(r1_fullbody_spec):
    from gaitos_rl.spec import load_spec
    import os
    d = os.path.dirname(r1_fullbody_spec.path)
    turn = load_spec(os.path.join(d, 'r1_fullbody_turn.yaml'))
    s = load_spec(os.path.join(d, 'r1_fullbody_arms.yaml'))
    hold = load_spec(os.path.join(d, 'r1_fullbody_arms_hold.yaml'))
    mix = load_spec(os.path.join(d, 'r1_fullbody_arms_mix.yaml'))
    for x in (turn, s, hold, mix):   # --restore along the chain works
        assert x.joints == r1_fullbody_spec.joints
        assert x.observation_size == r1_fullbody_spec.observation_size
    assert s.rewards == turn.rewards == hold.rewards == mix.rewards   # the turn weights it was tuned with
    assert s.ppo['learning_rate'] == 0.0001 and s.ppo['num_envs'] == 4096
    assert len(s.env['external_joints']['groups']) == 2
    assert hold.env['external_joints']['interval'] == [2.0, 15.0]
    assert hold.env['external_joints']['groups'] == s.env['external_joints']['groups']
    assert mix.env['external_joints']['probability'] == 0.35   # both arms free more often than 2b
    assert mix.env['external_joints']['interval'] == hold.env['external_joints']['interval']


def test_r1_fullbody_external_arm_replaces_the_policy_target(r1_fullbody_spec):
    """An arm driven from outside: its joints follow the external setpoint (not the policy),
    the observation shows 1 for them, and handed back the weight falls over release_time"""
    import os
    from gaitos_rl.envs import JoystickEnv
    from gaitos_rl.spec import load_spec
    spec = load_spec(os.path.join(os.path.dirname(r1_fullbody_spec.path), 'r1_fullbody_arms.yaml'))
    spec.raw['env']['noise'] = {}
    spec.raw['env']['randomization']['push_interval'] = 0.0
    x = spec.raw['env']['external_joints']
    x.update(probability=1.0, interval=[100.0, 100.0], target_interval=[100.0, 100.0], speed=[1.0, 1.0])
    e = JoystickEnv(spec)
    step = jax.jit(e.step)
    state = e.reset(jax.random.PRNGKey(0))
    left = [spec.joints.index(j) for j in x['groups'][0]]
    legs = [i for i, j in enumerate(spec.joints) if 'hip' in j or 'knee' in j or 'ankle' in j]
    action = jp.ones(e.action_size)               # the policy asks for its extreme targets
    state = step(state, action)                   # first draw: both arms on
    ext = np.asarray(state.info['external'])
    assert np.all(ext[left] == 1.0) and np.all(ext[legs] == 0.0)
    obs_ext = np.asarray(state.obs)[-e.action_size:]          # external_joints is the last term
    np.testing.assert_allclose(obs_ext, ext)
    # The setpoint starts at the policy target and moves at 1 rad/s: 0.02 rad per step
    sp0 = np.asarray(state.info['ext_setpoint'])[left]
    state = step(state, action)
    moved = np.abs(np.asarray(state.info['ext_setpoint'])[left] - sp0)
    assert np.all(moved <= 0.02 + 1e-6) and np.any(moved > 0.0)
    # Handed back: the weight falls to 0 over release_time (0.2 s = 10 steps)
    info = dict(state.info)
    info['ext_on'] = jp.zeros_like(info['ext_on'])
    info['ext_timer'] = jp.full_like(info['ext_timer'], 1000)
    state = state.replace(info=info)
    weights = []
    for _ in range(12):
        state = step(state, action)
        weights.append(float(state.info['external'][left[0]]))
    assert weights[0] == pytest.approx(0.9) and weights[-1] == 0.0


def test_constant_inputs_are_neutral_when_continuing():
    """An input always 0 in a first phase (external_joints) has std ~0: continuing (--restore)
    and exporting set it to mean 0, std 1, and later updates keep it near that"""
    from brax.training.acme import running_statistics as rs, specs
    from gaitos_rl.train import neutral_constant_inputs
    x = np.random.default_rng(0).normal(size=(2000, 6)).astype(np.float32)
    x[:, 4:] = 0.0
    state = rs.update(rs.init_state(specs.Array((6,), jp.float32)), jp.array(x))
    assert np.all(np.asarray(state.std)[4:] < 1e-3)
    out = neutral_constant_inputs((state, 'policy', 'value'))
    norm = out[0]
    assert out[1:] == ('policy', 'value')
    np.testing.assert_allclose(np.asarray(norm.std)[4:], 1.0)
    np.testing.assert_allclose(np.asarray(norm.mean)[4:], 0.0)
    np.testing.assert_allclose(np.asarray(norm.std)[:4], np.asarray(state.std)[:4])
    y = x[:50].copy()
    y[:, 4:] = 1.0
    after = rs.update(norm, jp.array(y))
    assert np.all(np.asarray(after.std)[4:] > 0.9)


def test_r1_fullbody_gait_reference(env):
    """Swing starts with the hip behind and the shoulder of that side in front; mid swing the knee
    bends; walking backwards the hip goes the other way; standing still, the default pose"""
    ph = lambda p: jp.array([p, jp.mod(p + 0.5, 1.0)])      # left, right
    swing = 1.0 - env.gait_duty
    cmd = jp.array([0.5, 0.0, 0.0])
    hip, knee, sh = env.gait_reference(ph(0.0), cmd, True)
    assert float(hip[0]) == pytest.approx(0.2) and float(sh[0]) == pytest.approx(-0.2)
    assert float(knee[0]) == pytest.approx(0.0)
    assert float(hip[1]) * float(hip[0]) < 0.0               # the other leg in front
    hip, knee, sh = env.gait_reference(ph(0.5 * swing), cmd, True)
    assert float(hip[0]) == pytest.approx(0.0, abs=1e-6) and float(knee[0]) == pytest.approx(0.4)
    hip_b, _, _ = env.gait_reference(ph(0.0), jp.array([-0.5, 0.0, 0.0]), True)
    assert float(hip_b[0]) == pytest.approx(-0.2)
    hip, knee, sh = env.gait_reference(ph(0.3), jp.zeros(3), False)
    assert float(jp.max(jp.abs(jp.concatenate([hip, knee, sh])))) == 0.0
    _, _, sh = env.gait_reference(ph(0.0), jp.array([0.15, 0.0, 0.0]), True)
    assert float(sh[0]) == pytest.approx(-0.15)             # shoulder_min when walking slowly
    # The reward: 1 on the reference, lower off it, an arm driven from outside left out
    q = env.default_q
    own = jp.ones(env.action_size)
    assert float(env.gait_reference_reward(q, ph(0.3), jp.zeros(3), False, own)) == pytest.approx(1.0)
    hip, knee, sh = env.gait_reference(ph(0.0), cmd, True)
    q_ref = q.at[env.ref_hip].add(hip).at[env.ref_knee].add(knee).at[env.ref_shoulder].add(sh)
    assert float(env.gait_reference_reward(q_ref, ph(0.0), cmd, True, own)) == pytest.approx(1.0)
    assert float(env.gait_reference_reward(q, ph(0.0), cmd, True, own)) < 0.65   # 0.2 rad off: 0.6
    q_arm = q_ref.at[env.ref_shoulder[0]].add(1.0)
    off = own.at[env.ref_shoulder[0]].set(0.0)
    assert float(env.gait_reference_reward(q_arm, ph(0.0), cmd, True, off)) == pytest.approx(1.0)
    # walking_only: turning in place or side steps are left free (0), walking and standing are not
    assert env.ref_walking_only
    for c, mv, expect in [((0.0, 0.0, 0.6), True, 0.0), ((0.0, 0.2, 0.0), True, 0.0),
                          ((0.0, 0.0, 0.0), False, 1.0), ((0.5, 0.0, 0.6), True, None)]:
        c = jp.array(c)
        hip, knee, sh = env.gait_reference(ph(0.0), c, mv)
        q_c = q.at[env.ref_hip].add(hip).at[env.ref_knee].add(knee).at[env.ref_shoulder].add(sh)
        r = float(env.gait_reference_reward(q_c, ph(0.0), c, mv, own))
        assert r == pytest.approx(1.0 if expect is None else expect)


def test_r1_fullbody_pure_commands(env):
    """turn_probability / lateral_probability: commands with only wz / only vy, at least
    min_turn / min_lateral; zero_probability: all 0; the rest, the three at once"""
    c = env.spec.env['command']
    cmds = np.array(jax.vmap(env._sample_command)(jax.random.split(jax.random.PRNGKey(1), 4000)))
    zero = np.all(cmds == 0.0, axis=1)
    turn = (cmds[:, 0] == 0.0) & (cmds[:, 1] == 0.0) & (cmds[:, 2] != 0.0)
    lateral = (cmds[:, 0] == 0.0) & (cmds[:, 1] != 0.0) & (cmds[:, 2] == 0.0)
    assert zero.mean() == pytest.approx(c['zero_probability'], abs=0.02)
    assert turn.mean() == pytest.approx(c['turn_probability'], abs=0.02)
    assert lateral.mean() == pytest.approx(c['lateral_probability'], abs=0.02)
    assert np.all(np.abs(cmds[turn, 2]) >= c['min_turn'] - 1e-6)
    assert np.all(np.abs(cmds[lateral, 1]) >= c['min_lateral'] - 1e-6)
    assert (cmds[turn, 2] > 0).mean() == pytest.approx(0.5, abs=0.1)
