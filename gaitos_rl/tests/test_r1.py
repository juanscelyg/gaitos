# Copyright 2026 Juan S. Cely G.
# Licensed under the Apache License, Version 2.0 (see LICENSE)
"""R1: a policy over part of the joints (the legs), feet given as bodies, the other joints held
as gaitos holds them (PolicyController: default_pose with the policy gains; MujocoHardware: the
model joints gaitos does not know, with hold_gains)"""
import copy

import jax
import numpy as np
import pytest
from jax import numpy as jp

from gaitos_rl.export import gaitos_parameters
from gaitos_rl.robot import load_robot

pytestmark = pytest.mark.needs_gaitos


@pytest.fixture(scope='module')
def env(r1_spec):
    from gaitos_rl.envs import JoystickEnv
    spec = copy.deepcopy(r1_spec)
    spec.raw['env']['noise'] = {}
    spec.raw['env']['init_noise'] = {}
    spec.raw['env']['randomization']['push_interval'] = 0.0
    return JoystickEnv(spec)


def test_r1_feet_are_bodies():
    robot = load_robot('r1')
    assert robot.feet == {'left': {'geoms': [], 'bodies': ['left_ankle_roll_link']},
                          'right': {'geoms': [], 'bodies': ['right_ankle_roll_link']}}
    assert robot.hold_gains == (100.0, 2.0)


def test_r1_flat_spec(r1_spec):
    s = r1_spec
    assert len(s.joints) == 12 and all('hip' in j or 'knee' in j or 'ankle' in j for j in s.joints)
    assert s.observation_size == 3 + 3 + 3 + 12 + 12 + 12 + 2
    knee = s.joints.index('left_knee_joint')
    assert s.kp[knee] == 150.0 and s.kd[knee] == 4.0          # a joint entry over `legs`
    assert s.default_q[knee] == pytest.approx(0.6)            # SRDF stand
    hold = dict(zip(s.hold_joints, zip(s.hold_q, s.hold_kp, s.hold_kd)))
    assert set(hold) == set(s.robot.joints) - set(s.joints)
    assert hold['waist_yaw_joint'] == (0.0, 300.0, 5.0)
    assert hold['left_elbow_joint'] == (pytest.approx(0.4), 100.0, 2.0)
    assert hold['left_wrist_roll_joint'][1:] == (50.0, 2.0)


def test_r1_training_model_has_only_foot_contacts(env):
    m = env.mj_model
    feet = set(np.asarray(env.feet).ravel().tolist())
    assert len(feet) == 10                                    # a box and 4 spheres per foot
    for g in range(m.ngeom):
        if g in feet:
            assert m.geom_conaffinity[g] == 1
        elif m.geom_type[g] != 0:                             # not the floor
            assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0


def test_r1_holds_the_other_joints(env):
    """Waist and arms (robot joints) and waist pitch, wrist pitch and yaw (model only) are held;
    the head is not in the MuJoCo model"""
    import mujoco
    m = env.mj_model
    held = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a, 0]))
            for a in np.asarray(env.hold_act)}
    assert {'waist_roll_joint', 'left_elbow_joint', 'waist_pitch_joint', 'left_wrist_yaw_joint'} <= held
    assert not held & set(env.spec.joints)
    assert len(held) + env.action_size == m.nu
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    step = jax.jit(env.step)
    for _ in range(10):
        state = step(state, jp.zeros(env.action_size))
    q = np.asarray(state.pipeline_state.qpos[env.hold_qadr])
    np.testing.assert_allclose(q, np.asarray(env.hold_q), atol=0.05)


def test_r1_gaitos_parameters(r1_spec):
    p = gaitos_parameters(r1_spec, '/x/policy.onnx')['/**']['ros__parameters']
    c = p['controllers']['policy']
    assert c['phase_period'] == 0.8 and 'gait_phase' in c['observation']['terms']
    assert 'arms' in c['gains']                               # the joints it holds
    assert 'stand_up' in p['modes']['locomotion_rl']['allowed_from']


def test_r1_limits_are_those_gaitos_enforces(env):
    """gaitos clamps torques to the URDF effort (R1 hips and knees: 60 Nm, the MJCF allows 88
    and 139) and targets to the URDF position limits minus the actuator position_margin"""
    s = env.spec
    knee = s.joints.index('left_knee_joint')
    roll = s.joints.index('left_ankle_roll_joint')
    assert float(env.tau_limit[knee]) == 60.0
    assert float(env.tau_limit[roll]) == 50.0
    assert s.robot.position_margin == 0.02
    assert float(env.q_hi[roll]) == pytest.approx(0.2618 - 0.02)
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    action = jp.zeros(env.action_size).at[roll].set(1.0)     # default 0 + 0.5: over the limit
    state = jax.jit(env.step)(state, action)
    assert float(state.pipeline_state.qpos[env.qadr[roll]]) < 0.2618


def test_r1_joint_dynamics_randomization(env):
    """armature, damping and friction loss of the policy joints, per environment, in the spec
    ranges; the other joints keep the model values"""
    from gaitos_rl.envs import randomization_fn
    sys, axes = randomization_fn(env)(env.sys, jax.random.split(jax.random.PRNGKey(0), 8))
    legs = np.asarray(env.dadr)
    r = env.spec.env['randomization']
    for field, key in (('dof_armature', 'armature'), ('dof_damping', 'joint_damping'),
                       ('dof_frictionloss', 'joint_friction')):
        v = np.asarray(getattr(sys, field))
        assert v.shape[0] == 8
        assert v[:, legs].min() >= r[key][0] and v[:, legs].max() <= r[key][1]
        others = np.setdiff1d(np.arange(v.shape[1]), legs)
        np.testing.assert_allclose(v[:, others], np.asarray(getattr(env.sys, field))[others][None].repeat(8, 0))


def test_r1_action_delay_keeps_the_previous_target(r1_spec):
    """randomization.action_delay of a whole control step: the first step after reset still
    applies the default pose, and the joint_acc term sees the joint velocity change"""
    from gaitos_rl.envs import JoystickEnv
    out = {}
    for delay in (0.0, 0.02):
        spec = copy.deepcopy(r1_spec)
        spec.raw['env']['noise'] = {}
        spec.raw['env']['init_noise'] = {}
        r = spec.raw['env']['randomization']
        r.update(push_interval=0.0, action_delay=[delay, delay], kp_scale=[1.0, 1.0], kd_scale=[1.0, 1.0])
        e = JoystickEnv(spec)
        state = e.reset(jax.random.PRNGKey(0))
        assert int(state.info['delay']) == round(delay / spec.env['sim_dt'])
        knee = spec.joints.index('left_knee_joint')
        action = jp.zeros(e.action_size).at[knee].set(1.0)
        s1 = e.step(state, action)
        out[delay] = float(s1.pipeline_state.qpos[e.qadr[knee]] - state.pipeline_state.qpos[e.qadr[knee]])
        assert float(s1.metrics['reward/joint_acc']) <= 0.0
    assert out[0.0] > 0.05          # the knee follows the new target
    assert abs(out[0.02]) < 0.02    # held at the old one for the whole step


def test_r1_action_delay_must_fit_in_a_control_step(r1_spec):
    from gaitos_rl.envs import JoystickEnv
    spec = copy.deepcopy(r1_spec)
    spec.raw['env']['randomization']['action_delay'] = [0.0, 0.05]
    with pytest.raises(ValueError, match='action_delay'):
        JoystickEnv(spec)
