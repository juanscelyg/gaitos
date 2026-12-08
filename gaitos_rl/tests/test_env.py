# Copyright 2026 Juan S. Cely G.
# Licensed under the Apache License, Version 2.0 (see LICENSE)
"""The training observation is the PolicyController one (gaitos_policy/src/PolicyController.cpp):
body frame angular velocity, gravity = q^-1 (0, 0, -1), joint positions minus the default pose,
commands clamped to max_command, each term scaled then clipped"""
import copy
import math

import jax
import numpy as np
import pytest
from jax import numpy as jp

pytestmark = pytest.mark.needs_gaitos


@pytest.fixture(scope='module')
def env(go2_spec):
    from gaitos_rl.envs import JoystickEnv
    spec = copy.deepcopy(go2_spec)
    spec.raw['env']['noise'] = {}
    spec.raw['env'].setdefault('init_noise', {})['joint_pos'] = 0.0
    return JoystickEnv(spec)


def slices(spec):
    out, i = {}, 0
    for name, size, scale in spec.terms:
        out[name] = (slice(i, i + size), scale)
        i += size
    return out


def test_reset_observation_layout(env):
    state = jax.jit(env.reset)(jax.random.PRNGKey(3))
    obs = np.asarray(state.obs)
    s = slices(env.spec)
    assert obs.shape == (env.spec.observation_size,)
    np.testing.assert_allclose(obs[s['projected_gravity'][0]], [0, 0, -1], atol=1e-6)
    cmd = np.clip(np.asarray(state.info['command']), -env.spec.max_command, env.spec.max_command)
    np.testing.assert_allclose(obs[s['velocity_command'][0]], cmd, atol=1e-6)
    np.testing.assert_allclose(obs[s['joint_pos'][0]], 0.0, atol=1e-6)   # starts at the default pose
    np.testing.assert_allclose(obs[s['last_action'][0]], 0.0)


def test_gravity_and_angular_velocity_in_the_body_frame(env):
    """MuJoCo quaternions are (w, x, y, z); a roll a gives gravity (0, -sin a, -cos a) in the body"""
    a = 0.3
    state = env.reset(jax.random.PRNGKey(0))
    qpos = state.pipeline_state.qpos.at[3:7].set(jp.array([math.cos(a / 2), math.sin(a / 2), 0, 0]))
    qvel = state.pipeline_state.qvel.at[3:6].set(jp.array([0.4, -0.2, 1.0]))
    data = state.pipeline_state.replace(qpos=qpos, qvel=qvel)
    obs = np.asarray(env.observation(data, state.info, jax.random.PRNGKey(1)))
    s = slices(env.spec)
    np.testing.assert_allclose(obs[s['projected_gravity'][0]], [0, -math.sin(a), -math.cos(a)], atol=1e-6)
    sl, scale = s['base_ang_vel']
    np.testing.assert_allclose(obs[sl], np.array([0.4, -0.2, 1.0]) * scale, atol=1e-6)


def test_joint_terms_follow_the_policy_order(env):
    """joint_pos[i] is policy joint i (SDK order), whatever the MJCF tree order is"""
    state = env.reset(jax.random.PRNGKey(0))
    offsets = jp.arange(12) * 0.01
    data = state.pipeline_state
    data = data.replace(qpos=data.qpos.at[env.qadr].add(offsets), qvel=data.qvel.at[env.dadr].set(offsets))
    obs = np.asarray(env.observation(data, state.info, jax.random.PRNGKey(1)))
    s = slices(env.spec)
    np.testing.assert_allclose(obs[s['joint_pos'][0]], np.asarray(offsets), atol=1e-6)
    sl, scale = s['joint_vel']
    np.testing.assert_allclose(obs[sl], np.asarray(offsets) * scale, atol=1e-6)


def test_zero_action_keeps_the_robot_up(env):
    step = jax.jit(env.step)
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    for _ in range(50):                       # 1 s
        state = step(state, jp.zeros(env.action_size))
    assert float(state.done) == 0.0
    assert float(state.pipeline_state.qpos[2]) > 0.2
