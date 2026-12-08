# Copyright 2026 Juan S. Cely G.
# Licensed under the Apache License, Version 2.0 (see LICENSE)
"""The ONNX graph is the deterministic Brax policy: normalization -> MLP -> tanh(loc)"""
import functools

import jax
import numpy as np
import onnxruntime
import pytest

from gaitos_rl.export import build_onnx, dense_layers


@pytest.mark.parametrize('activation', ['swish', 'elu', 'tanh'])
def test_onnx_equals_the_brax_policy(activation):
    from brax.training.acme import running_statistics, specs
    from brax.training.agents.ppo import networks as ppo_networks
    from flax import linen
    n_obs, n_act = 45, 12
    nets = ppo_networks.make_ppo_networks(
        n_obs, n_act, preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(32, 32, 32), activation=getattr(linen, activation))
    rng = np.random.default_rng(0)
    norm = running_statistics.init_state(specs.Array((n_obs,), np.float32))
    norm = running_statistics.update(norm, rng.normal(1.0, 3.0, size=(256, n_obs)).astype(np.float32))
    policy_params = nets.policy_network.init(jax.random.PRNGKey(0))
    value_params = nets.value_network.init(jax.random.PRNGKey(1))
    params = (norm, policy_params, value_params)

    model = build_onnx(norm.mean, norm.std, dense_layers(policy_params), activation, n_act)
    session = onnxruntime.InferenceSession(model.SerializeToString())
    assert session.get_inputs()[0].shape == [1, n_obs]
    assert session.get_outputs()[0].shape == [1, n_act]
    policy = ppo_networks.make_inference_fn(nets)(params, deterministic=True)
    for _ in range(16):
        obs = rng.normal(0.0, 4.0, size=(1, n_obs)).astype(np.float32)
        ref = np.asarray(policy(obs, jax.random.PRNGKey(0))[0])
        np.testing.assert_allclose(session.run(None, {'obs': obs})[0], ref, atol=1e-5)


def test_unknown_activation_is_refused():
    with pytest.raises(ValueError, match='gelu'):
        build_onnx(np.zeros(3), np.ones(3), [(np.zeros((3, 4), np.float32), np.zeros(4, np.float32))], 'gelu', 2)
