# Copyright 2026 Juan S. Cely G.
# Licensed under the Apache License, Version 2.0 (see LICENSE)
"""Export a trained policy for gaitos_policy/PolicyController.

    python -m gaitos_rl.export runs/go2_flat [--checkpoint runs/go2_flat/checkpoints/<step>.pkl]
                                             [--out <dir>]

Writes runs/go2_flat/export/:
 - policy.onnx: observation [1, N] -> action [1, n]: the observation normalization learned in
   training, the policy MLP and the deterministic action (tanh of the mean), as one graph;
 - <robot>_policy.yaml: the gaitos parameters (controller `policy` with the `policy` section of
   the spec, mode `locomotion_rl`), to add to the robot and backend files:

    ros2 launch gaitos_mujoco sim.launch.py robot:=go2 params:=<...>/export/go2_policy.yaml

The ONNX model is checked against the JAX policy before anything is written.
"""
import argparse
import os

import numpy as np
import yaml

ACTIVATIONS = {'swish', 'elu', 'relu', 'tanh'}


def dense_layers(policy_params):
    p = policy_params['params'] if 'params' in policy_params else policy_params
    names = sorted((k for k in p if k.startswith('hidden_')), key=lambda k: int(k.split('_')[1]))
    if not names or any('kernel' not in p[k] for k in names):
        raise ValueError(f'unexpected policy parameters: {list(p)}')
    return [(np.asarray(p[k]['kernel'], np.float32), np.asarray(p[k]['bias'], np.float32)) for k in names]


def build_onnx(mean, std, layers, activation, n_actions):
    from onnx import TensorProto, helper, numpy_helper
    if activation not in ACTIVATIONS:
        raise ValueError(f'activation {activation} not exportable ({", ".join(sorted(ACTIVATIONS))})')
    inits = [numpy_helper.from_array(np.asarray(mean, np.float32).reshape(1, -1), 'obs_mean'),
             numpy_helper.from_array(np.asarray(std, np.float32).reshape(1, -1), 'obs_std')]
    nodes = [helper.make_node('Sub', ['obs', 'obs_mean'], ['x_c']),
             helper.make_node('Div', ['x_c', 'obs_std'], ['h0'])]
    x = 'h0'
    for i, (w, b) in enumerate(layers):
        inits += [numpy_helper.from_array(w, f'w{i}'), numpy_helper.from_array(b, f'b{i}')]
        y = f'z{i + 1}'
        nodes.append(helper.make_node('Gemm', [x, f'w{i}', f'b{i}'], [y]))
        if i < len(layers) - 1:
            a = f'h{i + 1}'
            if activation == 'swish':
                nodes += [helper.make_node('Sigmoid', [y], [f's{i + 1}']),
                          helper.make_node('Mul', [y, f's{i + 1}'], [a])]
            else:
                nodes.append(helper.make_node({'elu': 'Elu', 'relu': 'Relu', 'tanh': 'Tanh'}[activation], [y], [a]))
            x = a
        else:
            x = y
    # Distribution parameters: [loc, scale]; the deterministic action is tanh(loc)
    inits += [numpy_helper.from_array(np.array([0], np.int64), 'starts'),
              numpy_helper.from_array(np.array([n_actions], np.int64), 'ends'),
              numpy_helper.from_array(np.array([1], np.int64), 'axes')]
    nodes += [helper.make_node('Slice', [x, 'starts', 'ends', 'axes'], ['loc']),
              helper.make_node('Tanh', ['loc'], ['actions'])]
    n_obs = int(np.size(mean))
    graph = helper.make_graph(
        nodes, 'gaitos_policy', [helper.make_tensor_value_info('obs', TensorProto.FLOAT, [1, n_obs])],
        [helper.make_tensor_value_info('actions', TensorProto.FLOAT, [1, n_actions])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)],
                              producer_name='gaitos_rl')
    model.ir_version = 9   # onnxruntime >= 1.16 (gaitos_policy uses 1.23)
    import onnx
    onnx.checker.check_model(model)
    return model


def gaitos_parameters(spec, model_path):
    controller = {'plugin': 'gaitos_policy/PolicyController', 'model': model_path}
    controller.update(spec.policy)
    modes = spec.robot.config.get('modes', {})
    locomotion = [m for m, v in modes.items() if isinstance(v, dict) and
                  v.get('plugin') == 'gaitos_modes/LocomotionMode']
    standing = [m for m in ('balance_stand', 'stand_up') if m in modes]
    params = {
        'controllers': {'policy': controller},
        'modes': {'locomotion_rl': {'plugin': 'gaitos_modes/LocomotionMode', 'controller': 'policy',
                                    'allowed_from': standing + locomotion + ['locomotion_rl']}}}
    if 'balance_stand' in modes:
        allowed = list(modes['balance_stand'].get('allowed_from', []))
        params['modes']['balance_stand'] = {'allowed_from': allowed + ['locomotion_rl']}
    return {'/**': {'ros__parameters': params}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run')
    parser.add_argument('--checkpoint', help='a checkpoints/*.pkl instead of params.pkl')
    parser.add_argument('--out', help='output folder (default: <run>/export)')
    args = parser.parse_args()

    import jax
    import onnxruntime
    from brax.io import model as brax_model
    from brax.training.agents.ppo import networks as ppo_networks

    from gaitos_rl.spec import load_spec
    from gaitos_rl.train import network_factory

    spec = load_spec(os.path.join(args.run, 'spec.yaml'))
    params = brax_model.load_params(args.checkpoint or os.path.join(args.run, 'params.pkl'))
    from gaitos_rl.train import neutral_constant_inputs
    constant = int((np.asarray(params[0].std) < 1e-3).sum())
    if constant:   # e.g. external_joints of a first phase: raw 0/1 rather than divided by ~0
        print(f'{constant} observations never changed in training: exported with mean 0, std 1')
        params = neutral_constant_inputs(params)
    normalizer, policy_params = params[0], params[1]
    n_obs, n_act = spec.observation_size, len(spec.joints)
    layers = dense_layers(policy_params)
    if layers[0][0].shape[0] != n_obs or layers[-1][0].shape[1] != 2 * n_act:
        raise ValueError(f'network {layers[0][0].shape[0]} -> {layers[-1][0].shape[1]} does not '
                         f'match the spec ({n_obs} observations, {n_act} actions)')
    model = build_onnx(normalizer.mean, normalizer.std, layers,
                       spec.network.get('activation', 'swish'), n_act)

    # Check: ONNX == JAX deterministic policy
    nets = network_factory(spec)(n_obs, n_act, preprocess_observations_fn=__import__(
        'brax.training.acme.running_statistics', fromlist=['normalize']).normalize)
    policy = ppo_networks.make_inference_fn(nets)(params, deterministic=True)
    rng = np.random.default_rng(0)
    session = onnxruntime.InferenceSession(model.SerializeToString())
    worst = 0.0
    for _ in range(64):
        obs = rng.normal(size=(1, n_obs)).astype(np.float32) * 2.0
        ref = np.asarray(policy(obs, jax.random.PRNGKey(0))[0])
        out = session.run(None, {'obs': obs})[0]
        worst = max(worst, float(np.abs(ref - out).max()))
    if worst > 1e-4:
        raise RuntimeError(f'the ONNX model differs from the JAX policy by {worst:g}')

    out_dir = args.out or os.path.join(args.run, 'export')
    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.abspath(os.path.join(out_dir, 'policy.onnx'))
    with open(onnx_path, 'wb') as f:
        f.write(model.SerializeToString())
    yaml_path = os.path.join(out_dir, f'{spec.robot.name}_policy.yaml')
    model_arg = f'model:={spec.robot.model} ' if spec.robot.model else ''
    with open(yaml_path, 'w') as f:
        f.write(f'# gaitos_rl export of {os.path.abspath(args.run)}\n'
                f'#   ros2 launch gaitos_mujoco sim.launch.py robot:={spec.robot.name} {model_arg}'
                f'params:={os.path.abspath(yaml_path)}\n')
        if spec.robot.model:   # read by sim2sim: the policy was trained on this model
            f.write(f'# gaitos_rl model: {spec.robot.model}\n')
        yaml.safe_dump(gaitos_parameters(spec, onnx_path), f, sort_keys=False, default_flow_style=None)
    print(f'ONNX = JAX (max diff {worst:.2g}); {n_obs} observations -> {n_act} actions\n'
          f'  {onnx_path}\n  {os.path.abspath(yaml_path)}')


if __name__ == '__main__':
    main()
