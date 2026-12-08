# Copyright 2026 Juan S. Cely G.
# Licensed under the Apache License, Version 2.0 (see LICENSE)
"""Train a policy with Brax PPO on the MJX environment of a spec.

    python -m gaitos_rl.train specs/go2_flat.yaml --out runs/go2_flat [--timesteps N] [--envs N]

Writes in --out: spec.yaml (the spec as used), progress.csv (one row per evaluation),
checkpoints/<step>.pkl and params.pkl (normalizer, policy and value parameters). Then
`python -m gaitos_rl.export <out>` writes the ONNX model and the gaitos parameter file.
"""
import argparse
import csv
import functools
import os
import shutil
import time

import yaml


def network_factory(spec):
    from brax.training.agents.ppo import networks as ppo_networks
    from flax import linen
    act = {'swish': linen.swish, 'elu': linen.elu, 'relu': linen.relu, 'tanh': linen.tanh}
    n = spec.network
    name = n.get('activation', 'swish')
    if name not in act:
        raise ValueError(f'network.activation: {name} (one of {", ".join(act)})')
    return functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=tuple(n.get('policy', (128,) * 4)),
        value_hidden_layer_sizes=tuple(n.get('value', (256,) * 5)),
        activation=act[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('spec')
    parser.add_argument('--out', required=True)
    parser.add_argument('--timesteps', type=int, help='override ppo.num_timesteps')
    parser.add_argument('--envs', type=int, help='override ppo.num_envs')
    parser.add_argument('--evals', type=int, help='override ppo.num_evals')
    args = parser.parse_args()

    from brax.io import model as brax_model
    from brax.training.agents.ppo import train as ppo

    from gaitos_rl.envs import JoystickEnv, randomization_fn
    from gaitos_rl.spec import load_spec

    spec = load_spec(args.spec)
    os.makedirs(os.path.join(args.out, 'checkpoints'), exist_ok=True)
    shutil.copy(spec.path, os.path.join(args.out, 'spec.yaml'))
    p = dict(spec.ppo)
    if args.timesteps:
        p['num_timesteps'] = args.timesteps
    if args.envs:
        p['num_envs'] = args.envs
    if args.evals:
        p['num_evals'] = args.evals
    with open(os.path.join(args.out, 'ppo.yaml'), 'w') as f:
        yaml.safe_dump(p, f)

    env = JoystickEnv(spec)
    eval_env = JoystickEnv(spec)
    progress = os.path.join(args.out, 'progress.csv')
    start = time.time()
    rows = []

    def progress_fn(step, metrics):
        row = {'step': step, 'time': round(time.time() - start, 1),
               'reward': float(metrics.get('eval/episode_reward', float('nan'))),
               'episode_length': float(metrics.get('eval/avg_episode_length', float('nan')))}
        for k, v in metrics.items():
            if k.startswith('eval/episode_reward/'):
                row[k.split('/')[-1]] = float(v)
        rows.append(row)
        with open(progress, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[-1].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"{step:>11,} pasos  {row['time']:>7.0f} s  recompensa {row['reward']:8.2f}  "
              f"episodio {row['episode_length']:6.0f}", flush=True)

    def save_checkpoint(step, make_policy, params):
        del make_policy
        brax_model.save_params(os.path.join(args.out, 'checkpoints', f'{step:012d}.pkl'), params)

    keys = ('num_timesteps', 'num_envs', 'num_evals', 'num_eval_envs', 'learning_rate',
            'entropy_cost', 'discounting', 'unroll_length', 'batch_size', 'num_minibatches',
            'num_updates_per_batch', 'reward_scaling', 'clipping_epsilon', 'max_grad_norm',
            'normalize_observations', 'seed')
    _, params, _ = ppo.train(
        environment=env, eval_env=eval_env,
        episode_length=int(spec.env['episode_length']), action_repeat=1,
        randomization_fn=randomization_fn(env), network_factory=network_factory(spec),
        progress_fn=progress_fn, policy_params_fn=save_checkpoint,
        **{k: p[k] for k in keys if k in p})
    brax_model.save_params(os.path.join(args.out, 'params.pkl'), params)
    print(f'Hecho en {time.time() - start:.0f} s: {args.out}/params.pkl\n'
          f'Exportar: python -m gaitos_rl.export {args.out}')


if __name__ == '__main__':
    main()
