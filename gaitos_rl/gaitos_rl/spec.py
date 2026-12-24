# Copyright 2026 Juan S. Cely G.
# Licensed under the Apache License, Version 2.0 (see LICENSE)
"""Training specification: the policy (PolicyController parameters), the environment, the
rewards and PPO. One YAML file (specs/*.yaml)."""
import os
from dataclasses import dataclass

import numpy as np
import yaml

from gaitos_rl.robot import RobotDescription, load_robot, merged, srdf_group, resolve

# Sizes of the observation terms; the definitions are those of gaitos_policy/PolicyController
TERMS = ('base_lin_vel', 'base_ang_vel', 'projected_gravity', 'velocity_command',
         'joint_pos', 'joint_vel', 'last_action', 'gait_phase', 'external_joints')


def term_size(term, n):
    return {'joint_pos': n, 'joint_vel': n, 'last_action': n, 'gait_phase': 2,
            'external_joints': n}.get(term, 3)


def per_element(v, n, what):
    v = list(v) if isinstance(v, (list, tuple)) else [v]
    if len(v) == 1:
        return np.full(n, float(v[0]))
    if len(v) != n:
        raise ValueError(f'{what}: {len(v)} values for {n} elements')
    return np.asarray(v, dtype=float)


@dataclass
class Spec:
    path: str
    raw: dict
    robot: RobotDescription
    joints: list              # policy order
    default_q: np.ndarray     # policy order
    action_scale: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    terms: list               # [(name, size, scale array)]
    max_command: np.ndarray
    # The other joints of the robot: PolicyController holds them in default_pose with `gains`
    hold_joints: list = None
    hold_q: np.ndarray = None
    hold_kp: np.ndarray = None
    hold_kd: np.ndarray = None

    @property
    def policy(self):
        return self.raw['policy']

    @property
    def env(self):
        return self.raw['env']

    @property
    def rewards(self):
        return self.raw['rewards']

    @property
    def ppo(self):
        return self.raw['ppo']

    @property
    def network(self):
        return self.raw.get('network', {})

    @property
    def control_dt(self):
        return 1.0 / float(self.policy['rate'])

    @property
    def observation_size(self):
        return sum(s for _, s, _ in self.terms)


def resolve_gains(gains, robot, joints, default=None):
    """kp, kd per joint from a gaitos `gains` block (default, all, legs, SRDF groups, joints).
    default (kp, kd): for joints no entry names, as gaitos does (read_gains: 20, 0.5); None:
    every joint needs a kp"""
    srdf = resolve(robot.config['robot']['srdf'])
    urdf = resolve(robot.config['robot']['urdf'])
    leg_groups = robot.config['robot'].get('legs', {}).get('groups', [])
    legs = {j for g in leg_groups for j in srdf_group(srdf, g, urdf)}
    kp = np.full(len(joints), default[0] if default else 0.0)
    kd = np.full(len(joints), default[1] if default else 0.0)

    def apply(entry, members):
        for i, j in enumerate(joints):
            if j in members:
                kp[i] = entry.get('kp', kp[i])
                kd[i] = entry.get('kd', kd[i])
    for key in ('default', 'all'):
        if key in gains:
            apply(gains[key], set(joints))
    for key, entry in gains.items():
        if key in ('default', 'all') or key in robot.joints:
            continue
        members = legs if key == 'legs' else set(srdf_group(srdf, key, urdf))
        if not members:
            raise ValueError(f'gains: {key} is not a joint or an SRDF group')
        apply(entry, members)
    for key, entry in gains.items():
        if key in joints:
            apply(entry, {key})
    if np.any(kp <= 0):
        missing = [j for j, k in zip(joints, kp) if k <= 0]
        raise ValueError(f'gains: no kp for {missing}')
    return kp, kd


def read_raw(path):
    """The YAML of a spec; `extends: <file>` (relative to it) starts from another spec, merged key
    by key (lists replaced)"""
    with open(path) as f:
        raw = yaml.safe_load(f)
    base = raw.pop('extends', None)
    if base:
        raw = merged(read_raw(os.path.join(os.path.dirname(os.path.abspath(path)), base)), raw)
    return raw


def load_spec(path):
    raw = read_raw(path)
    robot = load_robot(raw['robot'], raw.get('model', ''))
    p = raw['policy']
    joints = p.get('joints') or robot.joints
    unknown = [j for j in joints if j not in robot.joints]
    if unknown:
        raise ValueError(f'policy.joints not in {robot.name}: {unknown}')
    n = len(joints)
    default_q = np.asarray(robot.pose(p.get('default_pose', 'stand'), joints), dtype=float)
    if p.get('default_positions'):
        default_q = per_element(p['default_positions'], n, 'default_positions')
    obs = p.get('observation', {})
    names = obs.get('terms', ['base_lin_vel', 'base_ang_vel', 'projected_gravity',
                              'velocity_command', 'joint_pos', 'joint_vel', 'last_action'])
    scales = obs.get('scales', {}) or {}
    terms = []
    for t in names:
        if t not in TERMS:
            raise ValueError(f'unknown observation term {t} (gaitos_policy has {", ".join(TERMS)})')
        size = term_size(t, n)
        terms.append((t, size, per_element(scales.get(t, [1.0]), size, f'observation.scales.{t}')))
    kp, kd = resolve_gains(p.get('gains', {}), robot, joints)
    hold = [j for j in robot.joints if j not in joints]
    hold_kp, hold_kd = resolve_gains(p.get('gains', {}), robot, hold, default=(20.0, 0.5))
    hold_q = np.asarray(robot.pose(p.get('default_pose', 'stand'), hold), dtype=float)
    return Spec(
        path=os.path.abspath(path), raw=raw, robot=robot, joints=list(joints), default_q=default_q,
        action_scale=per_element(p.get('action_scale', [0.25]), n, 'action_scale'), kp=kp, kd=kd,
        terms=terms, max_command=np.asarray(p.get('max_command', [1.0, 0.5, 1.0]), dtype=float),
        hold_joints=hold, hold_q=hold_q, hold_kp=hold_kp, hold_kd=hold_kd)
