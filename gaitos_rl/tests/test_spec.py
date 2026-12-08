# Copyright 2026 Juan S. Cely G.
# Licensed under the Apache License, Version 2.0 (see LICENSE)
"""The spec is read from the same gaitos files the node loads"""
import numpy as np
import pytest
import yaml

from gaitos_rl.export import gaitos_parameters
from gaitos_rl.robot import load_robot, resolve, srdf_group
from gaitos_rl.spec import load_spec

pytestmark = pytest.mark.needs_gaitos

SDK_ORDER = [f'{leg}_{j}_joint' for leg in ('FR', 'FL', 'RR', 'RL') for j in ('hip', 'thigh', 'calf')]


def test_go2_robot_comes_from_the_gaitos_files():
    robot = load_robot('go2')
    assert len(robot.joints) == 12
    assert robot.mjcf.endswith('.xml')
    assert len(robot.feet) == 4
    assert 'stand' in robot.poses


def test_srdf_chains_and_nested_groups_resolve_to_joints():
    robot = load_robot('go2')
    r = robot.config['robot']
    legs = [j for g in r['legs']['groups'] for j in srdf_group(resolve(r['srdf']), g, resolve(r['urdf']))]
    assert sorted(legs) == sorted(SDK_ORDER)
    assert srdf_group(resolve(r['srdf']), 'no_such_group', resolve(r['urdf'])) == []


def test_go2_flat_spec(go2_spec):
    s = go2_spec
    assert s.joints == SDK_ORDER
    assert s.observation_size == 45            # 3 + 3 + 3 + 12 + 12 + 12
    assert [t for t, _, _ in s.terms][0] == 'base_ang_vel'
    np.testing.assert_allclose(s.default_q, [0.0, 0.9, -1.8] * 4)
    np.testing.assert_allclose(s.kp, 35.0)
    np.testing.assert_allclose(s.kd, 0.5)
    assert s.control_dt == pytest.approx(0.02)


def test_unknown_term_is_rejected(go2_spec, tmp_path):
    raw = yaml.safe_load(open(go2_spec.path))
    raw['policy']['observation']['terms'].append('foot_contacts')
    path = tmp_path / 'bad.yaml'
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match='foot_contacts'):
        load_spec(str(path))


def test_gaitos_parameters_carry_the_policy_section(go2_spec):
    p = gaitos_parameters(go2_spec, '/x/policy.onnx')['/**']['ros__parameters']
    c = p['controllers']['policy']
    assert c['plugin'] == 'gaitos_policy/PolicyController'
    assert c['model'] == '/x/policy.onnx'
    for k, v in go2_spec.policy.items():
        assert c[k] == v
    m = p['modes']['locomotion_rl']
    assert m['controller'] == 'policy' and 'stand_up' in m['allowed_from']
    assert 'locomotion_rl' in p['modes']['balance_stand']['allowed_from']
