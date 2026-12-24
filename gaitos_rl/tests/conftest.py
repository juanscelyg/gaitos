# Copyright 2026 Juan S. Cely G.
# Licensed under the Apache License, Version 2.0 (see LICENSE)
import os

import pytest

# Tests run on the CPU: they are small and must not compete with a training on the GPU
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

HERE = os.path.dirname(os.path.abspath(__file__))
GO2_FLAT = os.path.join(HERE, '..', 'specs', 'go2_flat.yaml')
R1_FLAT = os.path.join(HERE, '..', 'specs', 'r1_flat.yaml')


def pytest_collection_modifyitems(config, items):
    from gaitos_rl.robot import share_dir
    try:
        share_dir('gaitos_description')
        share_dir('gaitos_mujoco')
    except FileNotFoundError:
        skip = pytest.mark.skip(reason='source the gaitos workspace (install/setup.bash)')
        for item in items:
            if 'needs_gaitos' in item.keywords:
                item.add_marker(skip)


def pytest_configure(config):
    config.addinivalue_line('markers', 'needs_gaitos: needs the gaitos workspace sourced')


@pytest.fixture(scope='session')
def go2_spec():
    from gaitos_rl.spec import load_spec
    return load_spec(GO2_FLAT)


@pytest.fixture(scope='session')
def r1_spec():
    from gaitos_rl.spec import load_spec
    return load_spec(R1_FLAT)


R1_FULLBODY = os.path.join(HERE, '..', 'specs', 'r1_fullbody.yaml')


@pytest.fixture(scope='session')
def r1_fullbody_spec():
    from gaitos_rl.spec import load_spec
    return load_spec(R1_FULLBODY)
