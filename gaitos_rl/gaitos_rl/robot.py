# Copyright 2026 Juan S. Cely G.
# Licensed under the Apache License, Version 2.0 (see LICENSE)
"""The robot as gaitos sees it, read from the installed gaitos files.

The robot file (gaitos_description/robots/<robot>_description/config/<robot>.yaml), its SRDF
(poses) and the MuJoCo backend file (gaitos_mujoco/params/<robot>_mujoco.yaml: model, base
body, feet) are the same ones the gaitos node loads, so the policy is trained on the robot it
will run on. Needs the gaitos workspace sourced (AMENT_PREFIX_PATH).
"""
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import yaml


def share_dir(package):
    """share/<package> of the sourced workspace"""
    for prefix in os.environ.get('AMENT_PREFIX_PATH', '').split(os.pathsep):
        path = os.path.join(prefix, 'share', package)
        if prefix and os.path.isdir(path):
            return path
    raise FileNotFoundError(
        f'{package} not found in AMENT_PREFIX_PATH: source the gaitos workspace '
        '(source install/setup.bash) before running gaitos_rl')


def resolve(uri):
    """package://<pkg>/<path> or a path"""
    if uri.startswith('package://'):
        pkg, _, rest = uri[len('package://'):].partition('/')
        return os.path.join(share_dir(pkg), rest)
    return uri


def ros_parameters(path):
    """The ros__parameters block of a gaitos parameter file"""
    with open(path) as f:
        data = yaml.safe_load(f)
    return data['/**']['ros__parameters']


@dataclass
class RobotDescription:
    name: str
    model: str            # model variant of gaitos_mujoco ('' or e.g. dex3)
    joints: list          # gaitos robot order (the order of the robot file)
    poses: dict           # SRDF group_state name -> {joint: value}
    mjcf: str             # MuJoCo scene of gaitos_mujoco
    base_body: str
    feet: dict            # foot name -> {'geoms': [geom names], 'bodies': [body names]}
    config: dict = field(default_factory=dict)   # ros__parameters of the robot file
    hold_gains: tuple = (100.0, 2.0)   # kp, kd of the model joints gaitos does not know
    limits: dict = field(default_factory=dict)   # joint -> (lower, upper, effort) of the URDF
    position_margin: float = 0.0       # of the actuators (PdPassthrough): targets stay inside

    def pose(self, name, joints=None):
        if name not in self.poses:
            raise KeyError(f'no pose {name} in the SRDF of {self.name} ({", ".join(self.poses)})')
        p = self.poses[name]
        return [p[j] for j in (joints or self.joints)]


def urdf_limits(urdf):
    """joint -> (lower, upper, effort) of a URDF: the limits gaitos enforces on every backend
    (targets clamped to the position limits, torques to the effort)"""
    out = {}
    for j in ET.parse(urdf).getroot().iter('joint'):
        lim = j.find('limit')
        if lim is not None and j.get('type') in ('revolute', 'prismatic'):
            out[j.get('name')] = (float(lim.get('lower', '-inf')), float(lim.get('upper', 'inf')),
                                  float(lim.get('effort', '0')))
    return out


def srdf_poses(path):
    poses = {}
    for gs in ET.parse(path).getroot().iter('group_state'):
        poses[gs.get('name')] = {j.get('name'): float(j.get('value')) for j in gs.iter('joint')}
    return poses


def urdf_parents(urdf):
    """child link -> (joint name, parent link, movable) of a URDF"""
    out = {}
    for j in ET.parse(urdf).getroot().iter('joint'):
        out[j.find('child').get('link')] = (j.get('name'), j.find('parent').get('link'),
                                            j.get('type') not in ('fixed', 'floating'))
    return out


def srdf_group(path, group, urdf=None):
    """Joints of an SRDF group: its joints, its chains (base_link to tip_link in the URDF) and
    its subgroups, in that order; [] if there is no such group"""
    # Definitions are the top level groups; a <group name=.../> inside one is a reference
    groups = {g.get('name'): g for g in ET.parse(path).getroot().findall('group')}
    parents = urdf_parents(urdf) if urdf else {}

    def joints_of(name, seen):
        g = groups.get(name)
        if g is None or name in seen:
            return []
        seen = seen | {name}
        out = []
        for e in g:
            if e.tag == 'joint':
                out.append(e.get('name'))
            elif e.tag == 'chain':
                if not urdf:
                    raise ValueError(f'SRDF group {name} is a chain: the URDF is needed')
                chain, link = [], e.get('tip_link')
                while link != e.get('base_link'):
                    if link not in parents:
                        raise ValueError(f'SRDF chain {name}: {link} is not below {e.get("base_link")}')
                    joint, link, movable = parents[link]
                    if movable:
                        chain.insert(0, joint)
                out += chain
            elif e.tag == 'group':
                out += joints_of(e.get('name'), seen)
        return out
    return joints_of(group, set())


def merged(base, over):
    """base updated with over, dictionaries merged key by key (as ROS 2 parameter files)"""
    out = dict(base)
    for k, v in over.items():
        out[k] = merged(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_robot(robot, model=''):
    """RobotDescription of a gaitos robot (go2, r1, nao) with its MuJoCo backend; `model` is a
    model variant of gaitos_mujoco (model:=<model>, e.g. dex3: the R1 with Dex3-1 hands), whose
    file params/<robot>_<model>_mujoco.yaml goes on top of the robot and backend files, as the
    launch does"""
    desc = share_dir('gaitos_description')
    config = ros_parameters(os.path.join(desc, 'robots', f'{robot}_description', 'config', f'{robot}.yaml'))
    params_dir = os.path.join(share_dir('gaitos_mujoco'), 'params')
    mujoco_params = ros_parameters(os.path.join(params_dir, f'{robot}_mujoco.yaml'))
    if model:
        path = os.path.join(params_dir, f'{robot}_{model}_mujoco.yaml')
        if not os.path.exists(path):
            raise FileNotFoundError(f'no model {model} for {robot}: {path} not found')
        variant = ros_parameters(path)
        config = merged(config, variant)
        mujoco_params = merged(mujoco_params, variant)
    r = config['robot']
    srdf = resolve(r['srdf'])
    joints = r.get('joints') or srdf_group(srdf, 'all', resolve(r['urdf']))
    hw = mujoco_params['hardware']
    # A foot is geoms (Go2: the foot spheres) or bodies (R1: all the collision geoms of the
    # ankle link), as in the MuJoCo backend file
    feet = {name: {'geoms': list(v.get('geoms', [] if v.get('bodies') else [name])),
                   'bodies': list(v.get('bodies', []))}
            for name, v in hw.get('feet', {}).items()}
    hold = hw.get('hold_gains', {})
    margins = [a.get('position_margin', 0.0) for a in config.get('actuators', {}).values()
               if isinstance(a, dict)]
    return RobotDescription(
        name=r.get('name', robot), model=model, joints=list(joints), poses=srdf_poses(srdf),
        mjcf=resolve(hw['model']), base_body=hw.get('base_body', r.get('base_link', 'base')),
        feet=feet, config=config,
        hold_gains=(float(hold.get('kp', 100.0)), float(hold.get('kd', 2.0))),
        limits=urdf_limits(resolve(r['urdf'])), position_margin=float(max(margins, default=0.0)))
