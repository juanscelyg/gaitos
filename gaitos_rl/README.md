# gaitos_rl

[← Controllers](../docs/controllers.md#learned-policies-gaitos_policy) · Step by step:
[Go2 with a learned policy](../docs/tutorials/go2_rl.md)

Trains locomotion policies with reinforcement learning (MuJoCo MJX + Brax PPO, thousands of
parallel environments on one GPU) and exports them for
[`gaitos_policy/PolicyController`](../gaitos_policy/README.md). It is not a ROS package (it has
a `COLCON_IGNORE`): it runs in its own Python venv, because JAX needs Python ≤ 3.12 and the
ROS rolling Python is 3.14. It reads the robot from the installed gaitos files, so source the
workspace first.

```
specs/go2_flat.yaml ──train──▶ runs/go2_flat/params.pkl ──export──▶ export/policy.onnx
                                                                    export/go2_policy.yaml
                                                         ──sim2sim──▶ gaitos + MuJoCo, measured
```

## Setup (once)

```bash
src/gaitos/gaitos_rl/scripts/setup_env.sh          # --cpu without an NVIDIA GPU
```

Everything goes into `<ws>/.venvs` (no sudo, nothing in `$HOME`): uv, a Python 3.12, its cache
and the `gaitos_rl` venv with JAX (CUDA 12), Brax 0.14.2, MuJoCo/MJX 3.5.0 (the MuJoCo of
`gaitos_mujoco`), ONNX and ONNX Runtime. Brax 0.14 needs JAX < 0.9.

## Train, export, check

```bash
source install/setup.bash
cd src/gaitos/gaitos_rl
PY=../../../.venvs/gaitos_rl/bin/python

$PY -m gaitos_rl.train specs/go2_flat.yaml --out runs/go2_flat     # --timesteps 2000000 --envs 1024: smoke test
$PY -m gaitos_rl.export runs/go2_flat                               # --checkpoint runs/go2_flat/checkpoints/<step>.pkl
python3 -m gaitos_rl.sim2sim runs/go2_flat/export/go2_policy.yaml   # the system Python (rclpy); --sim gazebo
```

- **train** writes `spec.yaml` (the spec used), `ppo.yaml`, `progress.csv` (reward and each
  reward term per evaluation), `checkpoints/<step>.pkl` and `params.pkl`.
- **export** builds the ONNX graph from the weights (observation normalization learned in
  training → policy MLP → `tanh` of the action mean, the deterministic action), checks it
  against the JAX policy (it refuses to write anything if they differ by more than 1e-4) and
  writes the gaitos parameter file: the `policy` controller with the `policy` section of the
  spec copied as is, and the `locomotion_rl` mode.
- **sim2sim** launches `gaitos_mujoco` (or `gaitos_gazebo` headless, `--sim gazebo`) with that file and runs stand_up → `locomotion_rl` →
  a list of commands (`--commands "vx,vy,wz;..."`, `--hold` seconds each). It prints the
  measured body velocity (simulator ground truth) against each command, and fails if the base
  drops, tilts or the node leaves the mode. This is the real gaitos stack: the C++ observation,
  the PD of the backend and the full MuJoCo model with every contact.

Then run it like any gaitos controller:

```bash
ros2 launch gaitos_mujoco sim.launch.py robot:=go2 params:=$PWD/runs/go2_flat/export/go2_policy.yaml
ros2 service call /go2/mode/stand_up std_srvs/srv/Trigger
ros2 service call /go2/mode/locomotion_rl std_srvs/srv/Trigger
ros2 topic pub -r 10 /go2/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.5}}"
```

## The spec

One YAML per task ([`specs/go2_flat.yaml`](specs/go2_flat.yaml)):

| Section | What |
|---|---|
| `robot` | gaitos robot: `gaitos_description/robots/<robot>_description/config/<robot>.yaml` (joints, SRDF poses and groups) and `gaitos_mujoco/params/<robot>_mujoco.yaml` (MJCF, base body, feet) |
| `policy` | **the PolicyController parameters**, same names and meaning (`rate`, `joints`, `default_pose`/`default_positions`, `action_scale`, `clip_actions`, `observation.terms`/`scales`, `max_command`, `gains`). The environment is built from them and export copies them unchanged, so training and gaitos cannot disagree |
| `network` | hidden layers of the policy and value MLPs, activation (`swish`, `elu`, `relu`, `tanh`) |
| `env` | physics step, episode length, termination (base height, tilt), command ranges, observation noise, domain randomization (friction, base mass, PD gains, pushes) |
| `rewards` | weights of the reward terms (legged_gym style: velocity tracking, posture, torques, action rate, feet air time, ...) |
| `ppo` | Brax PPO arguments |

The environment applies the action as gaitos does: `q_target = default + action_scale ·
clip(a)` held for one policy period, and a PD with the policy `gains` evaluated every physics
step with the torque clamped to the actuator limits (as `gaitos_mujoco`). The observation is
computed with the definitions of `PolicyController` (the tests check them).

**The training model.** MJX does not collide meshes, boxes against cylinders, etc. The
training model is the gaitos MJCF without meshes and with only foot–floor contacts; a fall is
detected from the base height and tilt, not from body contacts. sim2sim runs the full model,
which is where knees or the body touching the ground show up.

## Tests

```bash
source install/setup.bash
cd src/gaitos/gaitos_rl
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ../../../.venvs/gaitos_rl/bin/python -m pytest tests
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` keeps pytest from loading the ROS plugins (Python 3.14) that
`setup.bash` puts in `PYTHONPATH`. The tests run on the CPU (they do not disturb a training on
the GPU): spec and SRDF group reading, the observation layout and conventions (MuJoCo `w, x, y,
z` quaternions, gravity and angular velocity in the body frame, policy joint order vs MJCF
order), and that the exported ONNX equals the Brax policy.

## Limits

- Flat ground, joystick velocity commands, MLP policies; no recurrent policies, no terrain,
  no height scan (gaitos has no such observation term).
- `gait_phase` is supported but `go2_flat` does not use it.
- Go2 only has a spec; R1 and NAO need their own (and the MJX contact limits apply to their
  feet geometry).
- Speed on an RTX 4070 (8 GB): see [status](../docs/status.md).
