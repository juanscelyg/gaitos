# Go2 with a learned policy (train, export, run)

[← Tutorials](README.md)

Train a walking policy for the Go2 with reinforcement learning in
[`gaitos_rl`](../../gaitos_rl/README.md) (MuJoCo MJX + Brax PPO, 4096 robots in parallel on one
GPU), export it, check it in gaitos, and run it as a gaitos controller
([`gaitos_policy/PolicyController`](../../gaitos_policy/README.md)) in MuJoCo, Gazebo or on the
robot, with the modes, `cmd_vel` and the safety of gaitos around it.

| MuJoCo (the physics of the training) | Gazebo (a physics the policy never saw) |
|:---:|:---:|
| ![Go2 walking forward, sideways, turning and backwards with a learned policy in MuJoCo](../media/go2_mujoco_rl.gif) | ![Go2 walking forward, sideways, turning and backwards with the same learned policy in Gazebo](../media/go2_gazebo_rl.gif) |
| stand_up → locomotion_rl → 0.8 m/s → 0.4 m/s sideways → 0.5 m/s turning 0.8 rad/s → −0.4 m/s → stop | stand_up → locomotion_rl → 0.5 m/s → 0.3 m/s sideways → 0.8 rad/s → −0.4 m/s → stop |

The same policy and parameter file in both (100M steps, 1 h 41 min on an RTX 4070).

```
                 gaitos_rl (own Python venv, GPU)                           gaitos (ROS 2)
specs/go2_flat.yaml ─train─▶ params.pkl ─export─▶ policy.onnx + go2_policy.yaml ─▶ PolicyController
       │                                         (checked against JAX)              in a mode
       └─ robot, poses, MJCF and feet read from the installed gaitos files    ─sim2sim─▶ measured
```

## How it works

gaitos trains walking policies and runs them as one more controller, without changes to the
node, its cycle or its modes. Two packages:

- **`gaitos_policy`** (C++, ONNX Runtime 1.23): the `PolicyController` plugin. At the policy
  rate (decimation of the gaitos cycle) it builds the observation from configurable terms
  (`base_lin_vel`, `base_ang_vel`, `projected_gravity`, `velocity_command`, `joint_pos`,
  `joint_vel`, `last_action`, `gait_phase`, each scaled and clipped) out of the gaitos robot
  state, runs the ONNX model, and holds `q* = q_default + action_scale · clip(a)` for the joint
  PD of the hardware backend (`kp`, `kd` per SRDF group or joint). Joints are mapped by name
  between the policy order and the robot one; the model size is checked against the observation
  at start; mode switches blend the targets. A mode (`LocomotionMode`) feeds it `cmd_vel` and
  `goal_pose`, and the rest of gaitos stays around it: joint limits, fall detection and the safe
  mode, estimator, odometry, TF, remote, `status`.
- **`gaitos_rl`** (Python, its own venv: JAX needs Python ≤ 3.12): training with MuJoCo MJX and
  Brax PPO, thousands of robots in parallel on one GPU. A spec (YAML) holds the task; its
  `policy` section *is* the `PolicyController` parameter block, the environment is built from it
  and the export copies it unchanged, so training and runtime cannot disagree on joint order,
  default pose, scales or gains. The robot (joints, SRDF poses and groups, MJCF, feet) is read
  from the installed gaitos files. The environment reproduces the gaitos side: the same
  observation definitions (checked by tests), the action held for one policy period, and the PD
  evaluated every physics step with the torque clamped to the motor limits, as
  `gaitos_mujoco` does. Domain randomization (foot friction, base mass, PD gains, pushes) and
  observation noise; legged_gym style rewards.

- **Export**: the ONNX graph is built from the weights: observation normalization with the
  statistics learned in training, the policy MLP and the deterministic action (`tanh` of the
  mean). It is compared with the JAX policy before anything is written (max difference 1e-4).
- **sim2sim**: runs the exported file in the real gaitos stack (C++ observation, backend PD, the
  full model with every contact: MJX only collides the feet with the floor in training) in
  MuJoCo or in Gazebo, a physics engine the policy never saw, and measures velocity tracking
  against the simulator ground truth.

Policies trained elsewhere (Isaac Lab, legged_gym, MuJoCo Playground) run the same way with
their ONNX file and a parameter file ([gaitos_policy](../../gaitos_policy/README.md)).

Limits: flat ground, MLP policies (no recurrent ones, no height scan); specs for the Go2 and
the R1 ([R1 with a learned policy](r1_rl.md)); not tried on the real robots yet.

## 1. Before starting

- The workspace built and sourced (main README). The robot files of gaitos are read from
  `install/`, so the same model, joints and poses are used in training and in gaitos.
- For training: an NVIDIA GPU with a CUDA 12 driver (`nvidia-smi`). 8 GB is enough for 4096
  environments. Without a GPU it runs on the CPU, slowly: fine for the tests and to try a few
  thousand steps, not for a full training.
- Nothing needs sudo; everything goes into `~/ws/legged_ws/.venvs`.

```bash
cd ~/ws/legged_ws
source install/setup.bash
export ROS_DOMAIN_ID=10        # any free domain
```

## 2. The training environment (once)

```bash
src/gaitos/gaitos_rl/scripts/setup_env.sh          # --cpu without an NVIDIA GPU
```

`gaitos_rl` is not built by colcon (`COLCON_IGNORE`): JAX needs Python ≤ 3.12 and ROS rolling
uses 3.14. The script installs uv, a Python 3.12 and a venv in `.venvs/gaitos_rl` with JAX
(CUDA 12), Brax 0.14.2, MuJoCo / MJX 3.5.0 (the MuJoCo of `gaitos_mujoco`), ONNX and ONNX
Runtime, and ends printing the JAX devices: `[CudaDevice(id=0)]` means the GPU is in use.

Check it with the tests (CPU, ~30 s; they do not disturb a training running on the GPU):

```bash
cd src/gaitos/gaitos_rl
PY=~/ws/legged_ws/.venvs/gaitos_rl/bin/python
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $PY -m pytest tests      # 20 passed
```

From here on, the commands are run from `src/gaitos/gaitos_rl` with `PY` set and the workspace
sourced.

## 3. The spec

A training task is one YAML file. [`specs/go2_flat.yaml`](../../gaitos_rl/specs/go2_flat.yaml)
is the Go2 on flat ground following velocity commands:

```yaml
robot: go2                       # gaitos_description go2.yaml + gaitos_mujoco go2_mujoco.yaml
policy:                          # = the PolicyController parameters, exported as they are
  rate: 50.0
  joints: [FR_hip_joint, FR_thigh_joint, FR_calf_joint, ...]   # SDK order
  default_positions: [0.0, 0.9, -1.8, ...]
  action_scale: [0.5]
  max_command: [1.0, 0.5, 1.0]
  observation:
    terms: [base_ang_vel, projected_gravity, velocity_command, joint_pos, joint_vel, last_action]
    scales: {base_ang_vel: [0.25], joint_vel: [0.05]}
  gains:
    legs: {kp: 35.0, kd: 0.5}
network: {policy: [128, 128, 128, 128], value: [256, 256, 256, 256, 256], activation: swish}
env: ...                         # physics step, termination, commands, noise, randomization
rewards: ...                     # weights of the reward terms
ppo: ...                         # Brax PPO: 100M steps, 4096 environments, ...
```

The key is the `policy` section: the environment is built from it (observation, action, PD
gains) and the export copies it unchanged into the gaitos parameter file, so there is nothing
to keep in sync by hand. `base_lin_vel` is left out on purpose: in gaitos it comes from the
state estimator, which is less accurate than the simulator truth a policy would get used to.

## 4. A short run first (~8 min)

```bash
$PY -m gaitos_rl.train specs/go2_flat.yaml --out runs/smoke --timesteps 2000000 --envs 1024
```

It compiles the environment (about 2 min), evaluates and saves a checkpoint per evaluation.
What to look at: `episode` (average episode length of the evaluation, in control steps, 1000
at most) goes from ~80 (the robot falls at once) to ~990 (it no longer falls). It does not walk
yet: this run only checks that everything works.

## 5. The full training (~1 h 45 min on an RTX 4070)

```bash
$PY -m gaitos_rl.train specs/go2_flat.yaml --out runs/go2_flat
```

`runs/` is ignored by git. In `runs/go2_flat`:

| File | |
|---|---|
| `spec.yaml`, `ppo.yaml` | the spec and the PPO arguments used (the export reads this copy) |
| `progress.csv` | one row per evaluation: step, time, reward, episode length, each reward term |
| `checkpoints/<step>.pkl` | the parameters at each evaluation |
| `params.pkl` | the final parameters (normalizer, policy, value) |

The run of this tutorial (100M steps, 4096 environments, ≈17k steps/s):

| Steps | 0 | 10M | 20M | 30M | 40M | 50M | 60M | 81M | 101M |
|---|---|---|---|---|---|---|---|---|---|
| Reward | −1.0 | 18.7 | 25.6 | 26.8 | 26.5 | 26.9 | 27.3 | 27.2 | 27.3 |
| Episode (of 1000) | 79 | 985 | 1000 | 1000 | 986 | 989 | 996 | 989 | 993 |

The robot stops falling after ~10M steps; the rest of the training improves how well it
follows the commands (the `tracking_*` columns of `progress.csv`). The reward levels off after
~60M steps. Evaluation episodes below 1000 later on are a few falls among the 128 evaluation
robots (they also get the random pushes and commands of the training).

**Less GPU memory**: `--envs 2048` (and fewer `ppo.batch_size` × `num_minibatches` if needed:
`batch_size · num_minibatches` must be a multiple of `num_envs`).

## 6. Export

```bash
$PY -m gaitos_rl.export runs/go2_flat
# ONNX = JAX (max diff 3.8e-06); 45 observations -> 12 actions
#   .../runs/go2_flat/export/policy.onnx
#   .../runs/go2_flat/export/go2_policy.yaml
```

`--checkpoint runs/go2_flat/checkpoints/<step>.pkl` exports an intermediate one (it can be done
while the training runs; add `JAX_PLATFORMS=cpu` so as not to take GPU memory from it).

`policy.onnx` is one graph: `(obs − mean) / std` with the statistics learned in training → the
policy MLP → `tanh` of the action mean (the deterministic action). Before writing anything the
export compares it with the JAX policy on random observations and refuses if they differ by
more than 1e-4. `go2_policy.yaml` adds to the Go2 parameters:

```yaml
controllers:
  policy:
    plugin: gaitos_policy/PolicyController
    model: /.../runs/go2_flat/export/policy.onnx
    rate: 50.0                     # ... the policy section of the spec
modes:
  locomotion_rl:
    plugin: gaitos_modes/LocomotionMode
    controller: policy
    allowed_from: [balance_stand, stand_up, locomotion, locomotion_mpc, locomotion_rl]
  balance_stand:
    allowed_from: [stand_up, recovery_stand, locomotion, sit, balance_stand, locomotion_rl]
```

## 7. Check it in gaitos (sim2sim)

```bash
python3 -m gaitos_rl.sim2sim runs/go2_flat/export/go2_policy.yaml               # MuJoCo
python3 -m gaitos_rl.sim2sim runs/go2_flat/export/go2_policy.yaml --sim gazebo  # Gazebo, headless
```

With the system `python3` (it is a ROS node). It launches the simulator with the exported file,
calls `stand_up`, then `locomotion_rl`, and holds each command 6 s (`--commands
"vx,vy,wz;..."`, `--hold`). It prints the mean body velocity of the second half of each command
(the simulator ground truth) and fails if the base drops below 0.15 m, tilts over 0.8 rad or
the node leaves `locomotion_rl`. The launch output goes to `sim2sim_launch.log` next to the
yaml.

This is the real test: the C++ observation of `PolicyController`, the PD of the backend and the
full robot model with every contact (training only has the feet against the floor), and with
`--sim gazebo` a physics engine the policy never saw. The policy of this tutorial:

| Command (vx, vy, wz) | MuJoCo | Gazebo |
|---|---|---|
| 0.5, 0, 0 | 0.61, −0.02, 0.00 | 0.62, −0.01, 0.00 |
| 1.0, 0, 0 | 1.00, 0.00, −0.02 | 1.15, 0.01, −0.01 |
| 0, 0.4, 0 | 0.01, 0.46, 0.04 | 0.01, 0.48, 0.12 |
| 0, 0, 0.8 | −0.02, −0.02, 0.86 | 0.01, −0.01, 1.14 |
| −0.4, 0, 0 | −0.53, 0.00, 0.01 | −0.50, 0.00, 0.01 |
| 0.6, 0, 0.5 | 0.66, −0.03, 0.53 | 0.68, −0.02, 0.69 |
| 0, 0, 0 | 0.00, 0.00, 0.00 | 0.00, 0.00, 0.00 |
| mean error · lowest base · largest tilt | 0.07 · 0.29 m · 0.05 rad | 0.15 · 0.28 m · 0.11 rad |

No falls in either. In Gazebo it turns faster than commanded (0.8 → 1.14 rad/s): the contact
model of the feet is different and the policy was not trained for it.

## 8. Run it

This policy comes with gaitos: [`gaitos_policy/models/go2_flat.onnx`](../../gaitos_policy/models/go2_flat.onnx),
loaded by the Go2 configuration (`gaitos_description/robots/go2_description/config/go2.yaml`), so
every Go2 launch has `locomotion_rl`:

```bash
ros2 launch gaitos_mujoco sim.launch.py robot:=go2               # or gaitos_gazebo
```

A policy of your own (a new training or export) goes on top as params, and replaces it value by
value:

```bash
ros2 launch gaitos_mujoco sim.launch.py robot:=go2 \
  params:=$PWD/runs/go2_flat/export/go2_policy.yaml
```

To make a new export the default, copy its `policy.onnx` over `gaitos_policy/models/go2_flat.onnx`
and its `policy` section into `go2.yaml` (the observation, gains and pose must match the spec
it was trained with).

In another terminal (`source install/setup.bash`, same `ROS_DOMAIN_ID`):

```bash
ros2 service call /go2/mode/stand_up std_srvs/srv/Trigger
ros2 service call /go2/mode/locomotion_rl std_srvs/srv/Trigger
ros2 topic pub -r 10 /go2/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.6}, angular: {z: 0.4}}"
# Ctrl-C: no cmd_vel for 0.5 s is a zero command; the policy trots in place / stands
ros2 service call /go2/mode/balance_stand std_srvs/srv/Trigger    # back to the classic controllers
ros2 service call /go2/mode/stand_down std_srvs/srv/Trigger
```

- **Switching**: `locomotion_rl` can be entered from `stand_up`, `balance_stand` and the other
  walking modes, and left to any of them. Each switch blends the joint targets over
  `blend_time` (0.5 s). From `balance_stand`, a `cmd_vel` starts the classic `locomotion`
  (`on_twist`); call `locomotion_rl` first to walk with the policy.
- **Limits**: commands are clamped to `max_command` (1.0, 0.5, 1.0) before they reach the policy;
  it was trained in vx ±1, vy ±0.5, wz ±1 m/s and rad/s.
- **What gaitos still does**: joint limits, fall detection and the safe mode, `status`,
  `odometry` and TF from its estimator, the joystick (`teleop.joy.enabled`), `goal_pose`
  while walking. `ros2 topic echo /go2/status` shows `controller: policy`.
- **Keeping a policy**: copy `policy.onnx` and `go2_policy.yaml` into a package of yours and set
  `model: package://<your_pkg>/models/policy.onnx` (the exported path is absolute and points into
  `runs/`). Write every value of the `policy` section: one left out keeps the value of `go2.yaml`.

## 9. On the real Go2

The same parameter file goes on top of the real robot parameters
([Go2 real](go2_real.md)). This policy has only been tried in simulation. Before it:

1. Read [Safety and the real robot](../safety.md) and follow its first-run sequence with the
   classic modes.
2. Run it in Gazebo too (another physics than the training one); a policy that only works in
   MuJoCo will not work on the robot.
3. Start in `dry_run` (nothing is written) and check `ros2 topic echo /go2/status` and the joint
   targets; then hang the robot, then on the ground with the remote in hand (`L2+B`: emergency
   stop).
4. The PD gains of the policy (kp 35, kd 0.5) are those of the training: other gains change the
   behaviour.

## 10. Your own training

| To | Change in the spec |
|---|---|
| walk faster | `env.command` ranges and `policy.max_command` (both), more `num_timesteps` |
| smoother / less energy | `rewards.action_rate`, `rewards.torques` (more negative) |
| higher feet / longer steps | `rewards.feet_air_time` |
| more robust | `env.randomization` (friction, mass, PD gains, pushes), `env.noise` |
| a gait clock | add `gait_phase` to `observation.terms` (`phase_period`) |
| a bigger network | `network.policy` (export supports `swish`, `elu`, `relu`, `tanh`) |

Reward terms used by `go2_flat` (`gaitos_rl/envs/joystick.py`; each weighted by
`rewards.<name>`, the sum times the control period, clipped at 0, plus `termination` on a fall;
the biped terms of the R1 are in the [gaitos_rl README](../../gaitos_rl/README.md#reward-terms)):

| Term | |
|---|---|
| `tracking_lin_vel`, `tracking_ang_vel` | exp(−error² / `tracking_sigma`) of the body vx, vy and of wz against the command |
| `lin_vel_z`, `ang_vel_xy` | vertical velocity, roll and pitch rates (squared) |
| `orientation` | gravity in the body xy (tilt) |
| `torques`, `action_rate` | Σ τ², Σ (aₜ − aₜ₋₁)² |
| `feet_air_time` | at each touchdown, air time − 0.1 s (only with a command) |
| `stand_still`, `pose` | distance to the default pose (without a command / always) |
| `termination` | the base below `min_base_height` or tilted over `max_tilt` |

A new spec for the same robot is a copy of `go2_flat.yaml` with another name. Another robot
needs its `policy` section (its joints, default pose, gains) and its `env` values (heights,
tilt): [R1 with a learned policy](r1_rl.md) is that done for a humanoid. The training model
keeps only the contacts of the feet of `gaitos_mujoco/params/<robot>_mujoco.yaml` (geoms or
bodies), and MJX does not collide every geometry pair (meshes, box against cylinder): check the
feet of the robot collide in MJX before training.

## 11. Problems

| Symptom | Cause |
|---|---|
| `jax.devices()` shows `CpuDevice` | the CUDA driver is not seen; the training would take days. `nvidia-smi`, then `setup_env.sh` again |
| `RESOURCE_EXHAUSTED` / out of memory | fewer `--envs`; another process using the GPU |
| `module 'jax' has no attribute 'device_put_replicated'` | JAX ≥ 0.9; Brax 0.14 needs < 0.9 (`setup_env.sh` pins it) |
| `source the gaitos workspace` | `source install/setup.bash` before running `gaitos_rl` |
| pytest: `No module named 'osrf_pycommon'` | `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` (the ROS pytest plugins) |
| gaitos: `<model> takes N observations, the configured terms give M` | the yaml and the ONNX of different specs: export again |
| sim2sim: `gaitos did not come up` | see `sim2sim_launch.log`; another gaitos in the same `ROS_DOMAIN_ID` |
| walks in MuJoCo, falls in Gazebo | more `env.randomization` (friction, PD gains), more pushes, train again |

## 12. Remake the clips

From `src/gaitos`:

```bash
PARAMS=$PWD/gaitos_rl/runs/go2_flat/export/go2_policy.yaml \
docs/tools/record_mujoco.sh go2 docs/media/go2_mujoco_rl.gif 2 16 "--distance 1.7 --azimuth 135 --elevation -18" \
  --at 0.5 "mode stand_up" --at 3 "mode locomotion_rl" --at 3.5 "vel 0.8 0 0" --at 7 "vel 0 0.4 0" \
  --at 9.5 "vel 0.5 0 0.8" --at 13 "vel -0.4 0 0" --at 15 "stop"
```

`PARAMS` adds parameter files to the recording (comma separated). The Gazebo clip (fixed camera,
real time, about 1 min):

```bash
PARAMS=$PWD/gaitos_rl/runs/go2_flat/export/go2_policy.yaml GIF_OPTS="--skip 11" \
CAM="1.2 -3.0 0.9 0 0.15 1.5708" docs/tools/record_gazebo.sh go2 empty docs/media/go2_gazebo_rl.gif \
  wait:14 mode:stand_up wait:4 mode:locomotion_rl wait:1 vel:0.5,0,0 wait:3 vel:0,0.3,0 wait:3 \
  vel:0,0,0.8 wait:3 vel:-0.4,0,0 wait:3 stop wait:2
```
