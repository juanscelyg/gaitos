# R1 with a learned policy (train, export, run)

[← Tutorials](README.md)

Train a walking policy for the R1 humanoid with reinforcement learning in
[`gaitos_rl`](../../gaitos_rl/README.md), export it, check it in gaitos and run it as a gaitos
controller ([`gaitos_policy/PolicyController`](../../gaitos_policy/README.md)) in MuJoCo or
Gazebo, next to the classic ZMP / LIPM walking of the R1. It is the
[Go2 tutorial](go2_rl.md) applied to a biped: the same packages, commands and files. This page
explains what changes for a humanoid and gives the R1 numbers; for the parts that are the same,
it links to the Go2 page.

| MuJoCo (the physics of the training) | Gazebo (a physics the policy never saw) |
|:---:|:---:|
| ![R1 walking forward, turning in place both ways and turning while walking with a learned policy in MuJoCo](../media/r1_mujoco_rl.gif) | ![R1 walking forward, turning in place and turning while walking with the same learned policy in Gazebo](../media/r1_gazebo_rl.gif) |
| locomotion_rl → 0.6 m/s → 0.6 rad/s → 0.4 m/s turning 0.4 rad/s → −0.6 rad/s → 0.3 m/s → stop | locomotion_rl → 0.3 m/s → 0.6 rad/s → 0.3 m/s turning 0.4 rad/s → stop |

The same policy and parameter file in both (200M steps, 5 h 40 min on an RTX 4070). It follows
forward walking and turning in both simulators with the same error (0.14 and 0.13, see
[sim2sim](#5-check-it-in-gaitos-sim2sim)); it does not walk sideways or backwards.

```
                 gaitos_rl (own Python venv, GPU)                           gaitos (ROS 2)
specs/r1_flat.yaml ─train─▶ params.pkl ─export─▶ policy.onnx + r1_policy.yaml ─▶ PolicyController
       │                                        (checked against JAX)              in a mode
       └─ robot, poses, MJCF and feet read from the installed gaitos files   ─sim2sim─▶ measured
```

## What changes from the Go2

| | Go2 | R1 |
|---|---|---|
| Robot | quadruped, 15 kg, 12 joints | humanoid, 29 kg, 26 joints (+ 5 only in the MuJoCo model) |
| Joints of the policy | all 12 | the 12 of the legs; waist and arms held in `stand` |
| Observation | 45: angular velocity, gravity, command, joint positions, velocities, last action | 47: the same + `gait_phase` (sin, cos of a 0.8 s clock) |
| PD gains | 35 / 0.5 | hips 100 / 2, knees 150 / 4, ankles 40 / 2 (unitree_rl_gym G1) |
| Feet in training | 4 spheres (geoms) | 2 bodies: a box and 4 spheres each |
| Extra randomization | | `armature`, `joint_damping`, `joint_friction`, `action_delay`, a wide `kd_scale` |
| Extra rewards | `feet_air_time` | `feet_phase`, `feet_slip`, `feet_distance`, `alive`, `joint_acc`, per-joint `pose_weights` |
| Network | 4 × 128 | 512-256-128 (policy and value) |
| Commands | vx ±1, vy ±0.5, wz ±1 | vx −0.5…0.8, vy ±0.3, wz ±0.8 |
| Physics speed (MJX, 4096 robots) | 199k steps/s | 81k steps/s (2.5× slower) |
| Training | 100M steps, 1 h 41 min | 200M steps, 5 h 40 min |

Why each change:

- **Only the legs.** The arms are not needed to walk, and a smaller action space trains faster
  and is easier to check. `PolicyController` already holds the joints that are not its own in
  `default_pose` with the `gains` of its block, so the training does the same: the waist (300 /
  5), arms (100 / 2) and wrists (50 / 2) are held in `stand` with the gains of the R1 file. The
  MuJoCo model of the R1 also has a waist pitch and two wrist joints per arm that gaitos does not
  know; `MujocoHardware` holds them where they start with `hold_gains` (100 / 2), and so does the
  training. The head joints are not in the MuJoCo model.
- **A gait clock.** A quadruped finds a trot without help. A biped trained only for velocity
  tends to shuffle, hop or drag a foot first, and can stay there. The policy gets
  `gait_phase` (the same term `PolicyController` computes, from the time since the mode
  started), and `feet_phase` rewards following a reference foot height: each foot lifts
  7 cm in its part of the 0.8 s cycle (left at phase 0, right at 0.5, 55 % on the ground). With
  a zero command the reference is both feet down, so the robot stands still.
- **Soft ankles.** The ankle gains are low (kp 40) as on Unitree's own humanoid policies: the
  policy balances with the ankles instead of a stiff PD doing it. With zero actions the R1 falls
  backwards in about 1 s (it does not with kp 200): balance is learned.
- **Feet.** `gaitos_mujoco/params/r1_mujoco.yaml` gives the feet as bodies
  (`left_ankle_roll_link`). The training takes every collision geom of those bodies (a box and
  four spheres per foot; MJX collides both with the floor) and nothing else: the knees, hands or
  body touching the ground are only seen in sim2sim.
- **Speed.** The R1 has twice the degrees of freedom and more foot contacts. MJX steps 81k
  R1 per second against 199k Go2 (measured with 4096 robots); with PPO on top the training runs
  at 10k steps/s, against 17k for the Go2. 4096 environments still fit in 8 GB (6 GB used).

## 1. Before starting

As for the Go2 ([sections 1 and 2](go2_rl.md#1-before-starting)): the workspace built and
sourced, the training venv made once with `scripts/setup_env.sh`, and the tests:

```bash
cd ~/ws/legged_ws && source install/setup.bash
cd src/gaitos/gaitos_rl
PY=~/ws/legged_ws/.venvs/gaitos_rl/bin/python
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $PY -m pytest tests      # 22 passed (tests/test_r1.py: the R1)
```

## 2. The spec

[`specs/r1_flat.yaml`](../../gaitos_rl/specs/r1_flat.yaml):

```yaml
robot: r1                         # r1.yaml + r1_mujoco.yaml (feet as bodies, hold_gains)
policy:                           # = the PolicyController parameters, exported as they are
  rate: 50.0
  joints: [left_hip_pitch_joint, ..., right_ankle_roll_joint]     # the 12 leg joints
  default_pose: stand             # SRDF: hips −0.3, knees 0.6, ankles −0.3; arms slightly open
  action_scale: [0.5]
  max_command: [0.8, 0.3, 0.8]
  phase_period: 0.8
  observation:
    terms: [base_ang_vel, projected_gravity, velocity_command, joint_pos, joint_vel, last_action,
      gait_phase]
  gains:                          # the legs of the policy and the joints it holds
    legs: {kp: 100.0, kd: 2.0}
    left_knee_joint: {kp: 150.0, kd: 4.0}
    left_ankle_pitch_joint: {kp: 40.0, kd: 2.0}
    ...
    waist: {kp: 300.0, kd: 5.0}
    arms: {kp: 100.0, kd: 2.0}
env:
  init_height: 0.73               # the pelvis is at 0.72 m standing in `stand`
  min_base_height: 0.45
  max_tilt: 0.8
  min_feet_distance: 0.11         # 0.14 in `stand`
  gait: {offsets: [0.0, 0.5], duty: 0.55, swing_height: 0.07}
  randomization:                  # as the Go2 (friction, mass, PD gains, pushes), and:
    kd_scale: [0.8, 1.5]          # wide: see "A policy that wobbled in Gazebo"
    armature: [0.0, 0.02]         # motor models of the leg joints: the MJCF and the Gazebo URDF
    joint_damping: [0.001, 0.05]  # differ, see "Pick the checkpoint with sim2sim"
    joint_friction: [0.05, 0.2]
    action_delay: [0.0, 0.012]    # [s] latency of each new target
rewards:
  tracking_sigma: 0.1             # narrower than the Go2 (0.25): see "a first run" below
  tracking_lin_vel: 2.0
  tracking_ang_vel: 1.5
  action_rate: -0.1               # 10 times the Go2: smooth actions
  joint_acc: -2.5e-7
  feet_phase: 1.0
  feet_slip: -0.25
  feet_distance: -10.0
  alive: 0.25
  pose: -0.5
  pose_weights: [0.01, 1.0, 1.0, 0.01, 0.5, 1.0, ...]   # hip pitch and knee free, the rest near stand
  ...
ppo: {num_timesteps: 200000000, num_envs: 4096, ...}
```

The reward terms are explained in the [gaitos_rl README](../../gaitos_rl/README.md#reward-terms).

**A first run that stepped in place.** The first R1 training used the Go2 tracking width
(`tracking_sigma` 0.25), tracking weights 1.5 / 0.75 and `alive` 0.5. After 30M steps it no
longer fell (episodes of 900 steps) and lifted its feet in rhythm, but it did not go anywhere:
with the R1 commands (|vx| ≤ 0.8, |vy| ≤ 0.3) a robot standing still already earns ≈0.60 of the
linear tracking reward, and that is what it earned (0.65 at 20M, 0.60 at 30M). sim2sim of the
20M checkpoint showed the same: no fall, ~0 m/s for every command. The fix was a narrower
tracking (0.1: standing still now earns ≈0.39), higher tracking weights and less `alive`. The
check is cheap: compare the per-step tracking reward of `progress.csv` (the column divided by
`episode_length` and by the weight) with what standing still would earn for the command
ranges.

## 3. Train (5 h 40 min on an RTX 4070)

A short run first (~15 min, 4 of them compiling) to check the GPU and the memory:

```bash
$PY -m gaitos_rl.train specs/r1_flat.yaml --out runs/r1_smoke --timesteps 5000000 --evals 3
```

The episode length grows from 44 (the robot falls at once) to ~100. Then the full training:

```bash
$PY -m gaitos_rl.train specs/r1_flat.yaml --out runs/r1_flat
```

The run of this tutorial (200M steps, 4096 environments, 10k steps/s):

| Steps | Reward | Episode (of 1000) | Linear tracking per step | Angular tracking per step |
|---:|---:|---:|---:|---:|
| 0 | −0.9 | 42 | 0.17 | 0.10 |
| 10M | 1.0 | 119 | 0.33 | 0.16 |
| 20M | 6.3 | 249 | 0.45 | 0.23 |
| 50M | 13.4 | 716 | 0.27 | 0.24 |
| 101M | 20.5 | 757 | 0.39 | 0.31 |
| 152M | 29.1 | 796 | 0.55 | 0.37 |
| 203M | 32.2 | 797 | 0.60 | 0.39 |

The tracking columns are the per-step value of the reward (1 is perfect tracking; standing still
earns ≈0.39 and ≈0.33). They are measured with every randomization on (pushes, friction, mass, PD
gains, motor models, latency), so they are lower than what the robot does in a plain simulation:
compare with sim2sim, not with the Go2 table. The smoothness penalties make the reward lower and
slower to rise than without them (the run without `joint_acc` and with `action_rate` −0.01 reached
35 at 203M), and around 50–100M the policy stepped in place: let it run to the end.

## 4. Export

```bash
$PY -m gaitos_rl.export runs/r1_flat
ONNX = JAX (max diff 5.4e-06); 47 observations -> 12 actions
  .../runs/r1_flat/export/policy.onnx
  .../runs/r1_flat/export/r1_policy.yaml
```

`r1_policy.yaml` holds the controller `policy` (the `policy` section of the spec) and the mode
`locomotion_rl`, allowed from `stand_up`, `balance_stand`, `locomotion` and `locomotion_lipm`;
`balance_stand` is allowed from `locomotion_rl`. To export a checkpoint instead of the last
policy: `$PY -m gaitos_rl.export runs/r1_flat --checkpoint runs/r1_flat/checkpoints/<step>.pkl --out <folder>`.

## 5. Check it in gaitos (sim2sim)

```bash
python3 -m gaitos_rl.sim2sim runs/r1_flat/export/r1_policy.yaml               # MuJoCo
python3 -m gaitos_rl.sim2sim runs/r1_flat/export/r1_policy.yaml --sim gazebo  # Gazebo, headless
```

The robot comes from the file name. For the R1 the default commands stay within its training
ranges, and the run fails if the pelvis drops below 0.45 m, tilts over 0.8 rad or the node
leaves `locomotion_rl`. The policy of this tutorial:

| Command vx vy wz | MuJoCo: measured | error | Gazebo: measured | error |
|---|---|---:|---|---:|
| 0.3, 0, 0 | 0.20, 0.05, 0.00 | 0.11 | 0.23, 0.02, −0.01 | 0.08 |
| 0.6, 0, 0 | 0.49, −0.05, −0.06 | 0.13 | 0.48, −0.06, 0.02 | 0.14 |
| 0, 0.2, 0 | 0.01, 0.01, −0.06 | 0.20 | 0.02, 0.03, −0.09 | 0.19 |
| 0, 0, 0.6 | 0.02, −0.03, 0.48 | 0.13 | 0.04, −0.09, 0.67 | 0.12 |
| −0.3, 0, 0 | −0.01, 0.01, 0.01 | 0.29 | −0.01, 0.02, −0.05 | 0.30 |
| 0.4, 0, 0.4 | 0.37, 0.02, 0.30 | 0.10 | 0.39, 0.02, 0.31 | 0.09 |
| 0, 0, 0 | −0.00, 0.00, −0.02 | 0.02 | −0.02, −0.01, 0.01 | 0.02 |
| | pelvis ≥ 0.687 m, tilt ≤ 0.32 rad | **0.14** | pelvis ≥ 0.684 m, tilt ≤ 0.34 rad | **0.13** |

- **Both simulators give the same**: forward walking, turning in place (both ways: −0.58 for
  −0.6 in Gazebo) and turning while walking; it stops and stands still with a zero command.
- **Not learned**: walking sideways and backwards (it steps in place). The run with a smaller
  `action_rate` and no `joint_acc` did both in MuJoCo (0.13 m/s sideways, −0.14 m/s back).

**A policy that wobbled in Gazebo.** The run before this spec (`action_rate` −0.01 only,
`kd_scale` 0.9–1.1, no latency) had an error of 0.14 in MuJoCo but 0.55 in Gazebo: from 0.4 m/s
it drifted sideways (0.86 m/s for 0.6 forward) and turned right, and it hardly turned in place.
The feet, the plugin and the physics engine were not the cause (the same with heel spheres and a
toe box, and with the bullet-featherstone engine). Recording the joints in both simulators
showed it: that policy chattered at ~10 Hz, harmless in MuJoCo, but in Gazebo the chatter became
a ~6 Hz wobble 2–3 times larger (body roll rate 1.2 rad/s against 0.4) that twisted the feet. A
small joint test without the policy showed why: in Gazebo the body rocks more on the feet (+20 %
roll, +60 % pitch) and the joints lag ~20 ms more at 3 Hz. Doubling the leg `kd` at run time
removed the drift but halved the speed. The fix was the training: a 10 times stronger
`action_rate`, `joint_acc`, a wide `kd_scale` and `action_delay`.

**Pick the checkpoint with sim2sim.** The training keeps a checkpoint every 10M steps
(`runs/r1_flat/checkpoints`); `export --out` exports one to its own folder. The two runs of the
R1 gave:

| Run | MuJoCo | Gazebo |
|---|---|---|
| without motor-model randomization, torque limits of the MJCF | passed from 81M to 152M (best 122M, error 0.08); fell at 162M, 182M, 193M, 203M | fell (122M) |
| URDF torque limits, motor models randomized (`runs/r1_flat_v3`) | passed every checkpoint from 61M to 203M (best 193M and 203M, error 0.14) | passed 13 of 15 (fell at 122M, 132M); best 203M (error 0.55, drift) |
| this spec (+ smooth actions, latency, wide `kd_scale`) | 152M to 203M passed (0.14–0.35) | 152M 0.18; 172M and 193M ran away backwards (1.1, 1.3); 182M fell; **203M 0.13** (0.14 repeated, 0.09 with other commands) |

Two changes made the difference in Gazebo. **The limits of gaitos**: gaitos clamps the torque
to the `effort` of the URDF (60 N·m at the hips and knees of the R1, where the MJCF allows 88 and
139) and the joint targets to the URDF limits; the training now does the same. **The motor
models**: the MJCF joints have armature 0.01, damping 0.001 and friction 0.1, the Gazebo URDF no
armature and damping 0.01; `env.randomization` draws `armature`, `joint_damping` and
`joint_friction` of the leg joints for each robot. The last checkpoint is not always the best:
in the first run the late ones fell in gaitos MuJoCo while the training curves kept rising, and
in this one only the last passed in Gazebo. Check every candidate in both simulators.

## 6. Run it

The policy of this tutorial comes with gaitos: `gaitos_policy/models/r1_flat.onnx`, loaded by
the R1 configuration (`gaitos_description/robots/r1_description/config/r1.yaml`, controller
`policy` and mode `locomotion_rl`). Every R1 launch has the mode:

```bash
ros2 launch gaitos_mujoco sim.launch.py robot:=r1            # or gaitos_gazebo
```

To run a policy of your own, pass its export: its `policy` and `locomotion_rl` replace the
default ones. The files are merged key by key, so a key that a hand-written file leaves out
keeps the value of `r1.yaml` (for example the `observation.scales` 0.25 and 0.05): write every
value (`[1.0]` for no scaling), as the exports of `gaitos_rl` do. A policy trained elsewhere
(Isaac Lab, MuJoCo Playground): see [Your policy](../../gaitos_policy/README.md#your-policy).

```bash
ros2 launch gaitos_mujoco sim.launch.py robot:=r1 \
  params:=$PWD/runs/r1_flat/export/r1_policy.yaml
```

To make a new export the default, copy its `policy.onnx` over `gaitos_policy/models/r1_flat.onnx`
and its `policy` section into `r1.yaml` (the observation, gains and pose must match the spec
it was trained with).

```bash
# the R1 starts standing in stand_up: go to locomotion_rl directly
ros2 service call /r1/mode/locomotion_rl std_srvs/srv/Trigger
ros2 topic pub -r 10 /r1/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.4}}"
# Ctrl-C: no cmd_vel for 0.5 s is a zero command, the robot stops and stands on both feet
ros2 service call /r1/mode/balance_stand std_srvs/srv/Trigger    # back to the classic controllers
```

- **Two ways to walk.** `locomotion_lipm` (ZMP / LIPM preview control, up to 0.15 m/s) and
  `locomotion_rl` (the policy, trained up to 0.8 m/s) can be switched while walking; each switch
  blends the joint targets over 0.5 s. From `balance_stand` a `cmd_vel` starts
  `locomotion_lipm` (`on_twist`); call `locomotion_rl` first to walk with the policy.
- **Limits**: commands are clamped to `max_command` (0.8, 0.3, 0.8).
- **The arms do not swing**: the policy only moves the legs.
- **With the Dex3-1 hands** (`model:=dex3`): another model (1.4 kg more at the wrists, another
  `stand`). This policy was trained without them; a spec for it is a copy of `r1_flat.yaml`
  with the dex3 files (not done yet).

## 7. On the real R1

The parameter file goes on top of the real robot parameters ([R1 real](r1_real.md)). It has
only been tried in simulation. A humanoid falls harder than a quadruped: on top of the
[Go2 checklist](go2_rl.md#9-on-the-real-go2) (safety page, Gazebo first, `dry_run`, remote in
hand), use a gantry or a harness for the first runs, and keep the PD gains of the training.

## 8. Your own training

| To | Change in the spec |
|---|---|
| walk faster | `env.command` and `policy.max_command`, more `num_timesteps` |
| longer or higher steps | `phase_period`, `env.gait.swing_height` |
| a different gait timing | `env.gait.duty` (time on the ground), `offsets` |
| feet less crossed / wider | `env.min_feet_distance`, `rewards.feet_distance` |
| more robust | `env.randomization` (pushes, friction, mass, PD gains, motor models), `env.noise` |
| arms in the policy | add the arm joints to `policy.joints` (their `pose_weights`) |

## 9. Problems

As for the Go2 ([problems](go2_rl.md#11-problems)), and:

| Symptom | Cause |
|---|---|
| the episode length does not grow past ~100 after 20M steps | the robot does not learn to stand: check `init_height` (the feet must touch the floor), the ankle gains and `alive` |
| it stands but does not step | `feet_phase` too weak against `pose` / `stand_still`, or `gait_phase` missing from the observation |
| it walks with one foot dragging or hopping | without the gait clock; with it, more `feet_phase` |
| falls in sim2sim, fine in training | the knees, hands or body touch the ground in the full model (training has only the feet), or the arms swing on the soft hold gains; try earlier checkpoints |
| fine in MuJoCo, falls in Gazebo | the motor models differ (armature, damping): `armature`, `joint_damping`, `joint_friction` in `env.randomization` |
| fine in MuJoCo, drifts or turns by itself in Gazebo | the policy chatters (look at the joints at 5–10 Hz): stronger `action_rate`, `joint_acc`, a wide `kd_scale`, `action_delay` |
| steps in place after the smoothness penalties | `joint_acc` / `action_rate` outweigh the tracking: compare their columns in `progress.csv`, lower them or train longer |

## 10. Remake the clips

From `src/gaitos`:

```bash
docs/tools/record_mujoco.sh r1 docs/media/r1_mujoco_rl.gif 1.5 19.5 "--distance 2.3 --azimuth 135 --elevation -12" \
  --at 2.5 "mode locomotion_rl" --at 3 "vel 0.6 0 0" --at 7 "vel 0 0 0.6" \
  --at 10 "vel 0.4 0 0.4" --at 13 "vel 0 0 -0.6" --at 16 "vel 0.3 0 0" --at 18.5 "stop"
GIF_OPTS="--skip 14" CAM="0.6 -3.5 1.0 0 0.1 1.5708" docs/tools/record_gazebo.sh r1 empty_fine docs/media/r1_gazebo_rl.gif \
  wait:20 mode:locomotion_rl wait:1 vel:0.3,0,0 wait:5 vel:0,0,0.6 wait:4 vel:0.3,0,0.4 wait:4 stop wait:3
```

The R1 starts in `stand_up` and standing: the clips go to `locomotion_rl` directly (asking for
`stand_up` again is accepted and changes nothing).
