# gaitos_rl

[← Controllers](../docs/controllers.md#learned-policies-gaitos_policy) · Step by step:
[Go2 with a learned policy](../docs/tutorials/go2_rl.md) ·
[R1 with a learned policy](../docs/tutorials/r1_rl.md)

Trains locomotion policies with reinforcement learning (MuJoCo MJX + Brax PPO, thousands of
parallel environments on one GPU) and exports them for
[`gaitos_policy/PolicyController`](../gaitos_policy/README.md). It is not a ROS package (it has
a `COLCON_IGNORE`): it runs in its own Python venv, because JAX needs Python ≤ 3.12 and the
ROS rolling Python is 3.14. It reads the robot from the installed gaitos files, so source the
workspace first.

```
specs/go2_flat.yaml ──train──▶ runs/go2_flat/params.pkl ──export──▶ export/policy.onnx
specs/r1_flat.yaml                                                  export/<robot>_policy.yaml
                                                         ──sim2sim──▶ gaitos + MuJoCo / Gazebo, measured
```

| Spec | Robot | Policy | Training (RTX 4070) |
|---|---|---|---|
| [`go2_flat.yaml`](specs/go2_flat.yaml) | Go2, quadruped | 12 joints, 45 observations, MLP 4×128 | 100M steps, 1 h 41 min |
| [`r1_flat.yaml`](specs/r1_flat.yaml) | R1, humanoid | the 12 leg joints (waist and arms held), 47 observations with a gait clock, MLP 512-256-128 | 200M steps, 5 h 40 min |
| [`r1_fullbody.yaml`](specs/r1_fullbody.yaml) | R1 with Dex3-1 hands (`model: dex3`) | 24 joints: legs, waist and arms (head held), 107 observations with a gait clock and the joints driven from outside; a walking reference for hips, knees and shoulders, gait symmetry, energy; hand masses randomized | 300M steps, ~7.7 h |
| [`r1_fullbody_turn.yaml`](specs/r1_fullbody_turn.yaml) | the same (`extends: r1_fullbody.yaml`) | continues a walking policy (`--restore`) with more turn-in-place commands and turn tracking (the phase 2 runs start from its checkpoint at 91M) | 100M steps, 2 h 45 min |
| [`r1_fullbody_arms.yaml`](specs/r1_fullbody_arms.yaml) | the same, second phase | the arms driven from outside now and then (`env.external_joints`), continuing the whole-body policy (`--restore`) | 150M steps, 4 h 6 min |
| [`r1_fullbody_arms_hold.yaml`](specs/r1_fullbody_arms_hold.yaml) | the same, phase 2b | external arms longer and held still (2–15 s, targets 0.5–8 s, 50 %), continuing phase 2 (phase 2c starts from its checkpoint at 28M) | 75M steps, 2 h 10 min |
| [`r1_fullbody_arms_mix.yaml`](specs/r1_fullbody_arms_mix.yaml) | the same, phase 2c | as 2b with external arms 35 % of the time, so it keeps the commands with the arms free: the whole-body policy of `gaitos_policy` is its final checkpoint (76M) | 75M steps, 2 h 8 min |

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

The same for the R1 with `specs/r1_flat.yaml`, `runs/r1_flat` and `r1_policy.yaml`.

- **train** writes `spec.yaml` (the spec used), `ppo.yaml`, `progress.csv` (reward and each
  reward term per evaluation), `checkpoints/<step>.pkl` and `params.pkl`.
- **export** (`--checkpoint` for an intermediate one, `--out` for another folder) builds the ONNX graph from the weights (observation normalization learned in
  training → policy MLP → `tanh` of the action mean, the deterministic action), checks it
  against the JAX policy (it refuses to write anything if they differ by more than 1e-4) and
  writes the gaitos parameter file: the `policy` controller with the `policy` section of the
  spec copied as is, and the `locomotion_rl` mode.
- **sim2sim** launches `gaitos_mujoco` (or `gaitos_gazebo` headless, `--sim gazebo`) with that
  file (the robot is taken from the `<robot>_policy.yaml` name, or `--robot`) and runs stand_up →
  `locomotion_rl` → a list of commands (`--commands "vx,vy,wz;..."`, `--hold` seconds each; the
  default list and the fall height, `--min-height`, depend on the robot). It prints the
  measured body velocity (simulator ground truth) against each command, and fails if the base
  drops, tilts or the node leaves the mode. This is the real gaitos stack: the C++ observation,
  the PD of the backend and the full MuJoCo model with every contact.

**Pick the checkpoint with sim2sim, not the last one.** The reward of the training keeps
growing after the policy stops getting better in gaitos: late checkpoints can be tuned to the
training model so finely that small differences make them fall. A first R1 run passed
sim2sim in MuJoCo at every checkpoint from 81M to 152M steps and failed at most after 160M; the
run with motor models randomized passed every checkpoint in MuJoCo and 13 of 15 in Gazebo;
with `r1_flat.yaml` (smooth actions, latency) only the last checkpoint followed the commands in
Gazebo.
Export several (`--checkpoint ... --out ...`) and keep one that passes in MuJoCo and Gazebo.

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
| `extends` | optional: another spec this one starts from, merged key by key (lists replaced) |
| `robot` | gaitos robot: `gaitos_description/robots/<robot>_description/config/<robot>.yaml` (joints, SRDF poses and groups) and `gaitos_mujoco/params/<robot>_mujoco.yaml` (MJCF, base body, feet) |
| `model` | optional model variant of `gaitos_mujoco` (`model:=<model>`), e.g. `dex3`: `params/<robot>_<model>_mujoco.yaml` on top, as the launch does (another MJCF, URDF and SRDF). Joints of the MJCF without an actuator (the Dex3-1 fingers) are welded in training. The export notes the model and `sim2sim` launches it |
| `policy` | **the PolicyController parameters**, same names and meaning (`rate`, `joints`, `default_pose`/`default_positions`, `action_scale`, `clip_actions`, `observation.terms`/`scales`, `max_command`, `gains`). The environment is built from them and export copies them unchanged, so training and gaitos cannot disagree |
| `network` | hidden layers of the policy and value MLPs, activation (`swish`, `elu`, `relu`, `tanh`) |
| `env` | physics step, episode length, termination (base height, tilt), command ranges (and how often a command is zero, a pure turn or a pure side step: `zero_probability`, `turn_probability`/`min_turn`, `lateral_probability`/`min_lateral`; drawn independently, pure ones are rare), observation noise, domain randomization (friction, base mass, the mass of named bodies (`body_mass`, e.g. the hands), PD gains, pushes, the armature, damping and friction of the policy joints, and action latency); `external_joints`: groups of policy joints (an arm) driven from outside at random (on with `probability` every `interval`, random targets within the limits at a random `speed`, handed back over `release_time`), as gaitos `joint_targets` / `arm_sdk` do over the controller; the observation term `external_joints` shows it (0..1 per joint) |
| `rewards` | weights of the reward terms (below) |
| `ppo` | Brax PPO arguments |

The environment applies the action as gaitos does: `q_target = default + action_scale ·
clip(a)`, clamped to the URDF position limits minus the `position_margin` of the actuators
(`PolicyController` and `PdPassthrough`), held for one policy period, and a PD with the policy
`gains` evaluated every physics step with the torque clamped to the actuator range and to the
URDF effort, as `gaitos_mujoco` does. The two can differ: the R1 MJCF allows 88 Nm at the hips
and 139 Nm at the knees, its URDF (what gaitos enforces, also on the robot) 60 Nm. The observation is
computed with the definitions of `PolicyController` (the tests check them).

**Joints the policy does not move** are held as gaitos holds them while the policy runs: the
other robot joints in `default_pose` with the `gains` of the policy section (`PolicyController`;
joints no entry names get kp 20, kd 0.5, as gaitos), and the actuated joints of the MJCF that are
not robot joints (R1: waist pitch, wrist pitch and yaw) where they start, with the `hold_gains`
of the MuJoCo backend file (`MujocoHardware`). On the R1 the policy moves the legs and the
waist and arms stay in `stand`.

**Motor models.** Armature, damping and friction loss of the joints differ between
simulators (the R1 MJCF has armature 0.01 and damping 0.001, its Gazebo URDF no armature and
damping 0.01) and from the robot. `env.randomization.armature`, `joint_damping` and
`joint_friction` (absolute ranges) draw them per environment and joint for the joints of the
policy.

**Latency.** `env.randomization.action_delay: [min, max]` [s] (per episode, rounded to physics
steps, at most one control step): the previous target is kept that long into each control step.
With `kd_scale` (a factor of the `kd` of the spec, per episode) it makes the policy robust to a
physics where the joints respond later or the body rocks more (Gazebo against MuJoCo).

**Feet** come from the MuJoCo backend file: geoms (Go2: the four foot spheres) or bodies (R1:
every collision geom of the ankle link, a box and four spheres). A foot is in contact when the
centre of one of its geoms is below `env.contact_height`.

### Reward terms

Each is weighted by `rewards.<name>` (0 or missing: off); the weighted sum times the control
period is clipped at 0, then `termination` is added on a fall.

| Term | | Go2 | R1 |
|---|---|:---:|:---:|
| `tracking_lin_vel`, `tracking_ang_vel` | exp(−error² / `tracking_sigma`) of body vx, vy and of wz against the command | ✓ | ✓ |
| `lin_vel_z`, `ang_vel_xy` | vertical velocity, roll and pitch rates (squared) | ✓ | ✓ |
| `orientation` | gravity in the body xy (tilt) | ✓ | ✓ |
| `torques`, `action_rate` | Σ τ², Σ (aₜ − aₜ₋₁)² | ✓ | ✓ |
| `joint_acc` | Σ ((q̇ₜ − q̇ₜ₋₁) / control period)² of the policy joints | | ✓ |
| `feet_air_time` | at each touchdown, air time − 0.1 s (only with a command) | ✓ | |
| `stand_still`, `pose` | distance to the default pose, weighted per joint by `pose_weights` (without a command / always) | ✓ | ✓ |
| `alive` | 1 each step | | ✓ |
| `feet_phase` | exp(−Σ (foot height − reference)² / 0.01): the reference lifts each foot to `env.gait.swing_height` in its part of the `gait_phase` cycle (`offsets`, `duty`); without a command both feet down | | ✓ |
| `feet_slip` | horizontal speed² of the feet in contact | | ✓ |
| `feet_distance` | how much closer than `env.min_feet_distance` the feet are, sideways (two feet) | | ✓ |
| `arm_swing` | mean of exp(−(q̇arm + `gain`·q̇leg)² / `sigma`) over `env.arm_swing.pairs` (joint velocities): each shoulder pitch swings against the hip pitch of its side. Off in `r1_fullbody.yaml`: still arms and legs satisfy it too; on positions the first run met it with the hips bent and the arms held back | | (full body) |
| `gait_reference` | exp(−mean squared error / `sigma`) of hip, knee and shoulder pitch to a walking reference about the default pose, on the gait phase of each foot (`env.gait_reference`): the hip swings ±`hip_gain`·vx (at most `hip_max`), the knee bends `knee_swing` in swing, each shoulder swings against its hip (at least `shoulder_min`). Joints driven from outside left out; with `walking_only`, 0 while turning in place or stepping sideways (it would pin the hips) | | full body |
| `gait_symmetry` | Σ (q − mirror of q half a `phase_period` ago)² while walking straight (left ↔ right, roll and yaw flipped) | | full body |
| `energy` | Σ \|τ q̇\| of the policy joints | | full body |
| `base_height` | how much lower than `env.base_height_target` the base is, squared | | full body |
| `termination` | the base below `min_base_height` or tilted over `max_tilt` | ✓ | ✓ |

A biped needs the gait clock: with `gait_phase` in the observation and `feet_phase` in the
rewards it learns to alternate the feet from the start; without them PPO tends to find
shuffling or hopping first.

**Two phases (`--restore`).** `python -m gaitos_rl.train <spec> --out <run> --restore
<run of the first phase>/params.pkl` continues a run with another spec of the same observation
and action sizes (e.g. `r1_fullbody_arms.yaml` after `r1_fullbody.yaml`). Inputs that never
changed in the first phase (external_joints, always 0) get mean 0 and std 1 in the observation
normalizer when continuing and when exporting, instead of a division by ~0.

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
order), that the exported ONNX equals the Brax policy, and for the R1 the feet given as
bodies, the joints held outside the policy, the training model with only foot contacts and
the action latency, and for the whole-body R1 the dex3 model with welded fingers, the mirror
map, the hand masses, the arm swing, the walking reference (and `walking_only`), the pure
turn and side-step commands, the external arms of the second phase and the normalizer
of inputs that never changed (33 tests, ~3 min).

## Limits

- Flat ground, joystick velocity commands, MLP policies; no recurrent policies, no terrain,
  no height scan (gaitos has no such observation term).
- Go2 and R1 have specs; NAO needs its own (and the MJX contact limits apply to its feet
  geometry).
- R1, legs only (`r1_flat`, the default policy): the Dex3-1 model (`model:=dex3`) has other
  masses and a different `stand`: it keeps walking with it but turns and steps sideways worse.
  It walks forward and turns (MuJoCo and Gazebo alike) but does not walk sideways or backwards.
- R1, whole body (`r1_fullbody`, Dex3-1 hands): walks forward and backward and turns in place
  and while walking, the arms swing against the legs, in MuJoCo and Gazebo; no side steps,
  turns less while walking than asked. With an arm moved from outside it
  keeps walking; an arm held still in front makes it turn to that side and speed up (falls in
  Gazebo at 0.6 m/s 3 of 3). Measurements in [r1_rl.md](../docs/tutorials/r1_rl.md#7-whole-body).
- Speed on an RTX 4070 (8 GB): see [status](../docs/status.md).
