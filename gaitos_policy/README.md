# gaitos_policy

[← Controllers](../docs/controllers.md#learned-policies-gaitos_policy)

A locomotion policy trained with reinforcement learning, run as a gaitos controller
(`gaitos_policy/PolicyController`). The gaitos node does not train it: train it with
[`gaitos_rl`](../gaitos_rl/README.md) (MuJoCo MJX + Brax PPO, writes the ONNX model and this
parameter file) or in another simulator made for that (Isaac Lab, legged_gym, MuJoCo
Playground), export the actor to ONNX and run it here, the same file in MuJoCo, Gazebo and on
the robot through the gaitos backends, with the modes, limits and fall detection of gaitos around it.

```bash
ros2 launch gaitos_mujoco sim.launch.py robot:=go2 \
  params:=$(ros2 pkg prefix gaitos_policy)/share/gaitos_policy/params/go2_policy.yaml
ros2 service call /go2/mode/stand_up std_srvs/srv/Trigger
ros2 service call /go2/mode/locomotion_rl std_srvs/srv/Trigger
ros2 topic pub -r 10 /go2/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.5}}"
ros2 service call /go2/mode/balance_stand std_srvs/srv/Trigger
```

The Go2 has a trained policy by default: [`models/go2_flat.onnx`](models/go2_flat.onnx), trained
with `gaitos_rl` ([tutorial](../docs/tutorials/go2_rl.md)) and loaded by the Go2 configuration
(`gaitos_description/robots/go2_description/config/go2.yaml`). Every Go2 launch has
`locomotion_rl`: it walks forward, sideways and backwards and turns, and has only been tried in
MuJoCo and Gazebo.

[`params/go2_policy.yaml`](params/go2_policy.yaml) is a template for an Isaac Lab policy on the
Go2, in place of that one. Its model is a placeholder (`models/go2_zero.onnx`, always zero
actions): the Go2 only holds the default pose with the bare PD, and sags under its weight (a
trained policy compensates that with its actions).

The R1 has a trained policy by default: [`models/r1_flat.onnx`](models/r1_flat.onnx), trained
with `gaitos_rl` ([tutorial](../docs/tutorials/r1_rl.md)) and loaded by the R1 configuration
(`gaitos_description/robots/r1_description/config/r1.yaml`). Every R1 launch has
`locomotion_rl`: it walks forward and turns, not sideways or backwards, and has only been
tried in MuJoCo and Gazebo.

A whole-body R1 policy (legs, waist and arms, Dex3-1 hands) comes too, not loaded by default:
[`models/r1_fullbody.onnx`](models/r1_fullbody.onnx) with
[`params/r1_fullbody_policy.yaml`](params/r1_fullbody_policy.yaml), which replaces the leg
policy (`model:=dex3 params:=$(ros2 pkg prefix gaitos_policy)/share/gaitos_policy/params/r1_fullbody_policy.yaml`).
It walks forward and backward and turns in place, the arms swinging against the legs, and keeps
walking while another program moves the arms (the file lets `joint_targets` move them); an arm
held still in front while walking fast can still make it fall in Gazebo. See
[whole body](../docs/tutorials/r1_rl.md#7-whole-body).

## Your policy

1. **Export** the actor to ONNX: one float input `[1, N]` (or `[N]`, or a dynamic batch) and one
   float output `[1, M]`. In Isaac Lab, `play.py` writes `exported/policy.onnx`; with rsl_rl,
   `torch.onnx.export` of the actor. Recurrent policies (hidden state as extra inputs) are not
   supported yet.
2. **Copy** `go2_policy.yaml` to your package, set `model` (`package://<pkg>/<file>.onnx` or a
   path) and check each value against the training environment. A mismatch does not fail
   loudly: the policy just walks badly or falls.
3. **Launch** with your file after the robot ones: `params:=<your>_policy.yaml` in
   `gaitos_mujoco`, `gaitos_gazebo` or `gaitos_unitree`. It adds `controllers.policy` and
   `modes.locomotion_rl`, or replaces them on a robot that already has a policy (the Go2, the
   R1).

**Overriding a robot's default policy (Go2, R1).** Parameter files are merged key by key: a key
that your file leaves out keeps the value of `go2.yaml` or `r1.yaml`. Write every value your
policy depends on, also the ones that are the default for you: `observation.scales` of each term
(`[1.0]` for no scaling; both scale `base_ang_vel` by 0.25 and `joint_vel` by 0.05), `gains` of
every joint that `r1.yaml` sets by name (knees and ankles), `default_pose` or `default_positions`,
`clip_actions`, `clip_observations` and `max_command`. The exports of `gaitos_rl` write all of
them.

| Parameter | Must match in the training environment |
|---|---|
| `rate` | 1 / (sim dt × decimation); Isaac Lab Go2: 0.005 × 4 → 50 Hz |
| `joints` | the joint order of the policy (Isaac Lab: by type, FL FR RL RR; the robot file is in SDK order, FR FL RR RL) |
| `default_positions` | the default joint positions (`init_state.joint_pos`) |
| `action_scale`, `clip_actions` | the action term (`JointPositionAction` scale 0.25) |
| `observation.terms` | the observation terms, in order; their sizes must add up to the model input (checked at start) |
| `observation.scales` | the observation scales (Isaac Lab: none; legged_gym: lin 2, ang 0.25, dof_vel 0.05, commands 2/2/0.25) |
| `gains` | the actuator stiffness and damping (Isaac Lab Go2: 25 / 0.5) |
| `max_command` | the command ranges it was trained on |

The input and output sizes are checked when gaitos starts: a model that does not match the
configured terms and joints is refused, with both sizes in the message.

## What it does each cycle

At `rate` (the first one when the mode starts): observation from the robot state and the mode
reference → policy → `action = clip(output)`, `q_target = default + action_scale · action`
(within the joint limits). Between inferences it holds that target, as the training
environment does over its decimation steps. The command is `q_target` with the `gains`, blended
from the measured pose over `blend_time` when it starts. The observation terms:

| Term | Size | From |
|---|---|---|
| `base_lin_vel` | 3 | gaitos estimator, body frame (zero while it is not valid) |
| `base_ang_vel` | 3 | IMU gyro, body frame |
| `projected_gravity` | 3 | IMU orientation: (0, 0, −1) in the body frame |
| `velocity_command` | 3 | vx, vy, wz of the mode (`cmd_vel`, `goal_pose`), within `max_command` |
| `joint_pos` | n | joint positions minus `default_positions` |
| `joint_vel` | n | joint velocities |
| `last_action` | n | previous action, clipped |
| `gait_phase` | 2 | sin, cos of 2π t / `phase_period` since the mode started |
| `external_joints` | joints | 0..1 per joint: how much an external target (`joint_targets`) or joint command (e.g. `arm_sdk`) drives it instead of the policy (`RobotState::external_weight`, from the previous cycle) |

`base_lin_vel` comes from the gaitos estimator, not from the simulator: policies trained with
the exact velocity often need it noisy in training, or left out, to work on the robot.

## Not covered yet

Height scans (rough-terrain policies), observation history, recurrent policies, other
inputs (contacts, foot positions). Each one is a new term in `PolicyController`
(`build_observation`) or a second model input.

## ONNX Runtime

Found with `-DONNXRUNTIME_ROOT=<folder>` or installed with its headers; otherwise the
official 1.23.2 release for x86_64 Linux is downloaded (SHA256 pinned, MIT license, installed as
`share/gaitos_policy/ONNXRUNTIME_LICENSE`) and its library is installed next to the plugin. On
other machines (Jetson, ARM) give `ONNXRUNTIME_ROOT`. Inference is single threaded and its
tensors are allocated once; ONNX Runtime may still allocate inside `Run()`, which matters only
on a real-time thread.

## Tests

`colcon test --packages-select gaitos_policy`: the C++ inference against onnxruntime in Python
(`test/models/go2_mlp.onnx`), the observation layout and joint order, the decimation (5
inferences in 0.1 s at 50 Hz), clipping and scaling of the actions, a model of the wrong size
refused, and the Go2 in MuJoCo in `locomotion_rl` with the zero policy. The test models come
from `scripts/make_test_policies.py` (numpy, onnx).
