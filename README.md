<h1 align="center"><img src="docs/images/gaitos_logo.png" alt="gaitos" width="480"></h1>

<p align="center"><a href="https://github.com/juanscelyg/gaitos/actions/workflows/rolling.yml"><img src="https://github.com/juanscelyg/gaitos/actions/workflows/rolling.yml/badge.svg?branch=rolling" alt="rolling"></a></p>

ROS 2 framework for legged robots. One lifecycle node per robot runs a real-time cycle over
a shared robot state; the hardware, the motors, the sensors, the state estimator, the
controllers and the operation modes are pluginlib plugins selected and configured with ROS 2
parameters.

| | Go2 | R1 | NAO |
|---|:---:|:---:|:---:|
| **MuJoCo** | [![Go2 standing up, trotting and turning in MuJoCo](docs/media/go2_mujoco_walk.gif)](docs/tutorials/go2_mujoco.md) | [![R1 with Dex3-1 hands and its stock colours walking with the ZMP / LIPM controller in MuJoCo](docs/media/r1_mujoco_walk.gif)](docs/tutorials/r1_mujoco.md) | [![NAO standing up, walking and turning in MuJoCo, with its meshes](docs/media/nao_mujoco_walk.gif)](docs/tutorials/nao_mujoco.md) |
| **Gazebo** | [![Go2 standing up and trotting in Gazebo](docs/media/go2_gazebo_walk.gif)](docs/tutorials/go2_gazebo.md) | [![R1 walking in Gazebo](docs/media/r1_gazebo_walk.gif)](docs/tutorials/r1_gazebo.md) | [![NAO walking and turning in Gazebo, with its meshes](docs/media/nao_gazebo_walk.gif)](docs/tutorials/nao_gazebo.md) |

- **Robots**: Unitree **Go2** (quadruped) and **R1** (humanoid; in MuJoCo also with its Dex3-1
  hands and stock colours, `model:=dex3`), plus the **NAO** (V6 motors)
  as a third robot added with its URDF, an SRDF and parameter files; it stands, walks and turns
  in MuJoCo and Gazebo.
- **Simulators**: **MuJoCo** (in the node, lockstep, publishes `/clock`) and **Gazebo**
  (gz-sim: a system plugin hosts the node, `ros_gz_sim` launch), plus the **unitree_sdk2 /
  DDS** path of the real robots.
- **ROS 2 native**: ament packages built with colcon, pluginlib, ROS 2 parameters
  (`robot_description`, `robot_description_semantic`), lifecycle node, topics, services, TF,
  `robot_state_publisher`, RViz, `joy`, `ros_gz_sim` / `ros_gz_bridge`, `osqp_vendor`.
- **Named poses in the SRDF** of each robot (`group_state`): the posture modes (stand up,
  stand down, sit, squat...) move between them.
- **Body relative commands**: `cmd_vel` (body twist) and `goal_pose` (the posture of the body
  while standing, a target to walk to while walking).
- **Kinematic and dynamic controllers**: gait with Raibert placement, ZMP / LIPM preview
  control for bipeds, convex MPC of the ground reaction forces for quadrupeds.
- **Learned policies**: walking policies trained with reinforcement learning in `gaitos_rl`
  (MuJoCo MJX + Brax PPO on one GPU) run as one more gaitos controller (ONNX Runtime), in the
  simulators and on the robot.
- **State estimation** with a Kalman filter of the base and the feet that also fuses
  **external odometries** (`nav_msgs/Odometry` topics, simulator ground truth, Unitree sport
  odometry).
- **Safety for the real robot**: dry run, joint limits, gain ramp, watchdog, remote with
  emergency stop.
- **Vendor interfaces in simulation**: the DDS interface of the Unitree robots and the ROS 2
  interface of naoqi_driver in front of the simulated robot, so programs written for the real
  robots run against MuJoCo and Gazebo unchanged.

## Quick start

```bash
mkdir -p ~/ws/legged_ws/src && cd ~/ws/legged_ws
git clone -b rolling https://github.com/juanscelyg/gaitos.git src/gaitos
source /opt/ros/rolling/setup.bash
sudo apt install libmujoco-dev libegl-dev ros-rolling-rmw-cyclonedds-cpp
rosdep install --from-paths src --ignore-src -y
colcon build --base-paths src --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
ros2 launch gaitos_mujoco sim.launch.py robot:=go2
```

```bash
source ~/ws/legged_ws/install/setup.bash
ros2 service call /go2/mode/stand_up std_srvs/srv/Trigger
ros2 service call /go2/mode/balance_stand std_srvs/srv/Trigger
ros2 topic pub -r 10 /go2/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.4}}"
ros2 service call /go2/mode/stand_down std_srvs/srv/Trigger
```

### More information

[Quick start, in detail](docs/quickstart.md): what each step does, Gazebo, the real Unitree
robots and their DDS simulator, the vendor interfaces in simulation and the display.

## Learned locomotion (reinforcement learning)

| Go2 with a policy trained in `gaitos_rl` (`locomotion_rl`, MuJoCo) |
|:---:|
| [![Go2 walking forward, sideways, turning and backwards with a learned policy](docs/media/go2_mujoco_rl.gif)](docs/tutorials/go2_rl.md) |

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

```
specs/go2_flat.yaml ─train─▶ params.pkl ─export─▶ policy.onnx + go2_policy.yaml ─▶ gaitos (MuJoCo, Gazebo, robot)
                             (MJX, GPU)  (normalizer → MLP → tanh, checked vs JAX)       └─sim2sim: measured
```

- **Export**: the ONNX graph is built from the weights: observation normalization with the
  statistics learned in training, the policy MLP and the deterministic action (`tanh` of the
  mean). It is compared with the JAX policy before anything is written (max difference 1e-4).
- **sim2sim**: runs the exported file in the real gaitos stack (C++ observation, backend PD, the
  full model with every contact: MJX only collides the feet with the floor in training) in
  MuJoCo or in Gazebo, a physics engine the policy never saw, and measures velocity tracking
  against the simulator ground truth.

Go2 on flat ground (`specs/go2_flat.yaml`: 45 observations, 12 actions at 50 Hz, MLP 4 × 128,
kp 35 / kd 0.5): 100M steps with 4096 environments in 1 h 41 min on an RTX 4070 (8 GB), ≈17k
steps/s; it stops falling after ~10M steps. In gaitos, measured body velocity against the
command (6 s each, no falls):

| Command (vx, vy, wz) | MuJoCo | Gazebo |
|---|---|---|
| 1.0, 0, 0 | 1.00, 0.00, −0.02 | 1.15, 0.01, −0.01 |
| 0.5, 0, 0 | 0.61, −0.02, 0.00 | 0.62, −0.01, 0.00 |
| 0, 0.4, 0 | 0.01, 0.46, 0.04 | 0.01, 0.48, 0.12 |
| 0, 0, 0.8 | −0.02, −0.02, 0.86 | 0.01, −0.01, 1.14 |
| −0.4, 0, 0 | −0.53, 0.00, 0.01 | −0.50, 0.00, 0.01 |
| mean error (7 commands) | 0.07 | 0.15 |

```bash
src/gaitos/gaitos_rl/scripts/setup_env.sh                                   # once: .venvs/gaitos_rl
cd src/gaitos/gaitos_rl && PY=~/ws/legged_ws/.venvs/gaitos_rl/bin/python
$PY -m gaitos_rl.train specs/go2_flat.yaml --out runs/go2_flat
$PY -m gaitos_rl.export runs/go2_flat
python3 -m gaitos_rl.sim2sim runs/go2_flat/export/go2_policy.yaml [--sim gazebo]
ros2 launch gaitos_mujoco sim.launch.py robot:=go2 params:=$PWD/runs/go2_flat/export/go2_policy.yaml
```

Policies trained elsewhere (Isaac Lab, legged_gym, MuJoCo Playground) run the same way with
their ONNX file and a parameter file ([gaitos_policy](gaitos_policy/README.md)). Limits: flat
ground, MLP policies (no recurrent ones, no height scan); only the Go2 has a spec; not tried on
the real robot yet. Step by step: **[Go2 with a learned policy](docs/tutorials/go2_rl.md)**.

## Tutorials

Step by step, each robot in each simulator and the real robots: build, launch arguments,
modes, postures, walking, the vendor interfaces, known issues ([all the tutorials](docs/tutorials/README.md)).

| Robot | MuJoCo | Gazebo | Real robot |
|---|---|---|---|
| Go2 | [Go2 in MuJoCo](docs/tutorials/go2_mujoco.md) | [Go2 in Gazebo](docs/tutorials/go2_gazebo.md) | [Go2 real and DDS simulator](docs/tutorials/go2_real.md) |
| R1 | [R1 in MuJoCo](docs/tutorials/r1_mujoco.md) | [R1 in Gazebo](docs/tutorials/r1_gazebo.md) | [R1 real](docs/tutorials/r1_real.md) |
| NAO | [NAO in MuJoCo](docs/tutorials/nao_mujoco.md) | [NAO in Gazebo](docs/tutorials/nao_gazebo.md) | — |

Learned policies: [Go2 with a learned policy](docs/tutorials/go2_rl.md): train with `gaitos_rl`,
export, check in MuJoCo and Gazebo, run it as a gaitos mode.

## Documentation

| Page | Contents |
|---|---|
| [Build](docs/build.md) | Dependencies, FetchContent (SDK, messages, models), offline builds, CI. |
| [Quick start, in detail](docs/quickstart.md) | MuJoCo, Gazebo, the real Unitree robots, the DDS simulator, the display. |
| [Packages](docs/packages.md) | Every package of the repository and what it holds. |
| [Architecture and plugins](docs/architecture.md) | The real-time cycle, its stages, the plugin interfaces, writing a plugin. |
| [ROS 2 interfaces](docs/interfaces.md) | Topics, services, TF, the lifecycle node, node extensions. |
| [Operation modes](docs/modes.md) | Modes, their rules and the SRDF poses. |
| [Controllers and state estimation](docs/controllers.md) | Gait, stance, ZMP / LIPM, convex MPC, Kalman estimator, external odometry. |
| [Parameters](docs/parameters.md) | Parameter files, their order and blocks, gains. |
| [Vendor interfaces in simulation](docs/emulators.md) | Unitree DDS (R1, Go2) and naoqi_driver (NAO) in front of MuJoCo and Gazebo. |
| [Robots](docs/robots.md) | Go2, R1 and NAO: models, motors, contacts, backends; adding a robot. |
| [Safety and the real robot](docs/safety.md) | Read only, limits, gain ramp, watchdog, remote, a first-run sequence. |
| [Learned policies](gaitos_rl/README.md) | `gaitos_rl` (training, spec, export, sim2sim) and [`gaitos_policy`](gaitos_policy/README.md) (`PolicyController`). |
| [Status](docs/status.md) | What is verified and the known limitations. |
| [Tutorials](docs/tutorials/README.md) | Each robot in each simulator and the real robots, step by step. |

## License

Apache 2.0. The robot models come from
[unitree_ros](https://github.com/unitreerobotics/unitree_ros) and
[unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) (BSD-3-Clause, Unitree
Robotics) and [nao_robot](https://github.com/ros-naoqi/nao_robot) (BSD). The NAO meshes come
from the model "NAO with Ignition position controller" of [Gazebo Fuel](https://app.gazebosim.org/OpenRobotics/fuel/models/NAO%20with%20Ignition%20position%20controller) (OpenRobotics, CC BY 4.0).
