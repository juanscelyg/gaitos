<h1 align="center"><img src="docs/images/gaitos_logo.png" alt="gaitos" width="480"></h1>

<<<<<<< HEAD
<p align="center"><a href="https://github.com/juanscelyg/gaitos/actions/workflows/rolling.yml"><img src="https://github.com/juanscelyg/gaitos/actions/workflows/rolling.yml/badge.svg?branch=rolling" alt="rolling"></a> <a href="https://github.com/juanscelyg/gaitos/actions/workflows/lyrical.yml"><img src="https://github.com/juanscelyg/gaitos/actions/workflows/lyrical.yml/badge.svg?branch=rolling" alt="lyrical"></a></p>
=======
<p align="center"><a href="https://github.com/juanscelyg/gaitos/actions/workflows/rolling.yml"><img src="https://github.com/juanscelyg/gaitos/actions/workflows/rolling.yml/badge.svg?branch=rolling" alt="rolling"></a> <a href="https://github.com/juanscelyg/gaitos/actions/workflows/lyrical.yml"><img src="https://github.com/juanscelyg/gaitos/actions/workflows/lyrical.yml/badge.svg?branch=lyrical" alt="lyrical"></a> <a href="https://github.com/juanscelyg/gaitos/actions/workflows/jazzy.yml"><img src="https://github.com/juanscelyg/gaitos/actions/workflows/jazzy.yml/badge.svg?branch=jazzy" alt="jazzy"></a></p>
>>>>>>> rolling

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

## Tutorials

Step by step, each robot in each simulator and the real robots: build, launch arguments,
modes, postures, walking, the vendor interfaces, known issues ([all the tutorials](docs/tutorials/README.md)).

| Robot | MuJoCo | Gazebo | Real robot |
|---|---|---|---|
| Go2 | [Go2 in MuJoCo](docs/tutorials/go2_mujoco.md) | [Go2 in Gazebo](docs/tutorials/go2_gazebo.md) | [Go2 real and DDS simulator](docs/tutorials/go2_real.md) |
| R1 | [R1 in MuJoCo](docs/tutorials/r1_mujoco.md) | [R1 in Gazebo](docs/tutorials/r1_gazebo.md) | [R1 real](docs/tutorials/r1_real.md) |
| NAO | [NAO in MuJoCo](docs/tutorials/nao_mujoco.md) | [NAO in Gazebo](docs/tutorials/nao_gazebo.md) | — |

### Learned policies (reinforcement learning)

Walking policies trained in gaitos (`gaitos_rl`: MuJoCo MJX + Brax PPO on one GPU) and run as one
more gaitos controller (`gaitos_policy`: ONNX Runtime), in the `locomotion_rl` mode.

| | Go2 | R1 |
|---|:---:|:---:|
| **MuJoCo** | [<img src="docs/media/go2_mujoco_rl.gif" alt="Go2 walking forward, sideways, turning and backwards with a learned policy in MuJoCo" width="240">](docs/tutorials/go2_rl.md) | [<img src="docs/media/r1_mujoco_rl.gif" alt="R1 walking forward, turning in place and turning while walking with a learned policy in MuJoCo" width="240">](docs/tutorials/r1_rl.md) |
| **Gazebo** | [<img src="docs/media/go2_gazebo_rl.gif" alt="Go2 walking forward, sideways, turning and backwards with the same learned policy in Gazebo" width="240">](docs/tutorials/go2_rl.md) | [<img src="docs/media/r1_gazebo_rl.gif" alt="R1 walking forward, turning in place and turning while walking with the same learned policy in Gazebo" width="240">](docs/tutorials/r1_rl.md) |
| **Tutorial** | [Go2 with a learned policy](docs/tutorials/go2_rl.md): how it works, the training environment, the spec, training (100M steps, 1 h 41 min on an RTX 4070), export to ONNX, sim2sim in MuJoCo and Gazebo, running it as a mode, the real robot, customizing the training, problems | [R1 with a learned policy](docs/tutorials/r1_rl.md): what changes for a humanoid (legs only, gait clock, soft ankles, feet as bodies), training (200M steps, 5 h 40 min), picking the checkpoint with sim2sim, URDF limits, motor models, smooth actions and latency for Gazebo |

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
