# Status

[← gaitos](../README.md#documentation)

gaitos also builds and passes `colcon test` with ROS 2 Lyrical Luth (85 tests), and CI builds and
tests both distributions ([Build](build.md#continuous-integration)). The runs below were done on
this machine with ROS 2 rolling (`colcon test`, plus launch runs):

- Go2, `ros2 launch gaitos_mujoco sim.launch.py`: mode services, `cmd_vel` walking (2.4 m),
  odometry vs ground truth (2.21 vs 2.41 m), status, TF with `robot_state_publisher`.
  In the tests: stand up, body pose, trot following vx, vy and wz, sit, goal relative to
  the body, convex MPC walking and turning.
- Go2 with a learned policy (`gaitos_policy` + `gaitos_rl`): `go2_flat` trained 100M steps
  (4096 MJX environments, RTX 4070 8 GB, 1 h 41 min, ≈17k steps/s; reward 27.3, episodes 993
  of 1000 steps); export checked against JAX (3.8e-06); `gaitos_rl.sim2sim` in `gaitos_mujoco`
  (full model, C++ observation and PD): stand_up → `locomotion_rl`, 7 commands of 6 s with no
  fall (base ≥ 0.29 m, tilt ≤ 0.05 rad); measured vs commanded vx 1.0 → 1.00, 0.5 → 0.61,
  −0.4 → −0.53, vy 0.4 → 0.46, wz 0.8 → 0.86, (0.6, 0, 0.5) → (0.66, −0.03, 0.53); mean error
  0.07. In `gaitos_gazebo` (`sim2sim --sim gazebo`), the same 7 commands with no fall (base
  ≥ 0.28 m, tilt ≤ 0.11 rad), mean error 0.15: it turns faster than commanded (wz 0.8 → 1.14).
  It comes with gaitos (`gaitos_policy/models/go2_flat.onnx`, loaded by `go2.yaml`): every Go2
  launch has `locomotion_rl`; the installed one gives the same 0.07 in MuJoCo and 0.15 in Gazebo.
  `gaitos_policy`: 7 tests (ONNX Runtime vs Python, layout, Go2 in MuJoCo with a zero
  policy); `gaitos_rl`: 13 pytest tests on the CPU. Only flat ground; not tried on the robot.
- R1 with a learned policy (`gaitos_rl` `r1_flat`): the 12 leg joints (waist and arms held in
  `stand`), 47 observations with a gait clock; 200M steps (4096 MJX environments, RTX 4070,
  5 h 40 min, ≈10k steps/s; reward 32.2, episodes 797 of 1000 with every randomization on);
  export checked against JAX (5.4e-06). Torque and targets clamped to the URDF as in gaitos;
  motor models (armature, damping, friction), PD damping (×0.8–1.5) and action latency
  (0–12 ms) randomized; smooth actions (`action_rate`, `joint_acc`). `sim2sim`, 7 commands, no
  fall: `gaitos_mujoco` mean error 0.14 (pelvis ≥ 0.687 m, tilt ≤ 0.32 rad), `gaitos_gazebo`
  (`empty_fine`) 0.13 (pelvis ≥ 0.684 m; 0.14 repeated, 0.09 with other commands): vx 0.6 →
  0.48, wz 0.6 → 0.67 (−0.6 → −0.58), 0.4 m/s turning 0.4 → 0.39 / 0.31. It does not walk
  sideways or backwards. Of the last five checkpoints all pass in MuJoCo, only the last follows
  the commands in Gazebo. The previous run (`r1_flat_v3`: error 0.55 in Gazebo, sideways drift
  and yaw) chattered at ~10 Hz, which Gazebo turned into a ~6 Hz wobble. `gaitos_rl`: 22 pytest
  tests. Legs only; not tried on the robot. Shipped as `gaitos_policy/models/r1_flat.onnx` and
  loaded by the R1 configuration: `locomotion_rl` is in every R1 launch (checked in
  `gaitos_mujoco` and `gaitos_gazebo` without extra params: 0.4 m/s commanded, ~0.3 m/s).
- Go2, `ros2 launch gaitos_gazebo sim.launch.py`: node inside gz-sim, services, `cmd_vel`
  walking, `/clock`, the whole MuJoCo sequence of the quick start (body pose, walking, goal
  relative to the body, convex MPC walking and stopping, stand down).
- Go2, `ros2 launch gaitos_unitree robot.launch.py dds_sim:=true` against `go2_dds_sim`:
  stand up and walk through unitree_sdk2; read only sends no command.
- R1 with Dex3-1 hands (`model:=dex3`, MuJoCo): through `ros2 launch`, gaitos and
  robot_state_publisher get `r1_dex3.urdf` (30.53 kg) and `r1_dex3.srdf` (stand pose with ankle
  pitch −0.28); stands in `stand_up` and `balance_stand` and walks from there with a twist (test
  `R1Dex3ModelStandsAndWalks`). `squat` tips it over. In Gazebo too (`gaitos_gazebo
  model:=dex3`, `urdf/r1_dex3_gazebo.urdf`, hands with mass and meshes, no collisions): stands
  and walks 0.77 m in 10 s with `locomotion_lipm`. The learned policy (trained without hands)
  does not fall with them, mean error 0.23 in MuJoCo and in Gazebo (0.14 / 0.13 without).
- R1 whole-body learned policy (`gaitos_rl` `r1_fullbody`, `r1_fullbody_turn`,
  `r1_fullbody_arms`, `r1_fullbody_arms_hold`, `r1_fullbody_arms_mix`; Dex3-1 hands): 24 joints (legs, waist, arms), 107
  observations (gait clock, `external_joints`), a walking reference for hips, knees and
  shoulders, trained also with the arms driven from outside; a chain of seven runs continued with
  `--restore` (~27 h, RTX 4070; two runs from scratch with a strict posture never walked).
  Checkpoint 76M of `r1_fullbody_arms_mix`, shipped as `gaitos_policy/models/r1_fullbody.onnx`
  + `params/r1_fullbody_policy.yaml` (not the default; it adds `external_joints.groups: [arms]`).
  `sim2sim` with hands, 7 commands, arms free, no fall: MuJoCo 0.12, Gazebo 0.16 / 0.15 / 0.15
  (vx 0.6 → 0.63–0.66, turn in place 0.6 → 0.40 / 0.41–0.49, backwards, stops; no side steps). Left arm moved over
  `joint_targets`: waved, no fall (MuJoCo 0.22, Gazebo 0.24–0.29, overspeed at 0.6 m/s); held in
  front, MuJoCo 0.24, Gazebo falls 3 of 3 at 0.6 m/s (it turns to that side and speeds up). The
  policy before, not trained with external arms, fell at once. With the arms driven 75 % of the
  time (`r1_fullbody_arms_hold`) it forgot walking backwards with the arms free; 35 % keeps it. `RobotState::external_weight` and the
  term `external_joints` tested. `gaitos_rl`: 33 pytest tests. Not tried on the robot.
- R1 with Dex3-1 hands behind the R1 interface (`gaitos_unitree_sim model:=dex3 bringup:=true`,
  MuJoCo): r1_locomotion stand, walk (`balance_stand`) and `cmd_vel` 0.3 m/s (0.56 m), and an
  `arm_sdk` left shoulder pitch of −0.3 rad held in `balance_stand` (pitch 0.04 rad).
- R1: MuJoCo stand, body pose, squat and LIPM walking (forward ≤ 0.15 m/s, turning);
  Gazebo (0.5 ms world) stand and LIPM walking (≈1 m in the launch run, longer walks still
  fall after 15–20 s).
- NAO in MuJoCo and Gazebo: from `crouch` (torso at 0.23 m) to `stand_init` (0.32 m), steady in
  `balance_stand` with body posture, and back to `crouch` (test `NaoStandsFromCrouch` in MuJoCo).
  Walking forward ≈0.06 m/s and turning in place 0.33 rad/s (test `NaoWalks`); Gazebo walked
  0.8 m in 14 s.
- NAO model with the Fuel meshes: `mjcf/nao.xml` with the meshes as visual geoms has the same
  bodies, joints, inertias and collisions as without them (compared with the visuals removed);
  both NAO MuJoCo tests pass with it, and Gazebo renders the same `.dae` with their texture.
- NAO behind naoqi_driver (`gaitos_naoqi_sim`), MuJoCo and Gazebo, driven by a client of the
  naoqi_driver topics: `/joint_states` (26 joints), `/imu/torso`, `/joint_angles` (setAngles to
  (0.5, 0.2) reached, changeAngles −0.3), `/cmd_vel` 0.05 m/s for 8 s (0.36–0.41 m) and stop,
  `/move_base_simple/goal` 0.2 m ahead (0.18–0.195 m), TF odom → base_link → base_footprint and
  the links.
- Go2 emulated (`gaitos_unitree_sim robot:=go2`), MuJoCo and Gazebo, driven by a client of
  the SportClient protocol: StandUp, BalanceStand, Euler (pitch 0.2), Move 0.4 m/s (2.3 m in
  6 s), turning, StopMove, Sit, RiseSit, StandDown, Damp, with the sport mode of
  `/sportmodestate` following (7, 6, 1, 3, 10, 1, 5, 7) and `/lowstate` at 500 Hz.
- unitree_r1 against the emulated R1 (`gaitos_unitree_sim`, `bringup:=true`), MuJoCo and
  Gazebo: r1_state publishes joint_states and odometry from `/lowstate` (500 Hz) and
  `/odommodestate`, r1_locomotion changes FSM (stand, walk, damp) and walks with `cmd_vel`
  (0.85 m in MuJoCo, 0.90 m in Gazebo in 10 s, odometry within 3 cm of the ground truth).
- unitree_r1's `r1_control` (ros2_control with r1_arm and r1_hand) against the emulated R1 with
  `arm_sdk:=true dex3:=true`, MuJoCo: `arm_takeover` activates the arm, both hands and their
  controllers; a trajectory of the upper body (left shoulder −0.3, elbow 0.9, head yaw 0.4 rad)
  reaches −0.26 / 0.92 in `/lowstate`, one of the left hand reaches −1.0 in `/dex3/left/state`,
  and r1_locomotion ignores `cmd_vel` while the arms are held (FSM 816). On rolling its spawners
  need `--param-file` with its `controllers.yaml`.

Limitations:

- R1 walking: forward up to 0.15 m/s and turning; faster or lateral walking falls. It needs
  stiffer legs than the SDK2 example (kp 600).
- R1 balance with the arms: `balance_stand` has no feedback of the centre of mass, so an arm
  held well forward through `arm_sdk` (left shoulder pitch −0.8 rad) tips the R1 over in about
  5 s, with or without hands (reproduced with unitree_r1's r1_arm and with `/arm_sdk` directly);
  −0.3 rad holds. With the hands, `squat` also falls.
- Not tested on the real robots.
- CycloneDDS 11 (ROS rolling) vs 0.10 (unitree_sdk2): a ROS 2 subscriber on an SDK topic
  (`ros2 topic echo /lowstate` or `/lowcmd` with the unitree_ros2 messages) makes the
  CycloneDDS 0.10 side crash with a segfault (`ddsi_xt_type_init_impl with invalid type
  object`). That side is the gaitos node itself or `go2_dds_sim`, and could be the robot's
  services. Listing topics is safe, and so is gaitos sharing the domain without such
  subscribers. With the robot, use a `ROS_DOMAIN_ID` other than 0. `robot.launch.py` warns
  when it is 0.
- NAO: no NAOqi / LoLA backend for the real robot yet; walking only on flat ground, slower
  than NAOqi's walk, and `moveTo` stops a little short of the goal (≈1–2 cm).

The clips (`docs/media`) are made with the tools in `docs/tools`: `record_mujoco.sh` (the
`gaitos_mujoco snapshot` tool, offscreen EGL rendering of a scripted run, `--frames` for
sequences), `record_gazebo.sh` (a fixed camera added to the world, its images bridged to ROS and
saved) and `make_gif.py`. Each tutorial ends with the command of its clips.
