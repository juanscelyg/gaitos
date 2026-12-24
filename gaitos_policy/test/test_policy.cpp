//  Copyright 2026 Juan S. Cely G.
//  Licensed under the Apache License, Version 2.0 (see LICENSE)

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "ament_index_cpp/get_package_share_path.hpp"
#include "gaitos_common/Math.hpp"
#include "gaitos_policy/OnnxPolicy.hpp"
#include "gaitos_policy/PolicyController.hpp"
#include "gaitos_system/Gaitos.hpp"
#include "gaitos_system/testing.hpp"

using gaitos::Gaitos;
using gaitos_policy::OnnxPolicy;
using gaitos_policy::PolicyController;
namespace testutil = gaitos::testutil;

static auto * const ros_env = ::testing::AddGlobalTestEnvironment(new testutil::RosEnvironment);

namespace
{
const std::string kSource = GAITOS_SOURCE_DIR;
const std::string kModels = MODELS_DIR;

/// Robot files of the Go2 + go2_policy.yaml + overrides of the controller
gaitos::Params go2_params(const std::string & controller_yaml, const std::vector<std::string> & backend = {})
{
  auto files = testutil::robot_files(kSource, "go2", backend);
  files.push_back(kSource + "/gaitos_policy/params/go2_policy.yaml");
  files.push_back(testutil::overrides(controller_yaml));
  return testutil::make_params(files);
}

std::string with_model(const std::string & file, const std::string & extra = "")
{
  return "controllers:\n  policy:\n    model: " + kModels + "/" + file + "\n" + extra;
}

struct Fixture
{
  gaitos::RobotModelPtr model;
  PolicyController controller;
  gaitos::RobotState state;
  gaitos::ControlReference reference;
  gaitos::JointCommand command;
  bool ok{false};

  explicit Fixture(const std::string & yaml)
  {
    const auto root = go2_params(yaml);
    model = gaitos::RobotModel::from_params(root);
    ok = controller.initialize("policy", root.sub("controllers").sub("policy"), model);
    const auto n = model->joint_count();
    state.resize(n, model->leg_count());
    state.joints.position = model->pose("stand");
    command.resize(n);
    reference.joints.resize(n);
  }

  std::size_t index(const std::string & joint) const {return *model->joint_index(joint);}

  void cycles(int n, double dt = 0.002)
  {
    for (int i = 0; i < n; ++i) {
      ASSERT_TRUE(controller.update(state, reference, dt, command));
    }
  }
};

bool go2_assets()
{
  try {
    return std::filesystem::exists(ament_index_cpp::get_package_share_path("gaitos_description") /
             "robots/go2_description/mjcf/assets");
  } catch (...) {
    return false;
  }
}
}  // namespace

TEST(OnnxPolicy, MatchesOnnxRuntimePython)
{
  OnnxPolicy p(kModels + "/go2_mlp.onnx");   // dynamic batch: [batch, 48] -> [batch, 12]
  ASSERT_EQ(p.input_size(), 48u);
  ASSERT_EQ(p.output_size(), 12u);
  std::ifstream f(kModels + "/go2_mlp_expected.txt");
  std::string line;
  std::getline(f, line);   // comment
  std::vector<float> in, out;
  for (auto * v : {&in, &out}) {
    std::getline(f, line);
    std::istringstream s(line);
    for (float x; s >> x; ) {
      v->push_back(x);
    }
  }
  ASSERT_EQ(in.size(), 48u);
  ASSERT_EQ(out.size(), 12u);
  std::copy(in.begin(), in.end(), p.input());
  p.run();
  for (std::size_t i = 0; i < 12; ++i) {
    EXPECT_NEAR(p.output()[i], out[i], 1e-5) << "action " << i;
  }
}

TEST(OnnxPolicy, RejectsWhatItCannotRun)
{
  EXPECT_THROW(OnnxPolicy("/nonexistent/policy.onnx"), std::runtime_error);
}

TEST(PolicyController, ZeroPolicyHoldsTheDefaultPoseAtThePolicyRate)
{
  Fixture fx(with_model("go2_zero.onnx"));
  ASSERT_TRUE(fx.ok);
  EXPECT_EQ(fx.controller.observation_size(), 48u);
  fx.controller.activate(fx.state);
  fx.cycles(50);   // 0.1 s at 500 Hz: inferences at 0, 20, 40, 60, 80 ms
  EXPECT_EQ(fx.controller.inferences(), 5u);
  fx.cycles(250);  // past blend_time (0.5 s): the targets are the default pose of the policy
  EXPECT_NEAR(fx.command.position[fx.index("FL_hip_joint")], 0.1, 1e-9);
  EXPECT_NEAR(fx.command.position[fx.index("FR_hip_joint")], -0.1, 1e-9);
  EXPECT_NEAR(fx.command.position[fx.index("RL_thigh_joint")], 1.0, 1e-9);
  EXPECT_NEAR(fx.command.position[fx.index("FR_calf_joint")], -1.5, 1e-9);
  EXPECT_DOUBLE_EQ(fx.command.kp[0], 25.0);
  EXPECT_DOUBLE_EQ(fx.command.kd[0], 0.5);
}

TEST(PolicyController, ObservationFollowsTheConfiguredLayout)
{
  Fixture fx(with_model("go2_zero.onnx"));
  ASSERT_TRUE(fx.ok);
  const double pitch = 0.3;
  fx.state.imu.orientation = gaitos::rpy_to_quaternion({0.0, pitch, 0.0});
  fx.state.imu.angular_velocity = {0.1, 0.2, 0.3};
  fx.state.base.valid = false;   // base_lin_vel: zeros
  fx.state.joints.position[fx.index("FR_thigh_joint")] = 0.8 + 0.05;
  fx.state.joints.velocity[fx.index("RR_calf_joint")] = -2.0;
  fx.reference.linear_velocity = {5.0, -0.2, 0.0};   // vx beyond max_command
  fx.reference.angular_velocity = {0.0, 0.0, 2.0};
  fx.controller.activate(fx.state);
  fx.cycles(1);
  const auto & o = fx.controller.last_observation();
  ASSERT_EQ(o.size(), 48u);
  for (int i = 0; i < 3; ++i) {
    EXPECT_FLOAT_EQ(o[i], 0.0f);   // base_lin_vel
  }
  EXPECT_FLOAT_EQ(o[3], 0.1f);   // base_ang_vel
  EXPECT_FLOAT_EQ(o[5], 0.3f);
  EXPECT_NEAR(o[6], std::sin(pitch), 1e-6);   // projected_gravity: nose down, gravity forward
  EXPECT_NEAR(o[7], 0.0, 1e-6);
  EXPECT_NEAR(o[8], -std::cos(pitch), 1e-6);
  EXPECT_FLOAT_EQ(o[9], 1.0f);    // velocity_command within max_command [1.0, 0.5, 1.0]
  EXPECT_FLOAT_EQ(o[10], -0.2f);
  EXPECT_FLOAT_EQ(o[11], 1.0f);
  // joint_pos in the policy order (FL, FR, RL, RR by type): FR_thigh is the 6th joint
  EXPECT_NEAR(o[12 + 5], 0.05, 1e-6);
  // FL_thigh at the SRDF stand (0.67): relative to the policy default 0.8
  EXPECT_NEAR(o[12 + 4], fx.state.joints.position[fx.index("FL_thigh_joint")] - 0.8, 1e-6);
  // joint_vel: RR_calf is the 12th
  EXPECT_FLOAT_EQ(o[24 + 11], -2.0f);
  for (int i = 36; i < 48; ++i) {
    EXPECT_FLOAT_EQ(o[i], 0.0f);   // last_action of a zero policy
  }
}

TEST(PolicyController, ActionsAreClippedAndScaled)
{
  Fixture fx(with_model("go2_mlp.onnx", "    clip_actions: 0.1\n    blend_time: 0.0\n"));
  ASSERT_TRUE(fx.ok);
  fx.controller.activate(fx.state);
  fx.cycles(1);
  // q = default + 0.25 * clip(action, ±0.1): within 0.025 of the default, and moved
  const std::vector<std::string> order{"FL_hip_joint", "FR_hip_joint", "RL_hip_joint",
    "RR_hip_joint", "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint"};
  const std::vector<double> def{0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5};
  double moved = 0.0;
  for (std::size_t k = 0; k < order.size(); ++k) {
    const double d = fx.command.position[fx.index(order[k])] - def[k];
    EXPECT_LE(std::abs(d), 0.025 + 1e-9) << order[k];
    moved = std::max(moved, std::abs(d));
  }
  EXPECT_GT(moved, 0.01);
}

TEST(PolicyController, ExternalJointsObservesTheJointsDrivenFromOutside)
{
  // joint_vel replaced by external_joints (12 values too: the 48 of go2_zero.onnx)
  Fixture fx(with_model("go2_zero.onnx",
      "    observation:\n      terms: [base_lin_vel, base_ang_vel, projected_gravity, "
      "velocity_command, joint_pos, external_joints, last_action]\n"));
  ASSERT_TRUE(fx.ok);
  fx.state.external_weight[fx.index("FR_thigh_joint")] = 1.0;
  fx.state.external_weight[fx.index("RL_calf_joint")] = 0.5;
  fx.controller.activate(fx.state);
  fx.cycles(1);
  const auto & o = fx.controller.last_observation();
  ASSERT_EQ(o.size(), 48u);
  // policy order (FL, FR, RL, RR by type): FR_thigh is the 6th joint, RL_calf the 11th
  for (int j = 0; j < 12; ++j) {
    const float expected = j == 5 ? 1.0f : j == 10 ? 0.5f : 0.0f;
    EXPECT_FLOAT_EQ(o[24 + j], expected) << "joint " << j;
  }
}

TEST(PolicyController, RefusesAModelThatDoesNotMatchTheObservation)
{
  // Without last_action the observation has 36 values; the model takes 48
  Fixture fx(with_model("go2_zero.onnx",
      "    observation:\n      terms: [base_lin_vel, base_ang_vel, projected_gravity, "
      "velocity_command, joint_pos, joint_vel]\n"));
  EXPECT_FALSE(fx.ok);
}

// The plugin through pluginlib in the gaitos cycle, against MuJoCo. A zero policy is a bare PD
// (kp 25) on the Isaac Lab default pose: it holds the Go2 up but sags under its weight (z 0.24 m,
// pitched back 0.25 rad, rear calves 0.5 rad off), which a trained policy compensates with its
// actions. So this checks the wiring (mode, controller, joint order) and that it stays up.
TEST(PolicyController, Go2InMujocoStaysUpWithTheZeroPolicy)
{
  if (!go2_assets()) {
    GTEST_SKIP() << "gaitos_description was built with GAITOS_FETCH_ASSETS=OFF";
  }
  Gaitos g;
  g.configure(go2_params(with_model("go2_zero.onnx"), {"gaitos_mujoco/params/go2_mujoco.yaml"}));
  ASSERT_TRUE(g.start());
  auto step_for = [&g](double seconds) {
      for (int i = 0; i < static_cast<int>(seconds * g.frequency()); ++i) {
        ASSERT_TRUE(g.step());
      }
    };
  auto request = [&g](const std::string & mode) {
      auto f = g.request_mode(mode);
      g.step();
      const auto r = f.get();
      ASSERT_TRUE(r.success) << r.message;
    };
  request("stand_up");
  step_for(2.5);
  request("locomotion_rl");
  step_for(3.0);
  EXPECT_EQ(g.state().mode, "locomotion_rl");
  EXPECT_EQ(g.state().controller, "policy");
  // The policy order (by type) reaches the robot order (SDK, by leg): FR_hip 0 is -0.1, RL_thigh 10
  // is 1.0, RR_calf 8 is -1.5
  const auto & cmd = g.state().command.position;
  EXPECT_NEAR(cmd[0], -0.1, 1e-9);
  EXPECT_NEAR(cmd[10], 1.0, 1e-9);
  EXPECT_NEAR(cmd[8], -1.5, 1e-9);
  const auto & truth = g.state().external_odometry.at("ground_truth").odometry;
  EXPECT_GT(truth.position.z(), 0.2);
  const Eigen::Vector3d up = truth.orientation * Eigen::Vector3d::UnitZ();
  EXPECT_GT(up.z(), std::cos(0.4));
  g.stop();
}
