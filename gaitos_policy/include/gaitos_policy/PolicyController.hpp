//  Copyright 2026 Juan S. Cely G.
//  Licensed under the Apache License, Version 2.0 (see LICENSE)

#ifndef GAITOS_POLICY__POLICYCONTROLLER_HPP_
#define GAITOS_POLICY__POLICYCONTROLLER_HPP_

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "gaitos_core/ControllerBase.hpp"
#include "gaitos_core/Gains.hpp"
#include "gaitos_policy/OnnxPolicy.hpp"

namespace gaitos_policy
{

/**
 * @class PolicyController
 * @brief A learned locomotion policy (ONNX) as a gaitos controller: joint position targets
 * around a default pose, tracked by the joint PD of the actuators, as most RL locomotion
 * policies are trained (Isaac Lab, legged_gym).
 *
 * Every 1 / `rate` seconds it builds the observation from the robot state and the velocity
 * reference of the mode (e.g. LocomotionMode, from cmd_vel), runs the policy and keeps the
 * action until the next inference (the "decimation" of the training environments):
 *
 *   q_target = default + action_scale * clip(action)
 *
 * The observation is the concatenation of `observation.terms`, in order, each times its scale
 * and clipped to ±`clip_observations`:
 *
 * | term                | size | value                                                  |
 * |---------------------|------|--------------------------------------------------------|
 * | `base_lin_vel`      | 3    | estimated base velocity, body frame (zero if invalid)  |
 * | `base_ang_vel`      | 3    | IMU angular velocity, body frame                       |
 * | `projected_gravity` | 3    | gravity direction (0, 0, -1) in the body frame         |
 * | `velocity_command`  | 3    | vx, vy, wz of the mode reference, within `max_command` |
 * | `joint_pos`         | n    | joint positions minus the default pose                 |
 * | `joint_vel`         | n    | joint velocities                                       |
 * | `last_action`       | n    | previous action (after clipping)                       |
 * | `gait_phase`        | 2    | sin, cos of 2π t / `phase_period` since activation     |
 *
 * n and the order of the joints are those of `joints` (the policy order, which is often not
 * the order of the robot: Isaac Lab orders by joint type, the Unitree SDK by leg). Robot
 * joints not in `joints` hold the default pose.
 *
 * @code{.yaml}
 * controllers:
 *   policy:
 *     plugin: gaitos_policy/PolicyController
 *     model: package://my_policies/go2_flat.onnx
 *     rate: 50.0                     # [Hz] policy rate (control rate / decimation)
 *     joints: [FL_hip_joint, FR_hip_joint, ...]    # policy order (default: robot order)
 *     default_pose: stand            # SRDF pose, or default_positions: [...] (policy order)
 *     action_scale: [0.25]           # one value, or one per joint
 *     clip_actions: 100.0
 *     clip_observations: 100.0
 *     max_command: [1.0, 0.5, 1.0]   # vx, vy, wz
 *     observation:
 *       terms: [base_lin_vel, base_ang_vel, projected_gravity, velocity_command,
 *               joint_pos, joint_vel, last_action]
 *       scales: {base_ang_vel: [0.25], joint_vel: [0.05]}   # per term: one value or one per element
 *     blend_time: 0.2                # [s] from the measured pose to the policy targets
 *     gains: {legs: {kp: 25.0, kd: 0.5}}
 * @endcode
 */
class PolicyController : public gaitos::ControllerBase
{
public:
  enum class Term {BaseLinVel, BaseAngVel, ProjectedGravity, VelocityCommand, JointPos, JointVel,
    LastAction, GaitPhase, ExternalJoints};

  void activate(const gaitos::RobotState & state) override;
  bool update(
    const gaitos::RobotState & state, const gaitos::ControlReference & reference, double dt,
    gaitos::JointCommand & command) override;
  void reset() override;

  /// Size of the observation the configuration builds
  std::size_t observation_size() const {return observation_size_;}
  /// Number of policy inferences since activation (for tests and diagnostics)
  std::size_t inferences() const {return inferences_;}
  /// Last observation given to the policy
  const std::vector<float> & last_observation() const {return observation_;}

protected:
  bool on_initialize() override;

private:
  struct TermConfig
  {
    Term term;
    std::size_t size;
    std::vector<double> scale;   ///< one per element
  };

  void build_observation(const gaitos::RobotState & state, const gaitos::ControlReference & ref);
  void infer();

  std::unique_ptr<OnnxPolicy> policy_;
  std::vector<std::size_t> joints_;     ///< robot index of each policy joint
  std::vector<double> default_q_;       ///< policy order
  std::vector<double> hold_q_;          ///< robot order: default pose of every joint
  std::vector<double> action_scale_;    ///< policy order
  std::vector<TermConfig> terms_;
  gaitos::JointGains gains_;
  Eigen::Vector3d max_command_{1.0, 0.5, 1.0};
  double period_{0.02};
  double clip_actions_{100.0};
  double clip_observations_{100.0};
  double phase_period_{0.5};
  double blend_time_{0.2};
  std::size_t observation_size_{0};

  // Run time
  std::vector<float> observation_;
  std::vector<float> action_;          ///< last action, clipped, policy order
  std::vector<double> start_q_;
  std::vector<double> target_q_;       ///< robot order
  double elapsed_{0.0};
  double since_inference_{0.0};
  bool have_action_{false};
  std::size_t inferences_{0};
};

}  // namespace gaitos_policy

#endif  // GAITOS_POLICY__POLICYCONTROLLER_HPP_
