//  Copyright 2026 Juan S. Cely G.
//  Licensed under the Apache License, Version 2.0 (see LICENSE)

#include "gaitos_policy/PolicyController.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

#include "gaitos_common/Params.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace gaitos_policy
{

namespace
{
const std::map<std::string, PolicyController::Term> kTerms{
  {"base_lin_vel", PolicyController::Term::BaseLinVel},
  {"base_ang_vel", PolicyController::Term::BaseAngVel},
  {"projected_gravity", PolicyController::Term::ProjectedGravity},
  {"velocity_command", PolicyController::Term::VelocityCommand},
  {"joint_pos", PolicyController::Term::JointPos},
  {"joint_vel", PolicyController::Term::JointVel},
  {"external_joints", PolicyController::Term::ExternalJoints},
  {"last_action", PolicyController::Term::LastAction},
  {"gait_phase", PolicyController::Term::GaitPhase}};

/// One value for every element, or one per element
std::vector<double> per_element(const std::vector<double> & v, std::size_t n, const std::string & what)
{
  if (v.size() == 1) {
    return std::vector<double>(n, v[0]);
  }
  if (v.size() != n) {
    throw std::runtime_error(what + ": " + std::to_string(v.size()) + " values for " +
            std::to_string(n) + " elements (give one, or one per element)");
  }
  return v;
}
}  // namespace

bool PolicyController::on_initialize()
{
  const auto & m = model();
  try {
    // Policy joints: their robot indices, in the policy order
    const auto names = params().get<std::vector<std::string>>("joints", {});
    joints_.clear();
    if (names.empty()) {
      for (std::size_t i = 0; i < m.joint_count(); ++i) {
        joints_.push_back(i);
      }
    } else {
      for (const auto & n : names) {
        const auto i = m.joint_index(n);
        if (!i) {
          logger().error() << "Unknown joint " << n;
          return false;
        }
        joints_.push_back(*i);
      }
    }
    const std::size_t n = joints_.size();

    // Default pose: an SRDF pose for every robot joint, then default_positions (policy order)
    const auto pose = params().get<std::string>("default_pose", "stand");
    if (!m.has_pose(pose)) {
      logger().error() << "No pose " << pose << " in the SRDF";
      return false;
    }
    hold_q_ = m.pose(pose);
    const auto positions = params().get<std::vector<double>>("default_positions", {});
    if (!positions.empty()) {
      const auto p = per_element(positions, n, "default_positions");
      for (std::size_t k = 0; k < n; ++k) {
        hold_q_[joints_[k]] = p[k];
      }
    }
    default_q_.resize(n);
    for (std::size_t k = 0; k < n; ++k) {
      default_q_[k] = hold_q_[joints_[k]];
    }

    action_scale_ = per_element(
      params().get<std::vector<double>>("action_scale", {0.25}), n, "action_scale");
    clip_actions_ = params().get<double>("clip_actions", clip_actions_);
    clip_observations_ = params().get<double>("clip_observations", clip_observations_);
    max_command_ = params().get_vector3("max_command", max_command_);
    phase_period_ = params().get<double>("phase_period", phase_period_);
    blend_time_ = params().get<double>("blend_time", blend_time_);
    const double rate = params().get<double>("rate", 50.0);
    if (rate <= 0.0) {
      logger().error() << "rate must be > 0";
      return false;
    }
    period_ = 1.0 / rate;
    gains_ = gaitos::read_gains(params().sub("gains"), m, 20.0, 0.5);

    // Observation layout
    const gaitos::Params obs = params().sub("observation");
    const auto term_names = obs.get<std::vector<std::string>>(
      "terms", {"base_lin_vel", "base_ang_vel", "projected_gravity", "velocity_command",
        "joint_pos", "joint_vel", "last_action"});
    const gaitos::Params scales = obs.sub("scales");
    terms_.clear();
    observation_size_ = 0;
    for (const auto & t : term_names) {
      const auto it = kTerms.find(t);
      if (it == kTerms.end()) {
        logger().error() << "Unknown observation term " << t;
        return false;
      }
      std::size_t size = 3;
      switch (it->second) {
        case Term::JointPos: case Term::JointVel: case Term::LastAction:
        case Term::ExternalJoints: size = n; break;
        case Term::GaitPhase: size = 2; break;
        default: break;
      }
      terms_.push_back({it->second, size,
          per_element(scales.get<std::vector<double>>(t, {1.0}), size, "observation.scales." + t)});
      observation_size_ += size;
    }

    // The model, checked against the configuration
    const auto path = gaitos::resolve_uri(params().require<std::string>("model"));
    policy_ = std::make_unique<OnnxPolicy>(path);
    if (policy_->input_size() != observation_size_) {
      logger().error() << path << " takes " << policy_->input_size() <<
        " observations, the configured terms give " << observation_size_;
      return false;
    }
    if (policy_->output_size() != n) {
      logger().error() << path << " gives " << policy_->output_size() << " actions for " << n <<
        " joints";
      return false;
    }
    logger().info() << "Policy " << path << ": " << observation_size_ << " observations, " << n <<
      " actions at " << rate << " Hz";
  } catch (const std::exception & e) {
    logger().error() << e.what();
    return false;
  }
  observation_.assign(observation_size_, 0.0f);
  action_.assign(joints_.size(), 0.0f);
  target_q_ = hold_q_;
  return true;
}

void PolicyController::reset()
{
  std::fill(action_.begin(), action_.end(), 0.0f);
  elapsed_ = 0.0;
  since_inference_ = 0.0;
  have_action_ = false;
  inferences_ = 0;
}

void PolicyController::activate(const gaitos::RobotState & state)
{
  reset();
  start_q_ = state.joints.position;
  target_q_ = hold_q_;
}

void PolicyController::build_observation(
  const gaitos::RobotState & state, const gaitos::ControlReference & ref)
{
  std::size_t k = 0;
  auto put = [&](double v, double scale) {
      observation_[k++] = static_cast<float>(
        std::clamp(v * scale, -clip_observations_, clip_observations_));
    };
  for (const auto & t : terms_) {
    const auto & s = t.scale;
    switch (t.term) {
      case Term::BaseLinVel: {
          const Eigen::Vector3d v = state.base.valid ?
            state.base.linear_velocity_body() : Eigen::Vector3d::Zero();
          for (int i = 0; i < 3; ++i) {put(v(i), s[i]);}
          break;
        }
      case Term::BaseAngVel:
        for (int i = 0; i < 3; ++i) {put(state.imu.angular_velocity(i), s[i]);}
        break;
      case Term::ProjectedGravity: {
          const Eigen::Vector3d g = state.imu.orientation.conjugate() * Eigen::Vector3d(0, 0, -1);
          for (int i = 0; i < 3; ++i) {put(g(i), s[i]);}
          break;
        }
      case Term::VelocityCommand: {
          const double c[3] = {ref.linear_velocity.x(), ref.linear_velocity.y(),
            ref.angular_velocity.z()};
          for (int i = 0; i < 3; ++i) {
            put(std::clamp(c[i], -max_command_(i), max_command_(i)), s[i]);
          }
          break;
        }
      case Term::JointPos:
        for (std::size_t j = 0; j < joints_.size(); ++j) {
          put(state.joints.position[joints_[j]] - default_q_[j], s[j]);
        }
        break;
      case Term::JointVel:
        for (std::size_t j = 0; j < joints_.size(); ++j) {
          put(state.joints.velocity[joints_[j]], s[j]);
        }
        break;
      case Term::LastAction:
        for (std::size_t j = 0; j < joints_.size(); ++j) {put(action_[j], s[j]);}
        break;
      case Term::GaitPhase: {
          const double a = 2.0 * M_PI * elapsed_ / phase_period_;
          put(std::sin(a), s[0]);
          put(std::cos(a), s[1]);
          break;
        }
      case Term::ExternalJoints:   // 0..1 per joint: driven from outside (previous cycle)
        for (std::size_t j = 0; j < joints_.size(); ++j) {
          const auto r = joints_[j];
          put(r < state.external_weight.size() ? state.external_weight[r] : 0.0, s[j]);
        }
        break;
    }
  }
}

void PolicyController::infer()
{
  std::copy(observation_.begin(), observation_.end(), policy_->input());
  policy_->run();
  const float * out = policy_->output();
  const auto clip = static_cast<float>(clip_actions_);
  for (std::size_t j = 0; j < joints_.size(); ++j) {
    action_[j] = std::isfinite(out[j]) ? std::clamp(out[j], -clip, clip) : 0.0f;
    target_q_[joints_[j]] = default_q_[j] + action_scale_[j] * action_[j];
  }
  model().clamp_to_limits(target_q_);
  ++inferences_;
}

bool PolicyController::update(
  const gaitos::RobotState & state, const gaitos::ControlReference & reference, double dt,
  gaitos::JointCommand & command)
{
  elapsed_ += dt;
  since_inference_ += dt;
  // Decimation: a new action every period_, held in between (first one right away)
  if (!have_action_ || since_inference_ >= period_ - 1e-9) {
    build_observation(state, reference);
    try {
      infer();
    } catch (const std::exception & e) {
      logger().error() << "Policy inference failed: " << e.what();
      return false;
    }
    since_inference_ = have_action_ ? std::fmod(since_inference_, period_) : 0.0;
    have_action_ = true;
  }

  const double alpha = blend_time_ > 0.0 ? std::clamp(elapsed_ / blend_time_, 0.0, 1.0) : 1.0;
  for (std::size_t i = 0; i < command.position.size(); ++i) {
    const double from = i < start_q_.size() ? start_q_[i] : target_q_[i];
    command.position[i] = from + alpha * (target_q_[i] - from);
  }
  std::fill(command.velocity.begin(), command.velocity.end(), 0.0);
  std::fill(command.effort.begin(), command.effort.end(), 0.0);
  command.kp = gains_.kp;
  command.kd = gains_.kd;
  return true;
}

}  // namespace gaitos_policy

PLUGINLIB_EXPORT_CLASS(gaitos_policy::PolicyController, gaitos::ControllerBase)
