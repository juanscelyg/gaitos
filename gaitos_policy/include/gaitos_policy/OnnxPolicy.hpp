//  Copyright 2026 Juan S. Cely G.
//  Licensed under the Apache License, Version 2.0 (see LICENSE)

#ifndef GAITOS_POLICY__ONNXPOLICY_HPP_
#define GAITOS_POLICY__ONNXPOLICY_HPP_

#include <cstddef>
#include <memory>
#include <string>

namespace gaitos_policy
{

/**
 * @class OnnxPolicy
 * @brief A feed-forward policy exported to ONNX: one float input [1, N] (or [N]) and one float
 * output [1, M] (or [M]), the usual export of an MLP actor (Isaac Lab, legged_gym, rsl_rl).
 *
 * The input and output tensors are bound to buffers allocated once, in the constructor, and
 * ONNX Runtime runs single threaded, so run() is cheap enough for the gaitos cycle at policy
 * rates (50–100 Hz). ONNX Runtime may still allocate inside Run(): keep the policy rate well
 * below the control rate on a real-time thread. Recurrent policies (hidden state as extra
 * inputs and outputs) are not supported.
 */
class OnnxPolicy
{
public:
  /**
   * @brief Load the model
   * @param path .onnx file
   * @throws std::runtime_error if it cannot be loaded or is not one float input and one float
   * output of fixed size
   */
  explicit OnnxPolicy(const std::string & path);
  ~OnnxPolicy();
  OnnxPolicy(const OnnxPolicy &) = delete;
  OnnxPolicy & operator=(const OnnxPolicy &) = delete;

  std::size_t input_size() const;
  std::size_t output_size() const;
  const std::string & input_name() const;
  const std::string & output_name() const;

  /// Buffer of the observation (input_size() floats), read by run()
  float * input();
  /// Buffer of the action (output_size() floats), written by run()
  const float * output() const;

  /**
   * @brief Evaluate the policy on input() into output()
   * @throws std::runtime_error (Ort::Exception) if ONNX Runtime fails
   */
  void run();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gaitos_policy

#endif  // GAITOS_POLICY__ONNXPOLICY_HPP_
