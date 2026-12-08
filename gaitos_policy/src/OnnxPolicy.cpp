//  Copyright 2026 Juan S. Cely G.
//  Licensed under the Apache License, Version 2.0 (see LICENSE)

#include "gaitos_policy/OnnxPolicy.hpp"

#include <onnxruntime_cxx_api.h>

#include <stdexcept>
#include <vector>

namespace gaitos_policy
{

namespace
{
Ort::Env & env()
{
  // One environment per process, shared by every policy
  static Ort::Env e(ORT_LOGGING_LEVEL_WARNING, "gaitos_policy");
  return e;
}

/// Size of a [1, N] or [N] float tensor; throws for anything else
std::size_t flat_size(const Ort::TypeInfo & info, const std::string & what)
{
  if (info.GetONNXType() != ONNX_TYPE_TENSOR) {
    throw std::runtime_error(what + " is not a tensor");
  }
  const auto t = info.GetTensorTypeAndShapeInfo();
  if (t.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    throw std::runtime_error(what + " is not float32");
  }
  auto shape = t.GetShape();
  if (shape.size() == 2 && (shape[0] == 1 || shape[0] == -1)) {
    shape.erase(shape.begin());   // batch of one
  }
  if (shape.size() != 1 || shape[0] <= 0) {
    std::string s;
    for (auto d : t.GetShape()) {
      s += (s.empty() ? "" : ", ") + std::to_string(d);
    }
    throw std::runtime_error(what + " has shape [" + s + "]; expected [1, N] or [N]");
  }
  return static_cast<std::size_t>(shape[0]);
}
}  // namespace

struct OnnxPolicy::Impl
{
  Ort::Session session{nullptr};
  std::string input_name;
  std::string output_name;
  std::vector<float> input;
  std::vector<float> output;
  Ort::Value input_tensor{nullptr};
  Ort::Value output_tensor{nullptr};
};

OnnxPolicy::OnnxPolicy(const std::string & path)
: impl_(std::make_unique<Impl>())
{
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(1);
  options.SetInterOpNumThreads(1);
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  try {
    impl_->session = Ort::Session(env(), path.c_str(), options);
  } catch (const Ort::Exception & e) {
    throw std::runtime_error("cannot load policy " + path + ": " + e.what());
  }
  auto & s = impl_->session;
  if (s.GetInputCount() != 1 || s.GetOutputCount() != 1) {
    throw std::runtime_error(
            path + ": " + std::to_string(s.GetInputCount()) + " inputs and " +
            std::to_string(s.GetOutputCount()) + " outputs; expected one of each");
  }
  Ort::AllocatorWithDefaultOptions allocator;
  impl_->input_name = s.GetInputNameAllocated(0, allocator).get();
  impl_->output_name = s.GetOutputNameAllocated(0, allocator).get();
  const auto n = flat_size(s.GetInputTypeInfo(0), path + " input " + impl_->input_name);
  const auto m = flat_size(s.GetOutputTypeInfo(0), path + " output " + impl_->output_name);
  impl_->input.assign(n, 0.0f);
  impl_->output.assign(m, 0.0f);

  // Tensors over the buffers, bound once
  const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const std::vector<int64_t> in_shape{1, static_cast<int64_t>(n)};
  const std::vector<int64_t> out_shape{1, static_cast<int64_t>(m)};
  impl_->input_tensor = Ort::Value::CreateTensor<float>(
    memory, impl_->input.data(), n, in_shape.data(), in_shape.size());
  impl_->output_tensor = Ort::Value::CreateTensor<float>(
    memory, impl_->output.data(), m, out_shape.data(), out_shape.size());
}

OnnxPolicy::~OnnxPolicy() = default;

std::size_t OnnxPolicy::input_size() const {return impl_->input.size();}
std::size_t OnnxPolicy::output_size() const {return impl_->output.size();}
const std::string & OnnxPolicy::input_name() const {return impl_->input_name;}
const std::string & OnnxPolicy::output_name() const {return impl_->output_name;}
float * OnnxPolicy::input() {return impl_->input.data();}
const float * OnnxPolicy::output() const {return impl_->output.data();}

void OnnxPolicy::run()
{
  const char * in_names[] = {impl_->input_name.c_str()};
  const char * out_names[] = {impl_->output_name.c_str()};
  impl_->session.Run(
    Ort::RunOptions{nullptr}, in_names, &impl_->input_tensor, 1, out_names, &impl_->output_tensor, 1);
}

}  // namespace gaitos_policy
