// Eager Metal implementation of the single-track FP32 AdamW + EMA update.
// Use only on the default GPU stream with MLX-owned optimizer state.
#include <array>
#include <cstdint>
#include <memory>
#include <utility>
#include <atomic>
#include <stdexcept>
#include <string>
#include <vector>
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>
#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"
#include "mlx/version.h"
namespace mx = mlx::core;
namespace {
std::atomic<uint64_t> total_bytes = 0, reused_bytes = 0, calls = 0, whole = 0;
using Coefs = std::array<float, 8>;
// All five siblings hold their input descriptors, so check ownership at
// the final private single-use edge, before make_arrays fans it out.
using Flags = std::array<std::atomic<bool>, 4>;
class PrivateInput final : public mx::UnaryPrimitive {
  std::shared_ptr<Flags> bits;
  int j;

 public:
  PrivateInput(mx::Stream s, std::shared_ptr<Flags> flags, int index)
      : mx::UnaryPrimitive(s), bits(flags), j(index) {}
  const char* name() const override { return "AdamPrivateInput"; }
  void eval_cpu(const std::vector<mx::array>&, mx::array&) override { throw std::runtime_error("GPU only"); }
  void eval_gpu(const std::vector<mx::array>& xs, mx::array& y) override {
    const auto& x = xs[0];
    (*bits)[j] = x.is_donatable() && x.flags().row_contiguous && x.data_size() == x.size() && x.offset() == 0;
    y.copy_shared_buffer(x);
  }
};
class Adam final : public mx::Primitive {
  std::shared_ptr<Flags> bits;
  Coefs c;
  bool small;
  mx::Dtype model;

 public:
  Adam(mx::Stream s, Coefs cs, bool short_ema, mx::Dtype dtype, std::shared_ptr<Flags> flags)
      : mx::Primitive(s), bits(flags), c(cs), small(short_ema), model(dtype) {}
  const char* name() const override { return "MFluxAdamW"; }
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("MFluxAdamW requires Apple GPU");
  }
  void eval_gpu(const std::vector<mx::array>& in, std::vector<mx::array>& out) override {
    // The four maps are independent. Only a single owner may donate a buffer.
    for (const auto& a : in)
      if (!a.flags().row_contiguous) throw std::invalid_argument("Operands must be contiguous");
    // Recheck for data aliases after creating the five output descriptors.
    int mask = 0;
    for (int j = 0; j < 4; j++) {
      auto& x = in[j];
      total_bytes += x.nbytes();
      if ((*bits)[j] && x.data_shared_ptr().use_count() == 1) {
        mask |= 1 << j;
        reused_bytes += x.nbytes();
        out[j].copy_shared_buffer(x);
      } else {
        out[j].set_data(mx::allocator::malloc(out[j].nbytes()));
      }
    }
    calls++;
    if (mask == 15) whole++;
    out[4].set_data(mx::allocator::malloc(out[4].nbytes()));
    bool bf = model == mx::bfloat16;
    std::string id = "mflux_adamw_v1_" + std::to_string(mask) + (bf ? "b" : "f") + (small ? "s" : "l");
    auto& d = mx::metal::device(device());
    // A donated buffer appears only once in the shader arguments. All
    // four original elements are read before the first store to any output.
    auto lib = d.get_library(id, [&]() {
      std::string src =
          "#include <metal_stdlib>\nusing namespace metal;\n#pragma clang fp contract(off)\nkernel void " +
          id + "(";
      std::string reads;
      for (int j = 0; j < 4; j++) {
        auto n = std::to_string(j);
        auto reused = mask & (1 << j);
        if (!reused) src += "device const float* x" + n + " [[buffer(" + n + ")]],";
        src += "device float* y" + n + " [[buffer(" + std::to_string(4 + j) + ")]],";
        reads += "float a" + n + "=" + (reused ? "y" : "x") + n + "[i];\n";
      }
      src += "device const float *g [[buffer(8)]], device const float* scale [[buffer(9)]],";
      src += "constant float* c [[buffer(10)]], device " + std::string(bf ? "bfloat" : "float") +
             " *w [[buffer(11)]],uint i [[thread_position_in_grid]]){\n";
      src += reads;
      // Preserve fused_adamw.adam_scalars, torch.lerp and the order
      // of operations in the precise Metal kernel.
      src += R"METAL(
        const float h=g[i]*scale[0];
        float p=a0*c[0];
        const float m=metal::fma(c[1],h-a1,a1);
        const float v=a2*c[2]+(c[3]*h)*h;
        const float denom=metal::precise::divide(metal::precise::sqrt(v),c[4])+c[5];
        p+=metal::precise::divide(c[6]*m,denom);
        y0[i]=p; y1[i]=m; y2[i]=v;
      )METAL";
      src += small ? "y3[i]=metal::fma(c[7],p-a3,a3);" : "y3[i]=metal::fma(c[7],p-a3,p);";
      src += bf ? "w[i]=bfloat(p);}" : "w[i]=p;}";
      return src;
    });
    auto& enc = mx::metal::get_command_encoder(stream());
    enc.set_compute_pipeline_state(d.get_kernel(id, lib));
    for (int j = 0; j < 4; j++) {
      if (!(mask & (1 << j))) enc.set_input_array(in[j], j);
      enc.set_output_array(out[j], 4 + j);
    }
    enc.set_input_array(in[4], 8);
    enc.set_input_array(in[5], 9);
    enc.set_bytes(c, 10);
    enc.set_output_array(out[4], 11);
    enc.dispatch_threads(MTL::Size(in[0].size(), 1, 1), MTL::Size(256, 1, 1));
  }
};
std::vector<mx::array> update(const std::vector<mx::array>& a, Coefs c, bool small, bool bf) {
  if (a.size() != 6 || !a[0].size() || a[0].size() > UINT32_MAX || a[5].size() != 1)
    throw std::invalid_argument("Expected 5 FP32 tensors and a scalar");
  auto gpu = mx::default_stream(mx::Device::gpu);
  std::vector<mx::array> inputs;
  for (int j = 0; j < 6; j++) {
    if (a[j].is_tracer()) throw std::invalid_argument("AdamW requires eager optimizer operands");
    if (a[j].dtype() != mx::float32 || (j < 5 && a[j].shape() != a[0].shape()))
      throw std::invalid_argument("Bad optimizer operand");
    if (a[j].is_available() && a[j].flags().row_contiguous)
      inputs.push_back(a[j]);
    else
      inputs.push_back(mx::contiguous(a[j], false, gpu));
  }
  auto bits = std::make_shared<Flags>();
  for (int j = 0; j < 4; j++) {
    inputs[j] =
        mx::array(a[j].shape(), a[j].dtype(), std::make_shared<PrivateInput>(gpu, bits, j), {inputs[j]});
  }
  std::vector<mx::Dtype> dtype(5, mx::float32);
  if (bf) dtype.back() = mx::bfloat16;
  return mx::array::make_arrays(std::vector<mx::Shape>(5, a[0].shape()), dtype,
                                std::make_shared<Adam>(gpu, c, small, dtype.back(), bits), inputs);
}
}  // namespace
NB_MODULE(_mflux_adamw, m) {
  if (std::string(mx::version()) != "0.32.5") throw std::runtime_error("Rebuild against MLX 0.32.5");
  m.def("update", &update);
  // Monotonic process counters for verification, independent of the model.
  // Calls, all four buffers reused, bytes reused, eligible state bytes.
  m.def("stats", []() {
    return std::array<uint64_t, 4>{calls.load(), whole.load(), reused_bytes.load(), total_bytes.load()};
  });
}
