#include <Accelerate/Accelerate.h>
#include <arm_neon.h>

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include "mlx/allocator.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/backend/metal/device.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

namespace mx = mlx::core;
namespace nb = nanobind;

namespace {

using Tile = std::array<int, 6>;

void widen(const uint16_t* src, float* dst, size_t count) {
  for (size_t i = 0; i < count; i += 8) {
    uint16x8_t x = vld1q_u16(src + i);
    vst1q_f32(dst + i, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(x), 16)));
    vst1q_f32(dst + i + 4, vreinterpretq_f32_u32(vshll_high_n_u16(x, 16)));
  }
}

void round_bf16(const float* src, uint16_t* dst, size_t count) {
  for (size_t i = 0; i < count; i += 4) {
    uint32x4_t x = vreinterpretq_u32_f32(vld1q_f32(src + i));
    uint32x4_t nan = vcgtq_u32(vandq_u32(x, vdupq_n_u32(0x7fffffff)), vdupq_n_u32(0x7f800000));
    uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7fff), vandq_u32(vshrq_n_u32(x, 16), vdupq_n_u32(1)));
    uint16x4_t rounded = vshrn_n_u32(vaddq_u32(x, bias), 16);
    vst1_u16(dst + i, vbsl_u16(vmovn_u32(nan), vdup_n_u16(0x7fc0), rounded));
  }
}

struct Workspace {
  using Owner = std::weak_ptr<mx::array::Data>;
  using Slices = std::map<std::pair<int64_t, size_t>, std::vector<float>>;

  std::map<Owner, Slices, std::owner_less<Owner>> weights;
  std::map<std::tuple<bool, int, int, int, int>, int> boundaries;
  std::vector<float> input;
  std::vector<float> output;
  NS::SharedPtr<MTL::CommandQueue> queue;
  size_t weight_elements = 0;

  const float* fp32_weight(const mx::array& w) {
    // Array ownership and byte offset distinguish views and prevent a reused
    // allocator address from selecting a previous optimizer step's weight.
    Owner owner(w.data_shared_ptr());
    auto span = std::pair(w.offset(), w.size());
    auto found = weights.find(owner);
    if (found != weights.end()) {
      auto slice = found->second.find(span);
      if (slice != found->second.end()) {
        return slice->second.data();
      }
    }
    for (auto it = weights.begin(); it != weights.end();) {
      if (it->first.expired()) {
        for (const auto& entry : it->second) weight_elements -= entry.second.size();
        it = weights.erase(it);
      } else {
        ++it;
      }
    }
    // Bound retained fp32 copies on a long-lived worker even if other models
    // or validation weights remain alive.
    constexpr size_t capacity = (size_t(12) << 30) / sizeof(float);
    if (weight_elements + w.size() > capacity) {
      weights.clear();
      weight_elements = 0;
    }
    auto& data = weights[owner][span];
    data.resize(w.size());
    widen(w.data<uint16_t>(), data.data(), w.size());
    weight_elements += w.size();
    return data.data();
  }
};

class RowSplit : public mx::UnaryPrimitive {
 public:
  RowSplit(mx::Stream stream, bool transpose, Tile tile, std::string name, std::string source)
      : mx::UnaryPrimitive(stream), transpose_(transpose), tile_(tile),
        name_(std::move(name)), source_(std::move(source)) {}

  const char* name() const override { return "MFluxRowSplit"; }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs) override {
    return {shape(inputs[0], inputs[1], transpose_)};
  }

  static mx::Shape shape(const mx::array& a, const mx::array& w, bool transpose) {
    return {a.shape(0), w.shape(transpose ? 0 : 1)};
  }

  bool is_equivalent(const mx::Primitive& other) const override {
    auto rhs = dynamic_cast<const RowSplit*>(&other);
    return rhs && name_ == rhs->name_;
  }

  void eval_cpu(const std::vector<mx::array>& inputs, mx::array& out) override {
    out.set_data(mx::allocator::malloc(out.nbytes()));
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto& device = mx::metal::device(mx::Device::gpu);
    auto library = device.get_library(name_, [this] { return source_; });
    auto kernel = NS::RetainPtr(device.get_kernel(name_, library));
    // MLX inserts producer and consumer fences around this callback. The
    // separate Metal queue lets us commit work without replacing the command
    // buffer that MLX still owns and decorates in its GPU eval callback.
    mx::cpu::get_command_encoder(stream()).dispatch(
        [a = inputs[0], w = inputs[1], out, transpose = transpose_, tile = tile_, kernel = std::move(kernel)]() mutable {
          execute(a, w, out, transpose, tile, kernel.get());
        });
  }

  void eval_gpu(const std::vector<mx::array>&, mx::array&) override {
    throw std::runtime_error("MFluxRowSplit requires a host callback");
  }

 private:
  static void execute(const mx::array& a, const mx::array& w, mx::array& out, bool transpose,
                      Tile tile, MTL::ComputePipelineState* kernel) {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto [bm, bn, bk, wm, wn, swz] = tile;
    const int m = a.shape(0), k = a.shape(1), n = out.shape(1);
    thread_local Workspace work;
    if (!work.queue) {
      auto& device = mx::metal::device(mx::Device::gpu);
      work.queue = NS::TransferPtr(device.mtl_device()->newCommandQueue());
    }
    // The Phase 0 optimum was 12%. Limit adaptation to the tested band and
    // tile-aligned boundaries. Each completed projection moves by one tile.
    const int min_gpu = std::max(bm, (m * 84 / 100 / bm) * bm);
    const int max_gpu = std::max(min_gpu, (m * 92 / 100 / bm) * bm);
    auto [where, inserted] = work.boundaries.try_emplace(
        {transpose, m, k, n, bm}, std::clamp((m * 88 / 100 / bm) * bm, min_gpu, max_gpu));
    const int gpu_rows = where->second;
    const int cpu_rows = m - gpu_rows;
    work.input.resize(size_t(cpu_rows) * k);
    work.output.resize(size_t(cpu_rows) * n);
    int dims[]{gpu_rows, n, k};
    auto* command = work.queue->commandBuffer();
    auto* encoder = command->computeCommandEncoder();
    encoder->setComputePipelineState(kernel);
    encoder->setBuffer(static_cast<MTL::Buffer*>(a.buffer().ptr()), a.offset(), 0);
    encoder->setBuffer(static_cast<MTL::Buffer*>(w.buffer().ptr()), w.offset(), 1);
    encoder->setBytes(dims, sizeof(dims), 2);
    encoder->setBuffer(static_cast<MTL::Buffer*>(out.buffer().ptr()), out.offset(), 3);
    const int tiles_m = gpu_rows / bm;
    encoder->dispatchThreadgroups(
        MTL::Size((n / bn) << swz, (tiles_m + (1 << swz) - 1) >> swz, 1),
        MTL::Size(32, wn, wm));
    encoder->endEncoding();
    command->commit();

    const float* weight = work.fp32_weight(w);
    widen(a.data<uint16_t>() + size_t(gpu_rows) * k, work.input.data(), work.input.size());
    cblas_sgemm(CblasRowMajor, CblasNoTrans, transpose ? CblasTrans : CblasNoTrans,
                cpu_rows, n, k, 1.0f, work.input.data(), k, weight, transpose ? k : n,
                0.0f, work.output.data(), n);
    round_bf16(work.output.data(), out.data<uint16_t>() + size_t(gpu_rows) * n, work.output.size());

    const bool cpu_last = command->status() == MTL::CommandBufferStatusCompleted;
    command->waitUntilCompleted();
    if (command->status() != MTL::CommandBufferStatusCompleted) {
      throw std::runtime_error("Metal execution failed in MFluxRowSplit");
    }
    where->second = std::clamp(gpu_rows + (cpu_last ? bm : -bm), min_gpu, max_gpu);
  }

  bool transpose_;
  Tile tile_;
  std::string name_;
  std::string source_;
};

mx::array run(const mx::array& a, const mx::array& w, bool transpose, Tile tile,
              const std::string& name, const std::string& source) {
  if (a.ndim() != 2 || w.ndim() != 2 || a.dtype() != mx::bfloat16 || w.dtype() != mx::bfloat16 ||
      a.shape(1) != w.shape(transpose ? 1 : 0) || a.shape(0) <= tile[0] ||
      a.shape(1) % tile[2] || w.shape(transpose ? 0 : 1) % tile[1] ||
      a.shape(1) % 8 || w.shape(transpose ? 0 : 1) % 4) {
    throw std::invalid_argument("Invalid bf16 matrix shape for MFluxRowSplit");
  }
  const auto host = mx::default_stream(mx::Device::cpu);
  const auto gpu = mx::default_stream(mx::Device::gpu);
  return mx::array(RowSplit::shape(a, w, transpose), a.dtype(),
                   std::make_shared<RowSplit>(host, transpose, tile, name, source),
                   {mx::contiguous(a, false, gpu), mx::contiguous(w, false, gpu)});
}

}  // namespace

NB_MODULE(_mflux_row_split, module) {
  module.def("run", &run);
}
