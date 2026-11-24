#include "device_projection_validation.hpp"
#include "cached_chunk_session_internal.hpp"
#include "device_finite.hpp"
#include "serial_gemv_internal.hpp"
#include "session_projection_io.hpp"
#include <algorithm>

namespace harpq::native_runtime {
namespace {
using detail::Check;

// Any error after enqueue still has to join the packet stream, even if its
// lease is held by a cache slot which outlives this activation workspace.
class ConsumerJoin final {
 public:
  explicit ConsumerJoin(cudaStream_t s) : stream_(s) {}
  void Wait() { Check(cudaStreamSynchronize(stream_)); done_ = true; }
  ~ConsumerJoin() { if (!done_ && cudaStreamSynchronize(stream_) != cudaSuccess) std::abort(); }
 private:
  cudaStream_t stream_;
  bool done_ = false;
};

class DeviceIo final : public detail::SessionProjectionIo {
 public:
  DeviceIo(ProgressiveGemvIoDeviceView io, std::size_t target, int device, cudaStream_t caller)
      : io_(io), target_(target), device_(device), caller_(caller) {}
  void ValidateInput(const MatrixGeometry& g) const override {
    // Execute already checked the requested prefix against the actual matrix stage count.
    detail::ValidateProjectionView(io_, g.original_rows, g.original_columns, target_,
                                   kMaximumStageCount, device_, caller_);
  }
  void Initialize(std::size_t rows, std::size_t, WeightCacheMemory& memory, ChunkedGemvResult&) override {
    void* p = nullptr;
    Check(cudaMalloc(&p, sizeof(std::uint32_t)));
    flag_ = static_cast<std::uint32_t*>(p);
    caller_pending_ = true;
    QueueFinite(io_.input, io_.input_count, io_.bias, io_.bias_count, caller_);
    JoinCaller();
    if (status_ != 0) throw detail::NonfiniteProjectionInput();

    first_.emplace(rows); second_.emplace(rows); scratch_.emplace(128);
    Check(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
    committed_ = first_->data; candidate_ = second_->data;
    result.device_workspace_bytes = (2*rows+128)*sizeof(float)+sizeof(*flag_);
    result.host_status_bytes = sizeof(status_);
    result.caller_input_bytes = io_.input_count*sizeof(float);
    result.caller_bias_bytes = io_.bias_count*sizeof(float);
    result.caller_output_bytes = rows*sizeof(float);
    memory.device_vector_bytes = std::max(memory.device_vector_bytes, result.device_workspace_bytes);
    caller_pending_ = true;
    if (io_.bias) Copy(committed_, io_.bias, caller_);
    else Check(cudaMemsetAsync(committed_, 0, result.caller_output_bytes, caller_));
  }
  void SeedStage() override {
    caller_pending_ = true;
    Copy(candidate_, committed_, caller_);
    Check(cudaEventRecord(ready_, caller_));
  }
  void ComputeChunk(const ContainerChunk& chunk, const ProgressiveGemvDeviceView& weights,
                    cudaStream_t stream) override {
    ConsumerJoin consumer(stream);
    Check(cudaStreamWaitEvent(stream, ready_, 0));
    const auto rows = chunk.geometry.original_rows;
    float* slice = candidate_ + chunk.row_offset;
    ProgressiveGemvIoDeviceView partial{io_.input + chunk.column_offset, chunk.geometry.original_columns,
                                        slice, rows, scratch_->data, rows};
    Check(LaunchProgressiveGemv(partial, weights, 1, stream));
    Check(cudaMemcpyAsync(slice, scratch_->data, rows*sizeof(float), cudaMemcpyDeviceToDevice, stream));
    QueueFinite(scratch_->data, rows, nullptr, 0, stream);
    consumer.Wait();
    if (status_ != 0) throw std::runtime_error("nonfinite session arithmetic");
  }
  void CommitStage() noexcept override { std::swap(committed_, candidate_); }
  void ReadHostResult(ChunkedGemvResult&) override {}
  void PublishDeviceResult() override {
    caller_pending_ = true;
    Copy(io_.output, committed_, caller_);
    JoinCaller();
  }
  void ReleaseWorkspace() noexcept override {
    if (caller_pending_ && cudaStreamSynchronize(caller_) != cudaSuccess) std::abort();
    caller_pending_ = false;
    if (ready_ && cudaEventDestroy(ready_) != cudaSuccess) std::abort();
    ready_ = nullptr;
    scratch_.reset(); second_.reset(); first_.reset();
    if (flag_ && cudaFree(flag_) != cudaSuccess) std::abort();
    flag_ = nullptr;
  }
  DeviceProjectionResult result;
 private:
  void JoinCaller() { Check(cudaStreamSynchronize(caller_)); caller_pending_ = false; }
  void Copy(float* dst, const float* src, cudaStream_t s) {
    Check(cudaMemcpyAsync(dst, src, result.caller_output_bytes, cudaMemcpyDeviceToDevice, s));
  }
  void QueueFinite(const float* x, std::size_t nx, const float* bias, std::size_t nb, cudaStream_t s) {
    Check(detail::LaunchFiniteCheck(x, nx, bias, nb, flag_, s));
    Check(cudaMemcpyAsync(&status_, flag_, sizeof(status_), cudaMemcpyDeviceToHost, s));
    result.status_d2h_bytes += sizeof(status_);
  }
  ProgressiveGemvIoDeviceView io_;
  std::size_t target_;
  int device_;
  cudaStream_t caller_;
  std::optional<detail::DeviceFloats> first_, second_, scratch_;
  float *committed_ = nullptr, *candidate_ = nullptr;
  std::uint32_t *flag_ = nullptr, status_ = 0;
  cudaEvent_t ready_ = nullptr;
  bool caller_pending_ = false;
};
}

class DeviceProjectionAccess final {
 public:
  static DeviceProjectionResult Run(CachedChunkSession& session, const std::string& id,
      const ProgressiveGemvIoDeviceView& io, std::size_t prefix, cudaStream_t stream) {
    auto& state = *session.impl_;
    state.CheckAccess();
    CUcontext current{};
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != state.creation_context)
      throw std::invalid_argument("device projection requires the session creation context");
    DeviceIo projection(io, prefix, state.device, stream);
    const auto computed = state.Execute(id, prefix, projection);
    projection.result.effective_prefix = computed.computation.effective_prefix;
    projection.result.stop = computed.computation.stop;
    projection.result.counters = computed.counters;
    projection.result.memory = computed.memory;
    return projection.result;
  }
};
DeviceProjectionResult RunDeviceProjection(CachedChunkSession& session, const std::string& id,
    const ProgressiveGemvIoDeviceView& io, std::size_t prefix, cudaStream_t caller_stream) {
  return DeviceProjectionAccess::Run(session, id, io, prefix, caller_stream);
}
}  // namespace harpq::native_runtime
