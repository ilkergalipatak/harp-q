#include "harpq/cuda_direct_packet_io.hpp"
#include "harpq/native/stage_codec.hpp"
#include "cache_diagnostics_internal.hpp"
#include "extent_auth_worker.hpp"
#include <algorithm>

#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace harpq::native_runtime {
namespace {
using Clock = std::chrono::steady_clock;
thread_local std::uint32_t pool_fault_mask = 0;
thread_local std::size_t pool_fault_after = 0;
bool PoolFault(std::uint32_t bit) noexcept {
  if ((pool_fault_mask & bit) == 0) { return false; }
  if (pool_fault_after > 0) { --pool_fault_after; return false; }
  pool_fault_mask &= ~bit;
  return true;
}

void CheckCuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

class DeviceScope final {
 public:
  explicit DeviceScope(int device) {
    CheckCuda(cudaGetDevice(&previous_), "get CUDA device");
    if (previous_ != device) {
      CheckCuda(cudaSetDevice(device), "select packet CUDA device");
      changed_ = true;
    }
  }
  ~DeviceScope() {
    if (changed_ && cudaSetDevice(previous_) != cudaSuccess) {
      std::abort();
    }
  }
 private:
  int previous_ = 0;
  bool changed_ = false;
};

class DeviceAllocation final {
 public:
  DeviceAllocation(int device, std::size_t bytes, bool pooled = false) : device_(device), pooled_(pooled) {
    DeviceScope scope(device_);
    // The control path allocates per packet; pooled slots allocate only at construction.
    CheckCuda(pooled_ && PoolFault(1) ? cudaErrorMemoryAllocation : cudaMalloc(&data_, bytes),
              "allocate packet destination");
  }
  ~DeviceAllocation() noexcept {
    try {
      DeviceScope scope(device_);
      if ((pooled_ && PoolFault(32)) || cudaFree(data_) != cudaSuccess) {
        std::abort();
      }
    } catch (...) {
      std::abort();
    }
  }
  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;
  void* data() const noexcept { return data_; }
 private:
  int device_;
  bool pooled_;
  void* data_ = nullptr;
};

double Microseconds(Clock::time_point begin, Clock::time_point end) noexcept {
  return std::chrono::duration<double, std::micro>(end - begin).count();
}
}  // namespace

namespace detail {
class CudaPacketDevicePoolControl final {
 public:
  struct Slot final {
    Slot(int device, std::size_t bytes) : device(device), allocation(device, bytes, true) {
      DeviceScope scope(device);
      CheckCuda(PoolFault(2) ? cudaErrorUnknown : cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                "create consumer stream");
    }
    ~Slot() noexcept {
      try {
        DeviceScope scope(device);
        if (PoolFault(16) || cudaStreamDestroy(stream) != cudaSuccess) { std::abort(); }
      } catch (...) { std::abort(); }
    }
    int device;
    DeviceAllocation allocation;
    cudaStream_t stream = nullptr;
    bool occupied = false;
  };
  CudaPacketDevicePoolControl(std::size_t count, std::size_t capacity) : capacity(capacity) {
    if (count == 0 || capacity == 0 || count > std::numeric_limits<std::size_t>::max() / capacity) {
      throw std::invalid_argument("invalid device pool geometry");
    }
    CheckCuda(cudaGetDevice(&device), "get pool CUDA device");
    slots.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
      slots.push_back(std::make_unique<Slot>(device, capacity));
    }
  }
  int device = -1;
  std::size_t capacity;
  std::vector<std::unique_ptr<Slot>> slots;
};

// Only transfer state owns this lease. Its following H2D member is destroyed
// first; then Release drains consumers before making the destination available.
class DeviceLease final {
 public:
  DeviceLease() noexcept = default;
  DeviceLease(std::shared_ptr<CudaPacketDevicePoolControl> owner, std::size_t slot) noexcept
      : owner_(std::move(owner)), slot_(slot) { owner_->slots[slot_]->occupied = true; }
  ~DeviceLease() { Release(); }
  DeviceLease(const DeviceLease&) = delete;
  DeviceLease& operator=(const DeviceLease&) = delete;
  DeviceLease(DeviceLease&& other) noexcept : owner_(std::move(other.owner_)), slot_(other.slot_) {}
  DeviceLease& operator=(DeviceLease&&) = delete;
  bool valid() const noexcept { return static_cast<bool>(owner_); }
  void* data() const noexcept { return owner_->slots[slot_]->allocation.data(); }
  cudaStream_t stream() const noexcept { return owner_->slots[slot_]->stream; }
 private:
  void Release() noexcept {
    if (!owner_) { return; }
    try {
      DeviceScope scope(owner_->device);
      if (PoolFault(8) || cudaStreamSynchronize(stream()) != cudaSuccess) { std::abort(); }
      owner_->slots[slot_]->occupied = false;
    } catch (...) { std::abort(); }
    owner_.reset();
  }
  std::shared_ptr<CudaPacketDevicePoolControl> owner_;
  std::size_t slot_ = 0;
};

class CudaPacketTransferState final {
 public:
  CudaPacketTransferState(CudaReadySlotLease& ready, const DirectPacketReadStats& stats,
                          Clock::time_point submitted_at, Clock::time_point ready_at)
      : observation_{ready.view().packet_id, stats.logical_bytes, stats.file_bytes_returned,
                     0, Microseconds(submitted_at, ready_at), 0},
        submitted_at_(submitted_at),
        destination_(std::in_place, ready.device_ordinal(), stats.logical_bytes) {
    h2d_started_at_ = Clock::now();
    in_flight_ = std::move(ready).EnqueueH2d(data(), stats.logical_bytes);
  }
  CudaPacketTransferState(CudaReadySlotLease& ready, const DirectPacketReadStats& stats,
                         Clock::time_point submitted_at, Clock::time_point ready_at, DeviceLease lease)
      : observation_{ready.view().packet_id, stats.logical_bytes, stats.file_bytes_returned,
                     0, Microseconds(submitted_at, ready_at), 0,
                     "direct-h2d-pooled/host-observed-v1"},
        submitted_at_(submitted_at), pooled_(std::move(lease)) {
    h2d_started_at_ = Clock::now();
    in_flight_ = std::move(ready).EnqueueH2d(data(), stats.logical_bytes);
  }
  CudaPacketTransferState(CudaReadySlotLease& ready, DeviceLease lease)
      : observation_{ready.view().packet_id, ready.view().logical_bytes, 0, 0, 0, 0,
                     "ram-h2d-pooled/host-observed-v1"},
        submitted_at_(Clock::now()), pooled_(std::move(lease)) {
    h2d_started_at_ = Clock::now();
    in_flight_ = std::move(ready).EnqueueH2d(data(), observation_.logical_bytes);
  }
  void* data() const noexcept { return pooled_.valid() ? pooled_.data() : destination_->data(); }
  cudaStream_t ConsumerStream() {
    if (!pooled_.valid() || status_ == CompletionState::kFailed) {
      throw std::logic_error("consumer stream requires a valid pooled transfer");
    }
    if (!consumer_ordered_ && status_ == CompletionState::kPending) {
      CheckCuda(PoolFault(4) ? cudaErrorInvalidResourceHandle : in_flight_.MakeStreamWait(pooled_.stream()),
                "order pooled consumer");
    }
    consumer_ordered_ = true;
    return pooled_.stream();
  }

  CompletionState Complete(bool wait) noexcept {
    if (status_ != CompletionState::kPending) {
      return status_;
    }
    status_ = wait ? in_flight_.WaitAndRecycle() : in_flight_.PollAndRecycle();
    if (status_ == CompletionState::kComplete) {
      const auto completed_at = Clock::now();
      observation_.critical_path_us = Microseconds(submitted_at_, completed_at);
      observation_.h2d_service_us = Microseconds(h2d_started_at_, completed_at);
    }
    return status_;
  }

  PacketServiceObservation observation_;
  Clock::time_point submitted_at_;
  Clock::time_point h2d_started_at_{};
  // in_flight_ is destroyed first and proves DMA completion before cudaFree.
  std::optional<DeviceAllocation> destination_;
  DeviceLease pooled_;
  CudaInFlightSlotLease in_flight_;
  CompletionState status_ = CompletionState::kPending;
  bool consumer_ordered_ = false;
};
}  // namespace detail

CudaPacketDevicePool::CudaPacketDevicePool(std::size_t slots, std::size_t capacity)
    : control_(std::make_shared<detail::CudaPacketDevicePoolControl>(slots, capacity)) {}
void CudaPacketDevicePool::InjectFaultsForTest(std::uint32_t mask, std::size_t after) noexcept {
  pool_fault_mask = mask;
  pool_fault_after = after;
}
std::size_t CudaPacketDevicePool::slot_count() const noexcept {
  return control_ ? control_->slots.size() : 0;
}
std::size_t CudaPacketDevicePool::slot_capacity() const noexcept {
  return control_ ? control_->capacity : 0;
}
std::size_t CudaPacketDevicePool::in_use() const noexcept {
  std::size_t count = 0;
  if (control_) { for (const auto& slot : control_->slots) { count += slot->occupied; } }
  return count;
}
int CudaPacketDevicePool::device_ordinal() const noexcept { return control_ ? control_->device : -1; }

CudaPacketTransfer::CudaPacketTransfer() noexcept = default;
CudaPacketTransfer::~CudaPacketTransfer() = default;
CudaPacketTransfer::CudaPacketTransfer(CudaPacketTransfer&&) noexcept = default;
CudaPacketTransfer& CudaPacketTransfer::operator=(CudaPacketTransfer&&) noexcept = default;
CudaPacketTransfer::CudaPacketTransfer(
    std::unique_ptr<detail::CudaPacketTransferState> state) noexcept : state_(std::move(state)) {}

std::optional<CudaPacketTransfer> CudaPacketTransfer::TryEnqueueFromRam(
    CudaReadySlotLease&& ready, CudaPacketDevicePool& pool) {
  const int device = PoolFault(64) ? -1 : pool.device_ordinal();
  if (!pool.control_ || !ready.valid() || device != ready.device_ordinal() ||
      pool.slot_capacity() < ready.view().logical_bytes) {
    throw std::invalid_argument("invalid RAM ready lease or incompatible device pool");
  }
  for (std::size_t index = 0; index < pool.control_->slots.size(); ++index) {
    if (!pool.control_->slots[index]->occupied) {
      detail::DeviceLease lease(pool.control_, index);
      return CudaPacketTransfer(std::make_unique<detail::CudaPacketTransferState>(ready, std::move(lease)));
    }
  }
  return std::nullopt;
}

CompletionState CudaPacketTransfer::Poll() noexcept {
  return state_ ? state_->Complete(false) : CompletionState::kFailed;
}
CompletionState CudaPacketTransfer::Wait() noexcept {
  return state_ ? state_->Complete(true) : CompletionState::kFailed;
}
cudaError_t CudaPacketTransfer::MakeStreamWait(cudaStream_t stream) noexcept {
  return state_ && !state_->pooled_.valid() ? state_->in_flight_.MakeStreamWait(stream)
                                         : cudaErrorInvalidResourceHandle;
}
cudaStream_t CudaPacketTransfer::consumer_stream() {
  if (!state_) { throw std::logic_error("empty packet transfer"); }
  return state_->ConsumerStream();
}
const void* CudaPacketTransfer::device_data() const noexcept {
  return state_ ? state_->data() : nullptr;
}
std::size_t CudaPacketTransfer::size_bytes() const noexcept {
  return state_ ? state_->observation_.logical_bytes : 0;
}
const PacketServiceObservation* CudaPacketTransfer::observation() const noexcept {
  return state_ && state_->status_ == CompletionState::kComplete ? &state_->observation_ : nullptr;
}

CudaDirectReadyPacket::CudaDirectReadyPacket(
    CudaReadySlotLease ready, DirectPacketReadStats stats, Clock::time_point submitted_at) noexcept
    : ready_(std::move(ready)), stats_(stats), submitted_at_(submitted_at), ready_at_(Clock::now()) {}

CudaPacketTransfer CudaDirectReadyPacket::EnqueueH2d() && {
  return CudaPacketTransfer(std::make_unique<detail::CudaPacketTransferState>(
      ready_, stats_, submitted_at_, ready_at_));
}

std::optional<CudaPacketTransfer> CudaDirectReadyPacket::TryEnqueueH2d(CudaPacketDevicePool& pool) && {
  const int device = PoolFault(64) ? -1 : pool.device_ordinal();
  if (!pool.control_ || !ready_.valid() || device != ready_.device_ordinal() ||
      pool.slot_capacity() < stats_.logical_bytes) {
    throw std::invalid_argument("invalid, incompatible or undersized device pool");
  }
  for (std::size_t index = 0; index < pool.control_->slots.size(); ++index) {
    if (!pool.control_->slots[index]->occupied) {
      detail::DeviceLease lease(pool.control_, index);
      return CudaPacketTransfer(std::make_unique<detail::CudaPacketTransferState>(
          ready_, stats_, submitted_at_, ready_at_, std::move(lease)));
    }
  }
  return std::nullopt;
}

CudaDirectPackFile::CudaDirectPackFile(CudaPacketRing& ring, std::string path,
                                       std::uint64_t declared_pack_size, DirectPacketIoConfig config)
    : ring_(ring.control_),
      source_(std::move(path), declared_pack_size, ring_.DirectIoCore(), config) {}

DirectIoCapability CudaDirectPackFile::direct_capability() const noexcept {
  return source_.direct_capability();
}
std::size_t CudaDirectPackFile::in_flight() const noexcept { return source_.in_flight(); }

CudaDirectPacketLoadResult CudaDirectPackFile::Wrap(DirectPacketLoadResult core) {
  CudaDirectPacketLoadResult result;
  result.status = core.status;
  result.operation_id = core.operation_id;
  result.stats = core.stats;
  result.failure = std::move(core.failure);
  if (core.ready) {
    if (!core.submitted_at) {
      throw std::logic_error("direct ready packet has no submission timestamp");
    }
    CudaDirectReadyPacket ready(
        CudaReadySlotLease(ring_.control_, std::move(*core.ready)), core.stats, *core.submitted_at);
    result.ready.emplace(std::move(ready));
  }
  return result;
}
CudaDirectExtent CudaDirectPackFile::ReadExtent(const std::array<const PacketReadRequest*,4>& req,
                                                std::size_t count) {
  return ReadExtent(req,count,nullptr);
}
CudaDirectExtent CudaDirectPackFile::ReadExtent(const std::array<const PacketReadRequest*,4>& req,
                                                std::size_t count,std::unique_ptr<detail::ExtentAuthWorker>* helper) {
  if (count<2 || count>4) throw std::invalid_argument("invalid extent packet count");
  std::array<std::optional<CudaFillingSlotLease>,4> filling;
  std::array<MutablePacketBytes,4> slots{};
  for (std::size_t i=0;i<count;++i) {
    if (!req[i]) throw std::invalid_argument("missing extent descriptor");
    filling[i]=ring_.TryAcquireFilling();
    if (!filling[i]) throw std::logic_error("extent staging slot unavailable");
    slots[i]=filling[i]->bytes();
  }
  const auto start=Clock::now();
  CudaDirectExtent out;
#if HARPQ_ENABLE_CACHE_DIAGNOSTICS
  const auto before_read=diagnostics::ClockNow();
#endif
  out.physical=source_.ReadExtentInto(req,slots,count);
#if HARPQ_ENABLE_CACHE_DIAGNOSTICS
  const auto before_crc=diagnostics::ClockNow();
#endif
  std::size_t left=out.physical;
  out.valid=true;
  bool split=helper && out.physical>=(128u<<10);
  for (std::size_t i=0;i<count;++i) {
    const auto& r=*req[i];
    const auto n=std::min(left,r.physical_bytes);
    left-=n;
    out.logical+=std::min(n,r.logical_bytes);
    if (n!=r.physical_bytes) out.valid=false;
    split=split && r.physical_sha256.has_value();
  }
  if (out.valid) {
    struct Batch {
      const std::array<const PacketReadRequest*,4>& req;
      const std::array<MutablePacketBytes,4>& slots;
      std::size_t count,mid;
      bool Check(std::size_t first,std::size_t end) const {
        for (auto i=first;i<end;++i) {
          const auto& r=*req[i];
          if (Crc32c(slots[i].data,r.logical_bytes)!=r.expected_crc32c ||
              !PhysicalHashMatches(r,slots[i].data,r.physical_bytes)) return false;
        }
        return true;
      }
    } batch{req,slots,count,(count+1)/2};
    if (split) {
      out.parallel_auth=true;
      if (!*helper) *helper=std::make_unique<detail::ExtentAuthWorker>();
      out.valid=(*helper)->Both(&batch,[](void* context,bool second) {
        const auto& b=*static_cast<const Batch*>(context);
        return second ? b.Check(b.mid,b.count) : b.Check(0,b.mid);
      });
    } else {
      out.valid=batch.Check(0,count);
    }
  }
#if HARPQ_ENABLE_CACHE_DIAGNOSTICS
  if (diagnostics::active) diagnostics::active->extent(before_read,before_crc,diagnostics::ClockNow());
#endif
  if (out.valid) for (std::size_t i=0;i<count;++i) {
    const auto& r=*req[i];
    auto ready=std::move(*filling[i]).Publish({r.packet_id,r.logical_bytes,r.physical_bytes,r.expected_crc32c});
    DirectPacketReadStats stats;
    stats.logical_bytes=r.logical_bytes; stats.file_bytes_returned=r.physical_bytes;
    out.packets[i]=CudaDirectReadyPacket(std::move(ready),stats,start);
  }
  return out;
}
CudaDirectPacketLoadResult CudaDirectPackFile::Submit(
    const PacketReadRequest& request, const CancellationToken& cancellation) {
  return Wrap(source_.Submit(request, cancellation));
}
std::optional<CudaDirectPacketLoadResult> CudaDirectPackFile::Poll() {
  auto core = source_.Poll();
  if (!core) {
    return std::nullopt;
  }
  return Wrap(std::move(*core));
}
CudaDirectPacketLoadResult CudaDirectPackFile::Wait() { return Wrap(source_.Wait()); }

}  // namespace harpq::native_runtime
