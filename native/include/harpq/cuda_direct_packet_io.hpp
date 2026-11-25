#ifndef HARPQ_CUDA_DIRECT_PACKET_IO_HPP_
#define HARPQ_CUDA_DIRECT_PACKET_IO_HPP_

#include <chrono>
#include <memory>
#include <optional>
#include <string>

#include "harpq/cuda_packet_ring.hpp"
#include "harpq/native/direct_packet_io.hpp"

namespace harpq::native_runtime {

// Host-observed intervals include polling, CRC, and dispatch delays. They are
// conservative service costs, not CUDA-event bandwidth or overlap measurements.
// The caller assigns globally ordered sequence_id values when exporting these
// fields to Python ServiceObservation; source-scoped operation IDs are not used.
struct PacketServiceObservation {
  static constexpr const char* service_class = "direct-h2d/host-observed-v1";
  std::string packet_id;
  std::size_t logical_bytes = 0;
  std::size_t physical_io_bytes = 0;
  double critical_path_us = 0;
  double io_service_us = 0;
  double h2d_service_us = 0;
  // Export this instance field: allocating and pooled services must not share calibration.
  const char* service_class_id = service_class;
};

namespace detail {
class ExtentAuthWorker;
class CudaPacketTransferState;
class CudaPacketDevicePoolControl;
}

class CudaDirectReadyPacket;
class CudaPacketDevicePoolTestAccess;

// Fixed allocation budget on the current device, owner-thread confined, no fork.
// Slots and owned consumer streams survive facade destruction while transfers exist.
class CudaPacketDevicePool final {
 public:
  CudaPacketDevicePool(std::size_t slots, std::size_t slot_capacity_bytes);
  ~CudaPacketDevicePool() = default;
  CudaPacketDevicePool(const CudaPacketDevicePool&) = delete;
  CudaPacketDevicePool& operator=(const CudaPacketDevicePool&) = delete;
  CudaPacketDevicePool(CudaPacketDevicePool&&) noexcept = default;
  CudaPacketDevicePool& operator=(CudaPacketDevicePool&&) noexcept = default;
  [[nodiscard]] std::size_t slot_count() const noexcept;
  [[nodiscard]] std::size_t slot_capacity() const noexcept;
  [[nodiscard]] std::size_t in_use() const noexcept;
  [[nodiscard]] int device_ordinal() const noexcept;

 private:
  friend class CudaDirectReadyPacket;
  friend class CudaPacketTransfer;
  friend class CudaPacketDevicePoolTestAccess;
  // One-shot owner-thread faults: allocation/create/wait/sync/destroy/free/device.
  static void InjectFaultsForTest(std::uint32_t mask, std::size_t after) noexcept;
  std::shared_ptr<detail::CudaPacketDevicePoolControl> control_;
};

// Owns the destination allocation and H2D completion. Destruction waits for H2D
// before freeing it. Consumers must retain this object through their own GPU
// compute completion; MakeStreamWait orders compute but does not own its lifetime.
// Pooled transfers instead retain their slot until destruction, which also waits
// for the owned consumer stream. All their async consumers MUST use that stream.
class CudaPacketTransfer final {
 public:
  CudaPacketTransfer() noexcept;
  ~CudaPacketTransfer();
  CudaPacketTransfer(const CudaPacketTransfer&) = delete;
  CudaPacketTransfer& operator=(const CudaPacketTransfer&) = delete;
  CudaPacketTransfer(CudaPacketTransfer&&) noexcept;
  CudaPacketTransfer& operator=(CudaPacketTransfer&&) noexcept;

  // RAM producer boundary: fill/verify CRC (and codec where required) before
  // Publish, then pass that ready lease here. This does not perform disk I/O or
  // codec verification. Copies logical bytes only; physical slot padding is not
  // SSD traffic. Host-copy/validation time precedes this observation interval.
  // Empty/incompatible/undersized input throws; exhaustion returns nullopt.
  // Ready remains valid on every failure; success consumes it. Fixed pool only,
  // with the same owned-consumer-stream lifetime as direct pooled transfers.
  [[nodiscard]] static std::optional<CudaPacketTransfer> TryEnqueueFromRam(
      CudaReadySlotLease&& ready, CudaPacketDevicePool& pool);

  [[nodiscard]] CompletionState Poll() noexcept;
  [[nodiscard]] CompletionState Wait() noexcept;
  // Allocating transfers only; pooled transfers reject external streams.
  // Call before Wait/Poll recycles the completion event.
  [[nodiscard]] cudaError_t MakeStreamWait(cudaStream_t stream) noexcept;
  // Pooled only: orders H2D before returning the owned nonblocking stream. Throws
  // on empty/allocating/failed transfers or dependency failure (ownership retained).
  // Caller selects the pool device; no graph capture, external stream destruction,
  // or submissions concurrent with destruction. Handles cannot outlive this owner.
  [[nodiscard]] cudaStream_t consumer_stream();
  // Pointer is usable only after successful Wait/Poll or on an ordered stream.
  [[nodiscard]] const void* device_data() const noexcept;
  [[nodiscard]] std::size_t size_bytes() const noexcept;
  // Null until successful completion; failed or abandoned transfers emit none.
  [[nodiscard]] const PacketServiceObservation* observation() const noexcept;

 private:
  friend class CudaDirectReadyPacket;
  explicit CudaPacketTransfer(std::unique_ptr<detail::CudaPacketTransferState>) noexcept;
  std::unique_ptr<detail::CudaPacketTransferState> state_;
};

class CudaDirectReadyPacket final {
 public:
  CudaDirectReadyPacket(const CudaDirectReadyPacket&) = delete;
  CudaDirectReadyPacket& operator=(const CudaDirectReadyPacket&) = delete;
  CudaDirectReadyPacket(CudaDirectReadyPacket&&) noexcept = default;
  CudaDirectReadyPacket& operator=(CudaDirectReadyPacket&&) noexcept = default;

  [[nodiscard]] bool valid() const noexcept { return ready_.valid(); }
  [[nodiscard]] ReadyPacketView view() const { return ready_.view(); }
  // Allocation/enqueue failure preserves the ready lease for retry or release.
  [[nodiscard]] CudaPacketTransfer EnqueueH2d() &&;
  // Opt-in fixed pool. Exhaustion returns nullopt with ready unchanged; validation
  // and H2D submission failures throw with ready unchanged. Never allocates overflow.
  [[nodiscard]] std::optional<CudaPacketTransfer> TryEnqueueH2d(CudaPacketDevicePool&) &&;

 private:
  friend class CudaDirectPackFile;
  CudaDirectReadyPacket(CudaReadySlotLease ready, DirectPacketReadStats stats,
                       std::chrono::steady_clock::time_point submitted_at) noexcept;
  CudaReadySlotLease ready_;
  DirectPacketReadStats stats_;
  std::chrono::steady_clock::time_point submitted_at_;
  std::chrono::steady_clock::time_point ready_at_;
};

struct CudaDirectPacketLoadResult {
  DirectPacketLoadStatus status = DirectPacketLoadStatus::kCancelled;
  std::uint64_t operation_id = 0;
  std::optional<CudaDirectReadyPacket> ready;
  DirectPacketReadStats stats{};
  PacketIoFailure failure{};
};

struct CudaDirectExtent {
  std::array<std::optional<CudaDirectReadyPacket>,4> packets;
  std::size_t physical = 0, logical = 0;
  bool valid = false;
  bool parallel_auth = false;
};

// Linux + CUDA, owner-thread confined, no fork while alive. Shares the ring's
// registration owner, so the original ring facade may be moved or destroyed.
// Destruction drains original read CQEs before releasing that owner. Ready/H2D
// leases retain it independently. Read outcomes match DirectPackFile exactly.
class CudaDirectPackFile final {
 public:
  CudaDirectPackFile(CudaPacketRing& ring, std::string path,
                     std::uint64_t declared_pack_size, DirectPacketIoConfig config = {});
  ~CudaDirectPackFile() = default;
  CudaDirectPackFile(const CudaDirectPackFile&) = delete;
  CudaDirectPackFile& operator=(const CudaDirectPackFile&) = delete;
  CudaDirectPackFile(CudaDirectPackFile&&) = delete;
  CudaDirectPackFile& operator=(CudaDirectPackFile&&) = delete;

  [[nodiscard]] DirectIoCapability direct_capability() const noexcept;
  [[nodiscard]] std::size_t in_flight() const noexcept;
  [[nodiscard]] CudaDirectPacketLoadResult Submit(
      const PacketReadRequest&, const CancellationToken& = CancellationToken{});
  [[nodiscard]] std::optional<CudaDirectPacketLoadResult> Poll();
  [[nodiscard]] CudaDirectPacketLoadResult Wait();
  [[nodiscard]] CudaDirectExtent ReadExtent(const std::array<const PacketReadRequest*,4>&,std::size_t);
  [[nodiscard]] CudaDirectExtent ReadExtent(const std::array<const PacketReadRequest*,4>&,std::size_t,
                                            std::unique_ptr<detail::ExtentAuthWorker>*);

 private:
  [[nodiscard]] CudaDirectPacketLoadResult Wrap(DirectPacketLoadResult);
  // Reverse destruction drains source_ before unregistering ring_.
  CudaPacketRing ring_;
  DirectPackFile source_;
};

}  // namespace harpq::native_runtime

#endif  // HARPQ_CUDA_DIRECT_PACKET_IO_HPP_
