#include "harpq/cuda_direct_packet_io.hpp"
#include "harpq/progressive_gemv.hpp"
#include "generated/golden_vectors.hpp"
#include "generated/streamed_vectors.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>
#include <unistd.h>

namespace {
using namespace harpq::native_runtime;
constexpr std::size_t kAlignment = 4096;
void Require(bool value, const char* message) {
  if (!value) { throw std::runtime_error(message); }
}
void Check(cudaError_t status) {
  if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
}
template <class Exception, class Function>
void Throws(Function fn, const char* message) {
  try { fn(); } catch (const Exception&) { return; }
  throw std::runtime_error(message);
}
void Near(const std::vector<float>& actual, const std::vector<float>& expected) {
  Require(actual.size() == expected.size(), "output size mismatch");
  for (std::size_t i = 0; i < actual.size(); ++i) {
    Require(std::isfinite(actual[i]) &&
                std::abs(actual[i] - expected[i]) <= 2e-4F + 2e-4F * std::abs(expected[i]),
            "streamed GEMV differs from reference");
  }
}

struct Fixture {
  MatrixGeometry geometry;
  ScaleShape scale_shape;
  std::array<std::vector<std::uint8_t>, 4> payloads;
  std::vector<float> input, bias;
  std::array<std::vector<float>, 5> outputs;
  ProgressiveMatrix Matrix() const {
    ProgressiveMatrix matrix{geometry, {}};
    for (std::size_t i = 0; i < payloads.size(); ++i) {
      matrix.stages.push_back(DecodeStagePayload(payloads[i], i, scale_shape));
    }
    return matrix;
  }
  std::vector<float> Expected(std::size_t prefix, bool biased) const {
    auto expected = outputs.at(prefix);
    if (!biased) {
      for (std::size_t i = 0; i < expected.size(); ++i) { expected[i] -= bias[i]; }
    }
    Near(expected, ProgressiveLinearReference(input, 1, Matrix(), prefix,
                                              biased ? bias : std::vector<float>{}));
    return expected;
  }
};
Fixture SmallFixture() {
  Fixture f{golden::kGeometry, golden::kScaleShape, {}, {}, {}, {}};
  for (std::size_t i = 0; i < 4; ++i) {
    f.payloads[i] = {golden::kStagePayloads[i].begin(), golden::kStagePayloads[i].end()};
  }
  f.input = {golden::kInputs.begin(), golden::kInputs.begin() + f.geometry.original_columns};
  f.bias = {golden::kBias.begin(), golden::kBias.end()};
  for (std::size_t i = 0; i < 5; ++i) {
    f.outputs[i] = {golden::kPrefixOutputs[i].begin(),
                    golden::kPrefixOutputs[i].begin() + f.geometry.original_rows};
  }
  return f;
}
Fixture DefaultTileFixture() {
  Fixture f{streamed_golden::kGeometry, streamed_golden::kScaleShape, {}, {}, {}, {}};
  for (std::size_t i = 0; i < 4; ++i) {
    f.payloads[i] = streamed_golden::Payload(i);
    Require(Crc32c(f.payloads[i]) == streamed_golden::kStageCrc32c[i],
            "procedural stage bytes differ from Python codec");
  }
  f.input = {streamed_golden::kInputs.begin(), streamed_golden::kInputs.end()};
  f.bias = {streamed_golden::kBias.begin(), streamed_golden::kBias.end()};
  for (std::size_t i = 0; i < 5; ++i) {
    f.outputs[i] = {streamed_golden::kPrefixOutputs[i].begin(), streamed_golden::kPrefixOutputs[i].end()};
  }
  return f;
}

enum class Fault { kNone, kMissing, kCorrupt, kBadCodec, kReorder, kCancel };
// Explicit synthetic descriptors, not a native manifest/index adapter. Only the
// temporary pack created here is removed; HARPQ_DIRECT_IO_TEST_DIR selects its FS.
class Pack final {
 public:
  Pack(const Fixture& fixture, Fault fault = Fault::kNone, std::size_t at = 2) {
    std::vector<std::uint8_t> bytes;
    for (std::size_t i = 0; i < 4; ++i) {
      const auto& payload = fixture.payloads[i];
      const auto physical = (payload.size() + kAlignment - 1) / kAlignment * kAlignment;
      requests[i] = PacketReadRequest{std::to_string(i), bytes.size(), payload.size(), physical,
          Crc32c(payload), i == 0 ? PacketRequirement::kRequired : PacketRequirement::kOptional};
      const auto offset = bytes.size();
      bytes.resize(offset + physical, 0);
      std::copy(payload.begin(), payload.end(), bytes.begin() + offset);
    }
    capacity = requests[0]->physical_bytes;
    if (fault == Fault::kMissing) { requests.at(at).reset(); }
    if (fault == Fault::kCorrupt || fault == Fault::kBadCodec) {
      const auto& request = *requests.at(at);
      bytes[request.file_offset + 8] ^= 0x40;
      if (fault == Fault::kBadCodec) {
        requests[at]->expected_crc32c = Crc32c(bytes.data() + request.file_offset, request.logical_bytes);
      }
    }
    if (fault == Fault::kReorder) { std::swap(requests.at(at), requests.at(at + 1)); }
    size = bytes.size();
    const char* parent = std::getenv("HARPQ_DIRECT_IO_TEST_DIR");
    const std::string pattern = std::string(parent && *parent ? parent : "/tmp") + "/harpq-gemv.XXXXXX";
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back('\0');
    const int fd = mkstemp(name.data());
    Require(fd >= 0, "cannot create streamed GEMV pack");
    path = name.data();
    try {
      std::size_t done = 0;
      while (done < bytes.size()) {
        const auto count = write(fd, bytes.data() + done, bytes.size() - done);
        if (count < 0 && errno == EINTR) { continue; }
        Require(count > 0, "cannot write streamed GEMV pack");
        done += static_cast<std::size_t>(count);
      }
      Require(fsync(fd) == 0, "cannot sync streamed GEMV pack");
    } catch (...) { close(fd); unlink(path.c_str()); throw; }
    close(fd);
  }
  ~Pack() { unlink(path.c_str()); }
  Pack(const Pack&) = delete;
  Pack& operator=(const Pack&) = delete;
  std::string path;
  std::size_t size = 0, capacity = 0;
  std::array<std::optional<PacketReadRequest>, 4> requests;
};

class DeviceFloats final {
 public:
  explicit DeviceFloats(std::size_t count) {
    void* allocation = nullptr;
    Check(cudaMalloc(&allocation, count * sizeof(float)));
    data = static_cast<float*>(allocation);
  }
  ~DeviceFloats() { if (cudaFree(data) != cudaSuccess) { std::abort(); } }
  DeviceFloats(const DeviceFloats&) = delete;
  DeviceFloats& operator=(const DeviceFloats&) = delete;
  float* data = nullptr;
};

// Test-only serial composition. Each kernel consumes ONE admitted packet on its
// own stream; the logical prefix is enforced here, never by renumbering requests.
// No multi-packet fused launch, async pipeline or FP32 weight materialization.
class SerialGemv final {
 public:
  SerialGemv(const Fixture& fixture, bool biased)
      : fixture_(fixture), input_(fixture.input.size()), first_(fixture.bias.size()),
        second_(fixture.bias.size()), previous_(first_.data), next_(second_.data) {
    Check(cudaMemcpy(input_.data, fixture.input.data(), fixture.input.size() * sizeof(float), cudaMemcpyHostToDevice));
    const auto initial = biased ? fixture.bias : std::vector<float>(fixture.bias.size(), 0);
    Check(cudaMemcpy(previous_, initial.data(), initial.size() * sizeof(float), cudaMemcpyHostToDevice));
  }
  bool Apply(CudaDirectReadyPacket& ready, CudaPacketDevicePool& pool, std::size_t stage,
             const std::function<void()>& admitted = {}) {
    if (stage != prefix || stage >= 4) { throw StageCodecError("non-contiguous compute prefix"); }
    const auto host = ready.view();
    const std::vector<std::uint8_t> payload(host.data, host.data + host.logical_bytes);
    const auto decoded = DecodeStagePayload(payload, stage, fixture_.scale_shape);
    const auto& g = fixture_.geometry;
    const auto code_bytes = decoded.packed_codes.size();
    constexpr std::size_t header_bytes = 20;  // Version-1 stage codec wire contract.
    if (code_bytes != g.padded_rows * g.padded_columns / 4 ||
        (header_bytes + code_bytes) % alignof(std::uint16_t) != 0) {
      throw StageCodecError("invalid code extent or unaligned FP16 stage view");
    }
    auto transfer = std::move(ready).TryEnqueueH2d(pool);
    if (!transfer) { return false; }  // Ready lease and output remain retryable.
    if (admitted) { admitted(); }
    const auto* bytes = static_cast<const std::uint8_t*>(transfer->device_data());
    ProgressiveGemvDeviceView matrix{};
    matrix.geometry = {g.original_rows, g.original_columns, g.padded_rows, g.padded_columns,
                       g.tile_rows, g.tile_columns, g.group_size};
    matrix.stage_count = 1;
    matrix.stages[0] = {bytes + header_bytes, code_bytes,
        reinterpret_cast<const std::uint16_t*>(bytes + header_bytes + code_bytes),
        decoded.scales.size()};
    const ProgressiveGemvIoDeviceView io{input_.data, g.original_columns, previous_,
                                       g.original_rows, next_, g.original_rows};
    Check(LaunchProgressiveGemv(io, matrix, 1, transfer->consumer_stream()));
    // Release joins both H2D and real GEMV before either output or packet is reused.
    // No pointer from another pool lease is consumed on this stream.
    transfer.reset();
    std::swap(previous_, next_);
    ++prefix;
    return true;
  }
  std::vector<float> Output() const {
    std::vector<float> output(fixture_.bias.size());
    Check(cudaMemcpy(output.data(), previous_, output.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return output;
  }
  std::size_t prefix = 0;
 private:
  const Fixture& fixture_;
  DeviceFloats input_, first_, second_;
  float* previous_;
  float* next_;
};

CudaDirectPacketLoadResult Read(CudaDirectPackFile& source, const PacketReadRequest& request) {
  const auto submitted = source.Submit(request);
  Require(submitted.status == DirectPacketLoadStatus::kSubmitted, "direct read not submitted");
  auto ready = source.Wait();
  Require(ready.operation_id == submitted.operation_id, "read operation changed");
  Require(ready.stats.file_bytes_returned == request.physical_bytes && ready.stats.used_ring_slot_buffer,
          "read bypassed aligned ring or changed byte count");
  return ready;
}

struct Result { std::vector<float> output; std::size_t prefix, reads; };
Result Run(const Fixture& f, std::size_t target, bool biased, Fault fault = Fault::kNone,
           std::size_t at = 2) {
  Pack pack(f, fault, at);
  CudaPacketRing ring(PacketRingConfig{1, pack.capacity, kAlignment});
  CudaDirectPackFile source(ring, pack.path, pack.size);
  CudaPacketDevicePool pool(1, pack.capacity);
  SerialGemv compute(f, biased);
  std::size_t reads = 0;
  for (std::size_t stage = 0; stage < target; ++stage) {
    if (!pack.requests[stage]) {
      if (stage == 0) { throw std::runtime_error("required base missing"); }
      break;
    }
    if (fault == Fault::kCancel && stage == at) {
      CancellationSource cancellation;
      cancellation.Cancel();
      Require(source.Submit(*pack.requests[stage], cancellation.token()).status ==
                  DirectPacketLoadStatus::kCancelled && source.in_flight() == 0,
              "cancelled residual performed I/O");
      if (stage == 0) { throw std::runtime_error("required base cancelled"); }
      break;
    }
    auto loaded = Read(source, *pack.requests[stage]);
    ++reads;
    if (loaded.status == DirectPacketLoadStatus::kOptionalUnavailable) {
      Require(stage != 0 && !loaded.ready, "required base became optional");
      break;
    }
    Require(loaded.status == DirectPacketLoadStatus::kReady && loaded.ready.has_value(), "stage not ready");
    try { Require(compute.Apply(*loaded.ready, pool, stage), "unexpected device backpressure"); }
    catch (const StageCodecError&) { if (stage == 0) { throw; } break; }
    Require(pool.in_use() == 0 && !loaded.ready->valid(), "completed compute retained destination/host slot");
  }
  return {compute.Output(), compute.prefix, reads};
}

void TestPrefixes(const Fixture& fixture) {
  for (bool biased : {false, true}) {
    for (std::size_t prefix = 0; prefix <= 4; ++prefix) {
      const auto result = Run(fixture, prefix, biased);
      Require(result.prefix == prefix && result.reads == prefix, "prefix/read count mismatch");
      Near(result.output, fixture.Expected(prefix, biased));
      Require(Run(fixture, prefix, biased).output == result.output, "streamed replay changed output");
    }
  }
}
void TestFallback(const Fixture& fixture) {
  for (const auto fault : {Fault::kMissing, Fault::kCorrupt, Fault::kBadCodec, Fault::kReorder, Fault::kCancel}) {
    for (std::size_t stage = 1; stage < 4; ++stage) {
      if (fault == Fault::kReorder && stage == 3) { continue; }  // No later stage to swap.
      const auto result = Run(fixture, 4, true, fault, stage);
      const std::size_t expected_reads = stage + (fault != Fault::kMissing && fault != Fault::kCancel);
      Require(result.prefix == stage && result.reads == expected_reads, "fallback read a later dependency");
      Near(result.output, fixture.Expected(stage, true));
    }
  }
  Throws<RequiredPacketLoadError>([&] { Run(fixture, 4, true, Fault::kCorrupt, 0); }, "corrupt base accepted");
  Throws<StageCodecError>([&] { Run(fixture, 4, true, Fault::kBadCodec, 0); }, "bad base codec accepted");
  Throws<std::runtime_error>([&] { Run(fixture, 4, true, Fault::kMissing, 0); }, "missing base accepted");
  Throws<std::runtime_error>([&] { Run(fixture, 4, true, Fault::kCancel, 0); }, "cancelled base accepted");
}
void TestAdmissionAndLifetime(const Fixture& fixture) {
  Pack pack(fixture);
  auto ring = std::make_unique<CudaPacketRing>(PacketRingConfig{2, pack.capacity, kAlignment});
  auto source = std::make_unique<CudaDirectPackFile>(*ring, pack.path, pack.size);
  auto pool = std::make_unique<CudaPacketDevicePool>(1, pack.capacity);
  SerialGemv compute(fixture, true);
  auto blocker_ready = Read(*source, *pack.requests[0]);
  auto blocker = std::move(*blocker_ready.ready).TryEnqueueH2d(*pool);
  Require(blocker.has_value(), "blocker admission failed");
  auto loaded = Read(*source, *pack.requests[0]);
  Require(!compute.Apply(*loaded.ready, *pool, 0), "pool exhaustion accepted");
  Require(loaded.ready->valid() && compute.prefix == 0, "backpressure consumed stage");
  Near(compute.Output(), fixture.Expected(0, true));
  blocker.reset();
  auto residual = Read(*source, *pack.requests[1]);
  Throws<StageCodecError>([&] { compute.Apply(*residual.ready, *pool, 1); }, "standalone residual accepted");
  Require(residual.ready->valid() && compute.prefix == 0, "dependency rejection consumed residual");
  residual.ready.reset();
  CudaPacketDevicePool too_small(1, fixture.payloads[0].size() - 1);
  Throws<std::invalid_argument>([&] { compute.Apply(*loaded.ready, too_small, 0); }, "undersized destination accepted");
  Throws<StageCodecError>([&] { compute.Apply(*loaded.ready, *pool, 1); }, "dependency gap accepted");
  Require(loaded.ready->valid() && compute.prefix == 0, "failed admission consumed stage");
  source.reset();
  ring.reset();
  Require(compute.Apply(*loaded.ready, *pool, 0, [&] { pool.reset(); }), "retry failed");
  Require(compute.prefix == 1, "early facade release lost compute");
  Near(compute.Output(), fixture.Expected(1, true));
}
}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cerr << "streamed GEMV requires a working CUDA GPU\n";
    return HARPQ_TEST_REQUIRE_CUDA ? 1 : 77;
  }
  try {
    const auto fixture = DefaultTileFixture();
    Pack pack(fixture);
    try {
      CudaPacketRing ring(PacketRingConfig{1, pack.capacity, kAlignment});
      CudaDirectPackFile source(ring, pack.path, pack.size);
      if (!source.direct_capability().supported) {
        std::cerr << "streamed GEMV direct-I/O capability unavailable; reason="
                  << static_cast<int>(source.direct_capability().unsupported_reason) << '\n';
        return HARPQ_TEST_REQUIRE_IO ? 1 : 77;
      }
    } catch (const PacketIoError& error) {
      const auto& f = error.failure();
      if (f.code == PacketIoErrorCode::kOpenFailed &&
          (f.system_error == EPERM || f.system_error == ENOSYS || f.system_error == EOPNOTSUPP)) {
        std::cerr << "streamed GEMV direct-I/O setup unavailable: " << error.what() << '\n';
        return HARPQ_TEST_REQUIRE_IO ? 1 : 77;
      }
      throw;
    }
    for (const auto& f : {SmallFixture(), fixture}) {
      TestPrefixes(f);
      TestFallback(f);
      TestAdmissionAndLifetime(f);
    }
    std::cout << "streamed GEMV passed: 2 fixtures, prefixes 0..4, bias/no-bias, repeat, "
                 "fallback, dependencies, backpressure, early facade destruction; no throughput claim\n";
  } catch (const std::exception& error) {
    std::cerr << "streamed GEMV failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
