#include "../src/stage_validation_internal.hpp"
#include "generated/golden_vectors.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <string>

namespace {
bool counting = false;
std::size_t allocations = 0;
}
void* operator new(std::size_t size) {
  if (counting) { ++allocations; }
  if (void* p = std::malloc(size ? size : 1)) { return p; }
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t size, std::align_val_t alignment) {
  if (counting) { ++allocations; }
  void* p = nullptr;
  if (posix_memalign(&p, static_cast<std::size_t>(alignment), size ? size : 1) == 0) { return p; }
  throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

namespace {
using namespace harpq::native_runtime;
using detail::ValidateStagePayload;
void Require(bool condition, const char* label) {
  if (!condition) { throw std::runtime_error(label); }
}
struct CountScope {
  CountScope() { allocations = 0; counting = true; }
  ~CountScope() { counting = false; }
};
void Valid(const std::vector<std::uint8_t>& payload, std::uint16_t stage, const ScaleShape& shape) {
  DecodedStage decoded;
  { CountScope scope; decoded = DecodeStagePayload(payload, stage, shape); }
  Require(allocations > 0, "allocation counter missed owning decoder");
  detail::StageValidation result;
  { CountScope scope; result = ValidateStagePayload(payload.data(), payload.size(), stage, shape); }
  Require(allocations == 0, "validator allocated");
  Require(result.code_bytes == decoded.packed_codes.size() && result.scale_count == decoded.scales.size(), "counts");
  Require(result.codes_offset == 20 && result.scales_offset == 20 + result.code_bytes, "offsets");
  std::vector<std::uint8_t> odd(payload.size() + 1);
  std::copy(payload.begin(), payload.end(), odd.begin() + 1);
  { CountScope scope; result = ValidateStagePayload(odd.data() + 1, payload.size(), stage, shape); }
  Require(allocations == 0 && result.scale_count == decoded.scales.size(), "unaligned validation");
}
template<class F> void Error(F call, const char* expected) {
  try { call(); } catch (const StageCodecError& e) {
    Require(std::string(e.what()) == expected, "error category/message/order mismatch"); return;
  }
  throw std::runtime_error("accepted invalid payload");
}
void Invalid(const std::vector<std::uint8_t>& p, std::uint16_t stage,
             const ScaleShape& shape, const char* expected) {
  Error([&] { (void)DecodeStagePayload(p, stage, shape); }, expected);
  Error([&] { (void)ValidateStagePayload(p.data(), p.size(), stage, shape); }, expected);
  std::vector<std::uint8_t> odd(p.size() + 1);
  std::copy(p.begin(), p.end(), odd.begin() + 1);
  Error([&] { (void)ValidateStagePayload(odd.data()+1, p.size(), stage, shape); }, expected);
}
void HalfPatterns() {
  const ScaleShape shape{1, 1, 1, 2};
  // Independent hand-written header, arbitrary code byte, first scale 1.0, last varies.
  std::vector<std::uint8_t> p{'H','Q','S','T','A','G','E',0, 1,0, 0,0,
                             1,0,0,0, 2,0,0,0, 0xff, 0,0x3c, 0,0};
  for (unsigned bits = 0; bits <= 0xffff; ++bits) {
    p[23] = static_cast<std::uint8_t>(bits); p[24] = static_cast<std::uint8_t>(bits >> 8);
    // Classification oracle does not share the production conversion/arithmetic.
    if ((bits & 0x7c00) == 0x7c00) { Invalid(p, 0, shape, "stage scales must be finite"); }
    else if ((bits & 0x8000) && (bits & 0x7fff)) { Invalid(p, 0, shape, "stage scales cannot be negative"); }
    else { Valid(p, 0, shape); }
  }
  p[21] = 0; p[22] = 0xbc;  // Earlier -1 must win over later NaN.
  Invalid(p, 0, shape, "stage scales cannot be negative");
  p[21] = 0; p[22] = 0x7c;
  Invalid(p, 0, shape, "stage scales must be finite");
}
void Malformed() {
  const auto& fixture = golden::kStagePayloads[0];
  const std::vector<std::uint8_t> good(fixture.begin(), fixture.end());
  const auto shape = golden::kScaleShape;
  for (std::size_t length = 0; length < good.size(); ++length) {
    Invalid({good.begin(), good.begin()+static_cast<std::ptrdiff_t>(length)}, 0, shape,
            length < 20 ? "stage payload is truncated" : "stage payload length does not match its header");
  }
  auto p = good; p.push_back(0);
  Invalid(p, 0, shape, "stage payload length does not match its header");
  for (std::size_t i = 0; i < 8; ++i) {
    p = good; p[i] ^= 1; Invalid(p, 0, shape, "stage payload magic is invalid");
  }
  p = good; p[8] = 2;
  Invalid(p, 1, {0,0,0,0}, "unsupported stage codec version 2");
  Invalid(good, 1, {0,0,0,0}, "payload stage does not match expected stage");
  for (std::size_t i = 0; i < 4; ++i) {
    auto zero = shape; zero[i] = 0;
    Invalid(good, 0, zero, "scale_shape dimensions must be positive");
  }
  Invalid(good, 0, {std::numeric_limits<std::size_t>::max(),2,1,1}, "scale count overflows size_t");
  Invalid(good, 0, {1,1,1,1}, "scale count does not match metadata");
  for (std::size_t i = 12; i < 20; ++i) {
    p = good; p[i] ^= 0xff;
    Invalid(p, 0, shape, i < 16 ? "stage payload length does not match its header" : "scale count does not match metadata");
  }
  p = good; std::fill(p.begin()+12, p.begin()+16, 0xff);
  Invalid(p, 0, shape, sizeof(std::size_t) == 4 ? "payload length overflows size_t" :
                                                               "stage payload length does not match its header");
  // Stage range and arbitrary packed bits are not new constraints of this validator.
  p = good; p[10] = 0xff; p[11] = 0xff; std::fill(p.begin()+20, p.begin()+52, 0xff);
  Valid(p, 0xffff, shape);
  p = good; p.erase(p.begin()+20, p.begin()+52); p[12] = 0;
  Valid(p, 0, shape);  // Code geometry is checked by the caller, not this codec.
  Error([&] { (void)ValidateStagePayload(nullptr, 0, 0, shape); }, "stage payload is truncated");
  for (const auto size : {std::size_t{1}, std::size_t{20}, std::numeric_limits<std::size_t>::max()}) {
    Error([&] { (void)ValidateStagePayload(nullptr, size, 0, shape); }, "null stage payload");
  }
}
}
int main() {
  try {
    for (std::size_t stage = 0; stage < golden::kStageCount; ++stage) {
      const auto& p = golden::kStagePayloads[stage];
      Valid({p.begin(), p.end()}, static_cast<std::uint16_t>(stage), golden::kScaleShape);
    }
    HalfPatterns(); Malformed();
    std::cout << "borrowed validation: 65536 half patterns, golden/truncation/error/allocation proof passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
