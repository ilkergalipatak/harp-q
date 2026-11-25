#include "harpq/native/stage_codec.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string_view>

namespace hn = harpq::native_runtime;

// Build IEEE single bits independently of the production floating-point converter.
static std::uint32_t ReferenceBits(unsigned bits) {
  const auto sign = (bits & 0x8000U) << 16;
  auto exponent = (bits >> 10) & 31U;
  auto mantissa = bits & 1023U;
  if (exponent) return sign | ((exponent + 112U) << 23) | (mantissa << 13);
  if (!mantissa) return sign;
  unsigned fp32_exponent = 113;
  while (!(mantissa & 1024U)) { mantissa <<= 1; --fp32_exponent; }
  return sign | (fp32_exponent << 23) | ((mantissa & 1023U) << 13);
}

int main() {
  // Odd scale offset, one earlier valid scale; the *last* word varies.
  std::vector<std::uint8_t> payload{'H','Q','S','T','A','G','E',0,
      1,0,0,0,1,0,0,0,2,0,0,0,0xA5,0,0x3C,0,0};
  for (unsigned bits = 0; bits < 65536; ++bits) {
    const auto fail = [bits](int code, const char* detail) {
      std::cerr << detail << " for FP16 0x" << std::hex << bits << '\n';
      return code;
    };
    payload[23] = bits & 255U;
    payload[24] = bits >> 8;
    const bool finite = (bits & 0x7C00U) != 0x7C00U;
    const bool valid = finite && (bits <= 0x8000U);
    try {
      const auto decoded = hn::DecodeStagePayload(payload, 0, {1,1,1,2});
      if (!valid || decoded.scales.size() != 2 || decoded.scales[0] != 1.0F ||
          decoded.packed_codes.size() != 1 || decoded.packed_codes[0] != 0xA5) return fail(1, "unexpected decode");
      std::uint32_t fp32;
      static_assert(sizeof(fp32) == sizeof(float));
      std::memcpy(&fp32, &decoded.scales[1], sizeof(fp32));
      if (fp32 != ReferenceBits(bits)) return fail(2, "different FP32 bits");
    } catch (const hn::StageCodecError& err) {
      if (valid || std::string_view(err.what()) != (finite ?
          "stage scales cannot be negative" : "stage scales must be finite")) return fail(3, "unexpected exception");
    }
  }
  std::cout << "65536 scale encodings verified\n";
}
