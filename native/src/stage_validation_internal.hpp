#pragma once
#include "harpq/native/stage_codec.hpp"

namespace harpq::native_runtime::detail {
// Values only: the caller retains ownership of the unchanged, accessible bytes.
struct StageValidation {
  std::size_t code_bytes;
  std::size_t scale_count;
  std::size_t codes_offset;
  std::size_t scales_offset;
};

// Same codec checks/errors as DecodeStagePayload, without materializing arrays.
// Success allocates nothing. Exception construction may allocate.
[[nodiscard]] StageValidation ValidateStagePayload(
    const std::uint8_t* payload, std::size_t size,
    std::uint16_t expected_stage, const ScaleShape& scale_shape);
}
