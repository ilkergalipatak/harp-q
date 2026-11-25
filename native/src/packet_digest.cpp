#include "harpq/native/packet_io.hpp"
#if defined(HARPQ_PACKET_CRYPTO)
// OpenSSL's public, one-shot SHA256 ABI; some Linux hosts ship the library without headers.
extern "C" unsigned char* SHA256(const unsigned char*, std::size_t, unsigned char*);
#else
#include "picosha2/picosha2.h"
#endif

namespace harpq::native_runtime {
bool PhysicalHashMatches(const PacketReadRequest& request, const std::uint8_t* bytes,
                         std::size_t file_bytes_returned) {
  if (!request.physical_sha256) return true;
  if (file_bytes_returned != request.physical_bytes || !bytes) return false;
  std::array<std::uint8_t,32> digest{};
#if defined(HARPQ_PACKET_CRYPTO)
  if (!SHA256(bytes, file_bytes_returned, digest.data())) return false;
#else
  picosha2::hash256(bytes, bytes + file_bytes_returned, digest.begin(), digest.end());
#endif
  return digest == *request.physical_sha256;
}
}
