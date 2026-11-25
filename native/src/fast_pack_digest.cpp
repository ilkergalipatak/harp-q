#include "container_file_internal.hpp"
#include <memory>

#if __has_include(<openssl/evp.h>)
#include <openssl/evp.h>
#else
// Stable public EVP ABI for runtime-only Ubuntu installations. No opaque state layout is assumed.
extern "C" {
struct evp_md_ctx_st;
struct evp_md_st;
struct engine_st;
evp_md_ctx_st* EVP_MD_CTX_new();
void EVP_MD_CTX_free(evp_md_ctx_st*);
const evp_md_st* EVP_sha256();
int EVP_DigestInit_ex(evp_md_ctx_st*,const evp_md_st*,engine_st*);
int EVP_DigestUpdate(evp_md_ctx_st*,const void*,std::size_t);
int EVP_DigestFinal_ex(evp_md_ctx_st*,unsigned char*,unsigned int*);
}
#endif

namespace harpq::native_runtime::container_internal {
void VerifyFastPack(const File& file,const std::string& expected) {
  std::unique_ptr<evp_md_ctx_st,decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),EVP_MD_CTX_free);
  const auto* sha=EVP_sha256();
  Require(ctx && sha && EVP_DigestInit_ex(ctx.get(),sha,nullptr)==1,"SHA-256 initialization failed");
  std::array<std::uint8_t,65536> buffer;
  for (std::uint64_t offset=0;offset<file.size();) {
    const auto count=static_cast<std::size_t>(std::min<std::uint64_t>(buffer.size(),file.size()-offset));
    Read(file,offset,buffer.data(),count);
    Require(EVP_DigestUpdate(ctx.get(),buffer.data(),count)==1,"SHA-256 update failed");
    offset+=count;
  }
  std::array<std::uint8_t,32> digest{};
  unsigned length=0;
  Require(EVP_DigestFinal_ex(ctx.get(),digest.data(),&length)==1 && length==digest.size(),
          "SHA-256 finalization failed");
  Require(picosha2::bytes_to_hex_string(digest)==expected,"SHA-256 mismatch");
  file.Unchanged();
}
}
