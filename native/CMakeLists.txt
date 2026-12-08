add_library(harpq_native STATIC
  src/packet_digest.cpp
  src/stage_codec.cpp
  src/symmetric_progressive.cpp
  src/weight_cache_policy.cpp
)
add_library(HARPQ::native ALIAS harpq_native)
target_include_directories(harpq_native SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_library(HARPQ_PACKET_CRYPTO NAMES crypto libcrypto.so.3)
  if(HARPQ_PACKET_CRYPTO)
    target_compile_definitions(harpq_native PRIVATE HARPQ_PACKET_CRYPTO=1)
    target_link_libraries(harpq_native PRIVATE ${HARPQ_PACKET_CRYPTO})
  endif()
endif()
if(HARPQ_SCALE_TABLE)
  target_compile_definitions(harpq_native PRIVATE HARPQ_SCALE_TABLE=1)
endif()

add_library(harpq_cache_diagnostics INTERFACE)
target_compile_definitions(harpq_cache_diagnostics INTERFACE
  HARPQ_ENABLE_CACHE_DIAGNOSTICS=$<BOOL:${HARPQ_ENABLE_CACHE_DIAGNOSTICS}>)
# Optional research host codec; both ABIs are present for paired experiments.
add_library(harpq_anchor_entropy SHARED EXCLUDE_FROM_ALL
  benchmarks/anchor_rans.cpp benchmarks/anchor_rans_lut.cpp)
target_compile_features(harpq_anchor_entropy PRIVATE cxx_std_17)
set_target_properties(harpq_anchor_entropy PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
if(BUILD_TESTING)
  find_package(Threads REQUIRED)
  add_executable(harpq_anchor_rans_lookup_test tests/anchor_rans_lookup_test.cpp)
  target_compile_features(harpq_anchor_rans_lookup_test PRIVATE cxx_std_17)
  target_link_libraries(harpq_anchor_rans_lookup_test PRIVATE harpq_anchor_entropy)
  add_test(NAME native.anchor_rans_lookup COMMAND harpq_anchor_rans_lookup_test)
  add_executable(harpq_one_read_test tests/one_read_test.cpp)
  target_compile_features(harpq_one_read_test PRIVATE cxx_std_17)
  target_link_libraries(harpq_one_read_test PRIVATE Threads::Threads)
  add_test(NAME native.one_read COMMAND harpq_one_read_test)
  add_executable(harpq_ready_experts_test tests/ready_experts_test.cpp)
  target_compile_features(harpq_ready_experts_test PRIVATE cxx_std_17)
  add_test(NAME native.ready_experts COMMAND harpq_ready_experts_test)
  add_executable(harpq_read_allowance_test tests/read_allowance_test.cpp)
  target_compile_features(harpq_read_allowance_test PRIVATE cxx_std_17)
  add_test(NAME native.read_allowance COMMAND harpq_read_allowance_test)
  add_executable(harpq_scale_domain_test tests/scale_domain_test.cpp)
  target_link_libraries(harpq_scale_domain_test PRIVATE HARPQ::native)
  add_test(NAME native.scale_domain COMMAND harpq_scale_domain_test)
  foreach(diag_enabled IN ITEMS 0 1)
    add_executable(harpq_cache_diagnostics_${diag_enabled}_test tests/cache_diagnostics_test.cpp)
    target_compile_features(harpq_cache_diagnostics_${diag_enabled}_test PRIVATE cxx_std_17)
    target_compile_definitions(harpq_cache_diagnostics_${diag_enabled}_test PRIVATE
      HARPQ_ENABLE_CACHE_DIAGNOSTICS=${diag_enabled})
    add_test(NAME native.cache_diagnostics_${diag_enabled} COMMAND harpq_cache_diagnostics_${diag_enabled}_test)
  endforeach()
endif()

if(HARPQ_FORCE_PORTABLE_CRC32C)
  target_compile_definitions(harpq_native PRIVATE HARPQ_FORCE_PORTABLE_CRC32C=1)
endif()

add_executable(harpq_crc32c_benchmark benchmarks/crc32c_benchmark.cpp)
target_link_libraries(harpq_crc32c_benchmark PRIVATE HARPQ::native)

target_include_directories(harpq_native
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(harpq_native PUBLIC cxx_std_17)
set_target_properties(harpq_native PROPERTIES
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
)

if(MSVC)
  target_compile_options(harpq_native PRIVATE /W4 /permissive-)
else()
  target_compile_options(harpq_native PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(BUILD_TESTING AND NOT (HARPQ_HAS_CUDA AND HARPQ_HAS_IO_URING))
  add_executable(harpq_direct_h2d_unavailable tests/direct_h2d_unavailable.cpp)
  target_compile_features(harpq_direct_h2d_unavailable PRIVATE cxx_std_17)
  add_test(NAME native.cuda_direct_packet_io COMMAND harpq_direct_h2d_unavailable)
  add_test(NAME native.device_projection.boundary COMMAND harpq_direct_h2d_unavailable)
  add_test(NAME native.device_projection COMMAND harpq_direct_h2d_unavailable)
  set_tests_properties(native.device_projection PROPERTIES SKIP_RETURN_CODE 77)
  set_tests_properties(native.device_projection.boundary PROPERTIES SKIP_RETURN_CODE 77)
  set_tests_properties(native.cuda_direct_packet_io PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME native.streamed_gemv COMMAND harpq_direct_h2d_unavailable)
  set_tests_properties(native.streamed_gemv PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME native.container_gemv COMMAND harpq_direct_h2d_unavailable)
  set_tests_properties(native.container_gemv PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME native.chunk_container_gemv COMMAND harpq_direct_h2d_unavailable)
  set_tests_properties(native.chunk_container_gemv PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME native.cached_chunk_gemv COMMAND harpq_direct_h2d_unavailable)
  set_tests_properties(native.cached_chunk_gemv PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME native.compact_ram COMMAND harpq_direct_h2d_unavailable)
  set_tests_properties(native.compact_ram PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME native.stage_source COMMAND harpq_direct_h2d_unavailable)
  set_tests_properties(native.stage_source PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME native.extent_reads COMMAND harpq_direct_h2d_unavailable)
  set_tests_properties(native.extent_reads PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME native.extent_auth_integrity COMMAND harpq_direct_h2d_unavailable)
  set_tests_properties(native.extent_auth_integrity PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(NOT (HARPQ_HAS_CUDA AND HARPQ_HAS_IO_URING))
  add_library(harpq_cached_chunk_session STATIC src/cached_chunk_session.cpp)
  add_library(HARPQ::cached_chunk_session ALIAS harpq_cached_chunk_session)
  target_link_libraries(harpq_cached_chunk_session PUBLIC HARPQ::native)
  if(BUILD_TESTING)
    add_executable(harpq_cached_chunk_probe tests/cached_chunk_probe.cpp)
    target_link_libraries(harpq_cached_chunk_probe PRIVATE HARPQ::cached_chunk_session)
    add_test(NAME native.cached_chunk_lifetime COMMAND harpq_cached_chunk_probe)
    set_tests_properties(native.cached_chunk_lifetime PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()

if(UNIX)
  find_package(Threads REQUIRED)
  if(BUILD_TESTING)
    add_executable(harpq_extent_auth_worker_test tests/extent_auth_worker_test.cpp)
    target_compile_features(harpq_extent_auth_worker_test PRIVATE cxx_std_17)
    target_link_libraries(harpq_extent_auth_worker_test PRIVATE Threads::Threads)
    add_test(NAME native.extent_auth_worker COMMAND harpq_extent_auth_worker_test)
    set_tests_properties(native.extent_auth_worker PROPERTIES TIMEOUT 10)
  endif()
  add_library(harpq_container STATIC src/container_reader.cpp src/chunked_container_reader.cpp)
  add_library(HARPQ::container ALIAS harpq_container)
  target_link_libraries(harpq_container PUBLIC HARPQ::native)
  set(HARPQ_EAGER_SHA_NAME portable)
  if(HARPQ_FAST_EAGER_SHA)
    if(NOT HARPQ_PACKET_CRYPTO)
      message(FATAL_ERROR "HARPQ_FAST_EAGER_SHA requires libcrypto with streaming EVP support")
    endif()
    target_sources(harpq_container PRIVATE src/fast_pack_digest.cpp)
    target_link_libraries(harpq_container PRIVATE ${HARPQ_PACKET_CRYPTO})
    target_compile_definitions(harpq_container PRIVATE HARPQ_FAST_EAGER_SHA=1)
    set(HARPQ_EAGER_SHA_NAME openssl)
  endif()
  target_include_directories(harpq_container SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
  target_compile_options(harpq_container PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(harpq_container PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_definitions(harpq_container PRIVATE _FILE_OFFSET_BITS=64)
  endif()
  if(BUILD_TESTING)
    find_package(Python3 3.11 COMPONENTS Interpreter REQUIRED)
    add_executable(harpq_base_residency_test tests/base_residency_test.cpp)
    target_link_libraries(harpq_base_residency_test PRIVATE HARPQ::native)
    add_test(NAME native.base_residency COMMAND harpq_base_residency_test)
    add_executable(harpq_weight_cache_policy_probe tests/weight_cache_policy_probe.cpp)
    target_link_libraries(harpq_weight_cache_policy_probe PRIVATE HARPQ::native)
    target_include_directories(harpq_weight_cache_policy_probe SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    target_compile_options(harpq_weight_cache_policy_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME native.weight_cache_policy COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/scripts/check_native_weight_cache.py --policy-probe $<TARGET_FILE:harpq_weight_cache_policy_probe>)
    set_tests_properties(native.weight_cache_policy PROPERTIES TIMEOUT 90)
    add_executable(harpq_container_probe tests/container_probe.cpp)
    target_link_libraries(harpq_container_probe PRIVATE HARPQ::container)
    target_include_directories(harpq_container_probe SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME native.container COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/scripts/check_native_container.py --probe $<TARGET_FILE:harpq_container_probe>)
    set_tests_properties(native.container PROPERTIES TIMEOUT 90)
    add_executable(harpq_chunked_container_probe tests/chunked_container_probe.cpp)
    target_link_libraries(harpq_chunked_container_probe PRIVATE HARPQ::container)
    target_include_directories(harpq_chunked_container_probe SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
    add_test(NAME native.chunk_container COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/scripts/check_native_chunks.py --probe $<TARGET_FILE:harpq_chunked_container_probe>
      --pack-hash ${HARPQ_EAGER_SHA_NAME})
    set_tests_properties(native.chunk_container PROPERTIES TIMEOUT 180)
  endif()
  add_library(harpq_packet_io STATIC
    src/packet_ring.cpp
    src/packet_io_posix.cpp
  )
  add_library(HARPQ::packet_io ALIAS harpq_packet_io)
  target_include_directories(harpq_packet_io
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:include>
  )
  target_compile_features(harpq_packet_io PUBLIC cxx_std_17)
  target_link_libraries(harpq_packet_io
    PUBLIC HARPQ::native
    PRIVATE Threads::Threads
  )
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_definitions(harpq_packet_io PRIVATE _FILE_OFFSET_BITS=64)
  endif()
  set_target_properties(harpq_packet_io PROPERTIES
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
  )
  target_compile_options(harpq_packet_io PRIVATE -Wall -Wextra -Wpedantic)

  if(HARPQ_HAS_IO_URING)
    add_library(harpq_direct_packet_io STATIC
      src/direct_packet_io_linux.cpp
    )
    add_library(HARPQ::direct_packet_io ALIAS harpq_direct_packet_io)
    target_include_directories(harpq_direct_packet_io
      PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    )
    target_compile_features(harpq_direct_packet_io PUBLIC cxx_std_17)
    target_link_libraries(harpq_direct_packet_io
      PUBLIC HARPQ::packet_io
      PRIVATE HARPQ::liburing
    )
    target_compile_definitions(harpq_direct_packet_io PRIVATE _FILE_OFFSET_BITS=64)
    set_target_properties(harpq_direct_packet_io PROPERTIES
      CXX_EXTENSIONS OFF
      POSITION_INDEPENDENT_CODE ON
    )
    target_compile_options(harpq_direct_packet_io PRIVATE -Wall -Wextra -Wpedantic)
  endif()
else()
  message(STATUS
    "HARP-Q packet I/O targets require POSIX pread and are disabled on this host")
endif()

if(BUILD_TESTING)
  add_test(NAME native.crc32c_benchmark_smoke COMMAND harpq_crc32c_benchmark --smoke)
  set_tests_properties(native.crc32c_benchmark_smoke PROPERTIES TIMEOUT 30)
  add_executable(harpq_native_tests tests/stage_codec_test.cpp)
  target_link_libraries(harpq_native_tests PRIVATE HARPQ::native)
  target_include_directories(harpq_native_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_features(harpq_native_tests PRIVATE cxx_std_17)
  add_test(NAME native.stage_codec COMMAND harpq_native_tests)

  add_executable(harpq_symmetric_progressive_test tests/symmetric_progressive_test.cpp)
  target_link_libraries(harpq_symmetric_progressive_test PRIVATE HARPQ::native)
  target_compile_features(harpq_symmetric_progressive_test PRIVATE cxx_std_17)
  add_test(NAME native.symmetric_progressive COMMAND harpq_symmetric_progressive_test)
  if(UNIX)
    add_test(NAME native.symmetric_progressive_py_parity COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/scripts/check_native_symmetric.py
      --probe $<TARGET_FILE:harpq_symmetric_progressive_test>)
    set_tests_properties(native.symmetric_progressive_py_parity PROPERTIES TIMEOUT 30)
  endif()

  if(UNIX)
    add_executable(harpq_packet_ring_test tests/packet_ring_test.cpp)
    target_link_libraries(harpq_packet_ring_test PRIVATE HARPQ::packet_io)
    target_compile_features(harpq_packet_ring_test PRIVATE cxx_std_17)
    add_test(NAME native.packet_ring COMMAND harpq_packet_ring_test)

    add_executable(harpq_packet_io_test tests/packet_io_test.cpp)
    target_link_libraries(harpq_packet_io_test PRIVATE HARPQ::packet_io)
    target_compile_features(harpq_packet_io_test PRIVATE cxx_std_17)
    add_test(NAME native.packet_io COMMAND harpq_packet_io_test)
  endif()

  if(HARPQ_HAS_IO_URING)
    add_executable(harpq_direct_packet_io_test tests/direct_packet_io_test.cpp)
    target_link_libraries(harpq_direct_packet_io_test
      PRIVATE HARPQ::direct_packet_io)
    target_compile_features(harpq_direct_packet_io_test PRIVATE cxx_std_17)
    add_test(NAME native.direct_packet_io COMMAND harpq_direct_packet_io_test)
    if(HARPQ_ENABLE_IO_URING STREQUAL "AUTO")
      set_tests_properties(native.direct_packet_io PROPERTIES
        SKIP_RETURN_CODE 77)
    endif()
  else()
    add_executable(harpq_io_uring_unavailable tests/io_uring_unavailable.cpp)
    target_compile_features(harpq_io_uring_unavailable PRIVATE cxx_std_17)
    add_test(NAME native.direct_packet_io COMMAND harpq_io_uring_unavailable)
    set_tests_properties(native.direct_packet_io PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  set_tests_properties(native.direct_packet_io PROPERTIES TIMEOUT 30)
endif()

# CUDA is an optional peer of the dependency-free CPU oracle.  CPU-only builds
# still register an explicit skipped CTest entry so a missing CUDA test cannot
# be mistaken for a passing one.
if(HARPQ_HAS_CUDA)
  add_subdirectory(cuda)
elseif(BUILD_TESTING)
  add_executable(harpq_cuda_unavailable tests/cuda_unavailable.cpp)
  target_compile_features(harpq_cuda_unavailable PRIVATE cxx_std_17)
  foreach(cuda_test IN ITEMS
      native.device_finite
      native.cuda_oracle
      native.progressive_gemv
      native.symmetric_progressive_cuda
      native.cuda_packet_ring
      native.h2d_smoke
      native.destination_benchmark_smoke
      native.symmetric_gemv_benchmark_smoke
      native.gemv_benchmark_smoke)
    add_test(NAME ${cuda_test} COMMAND harpq_cuda_unavailable)
    set_tests_properties(${cuda_test} PROPERTIES SKIP_RETURN_CODE 77)
  endforeach()
endif()
