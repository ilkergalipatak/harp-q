find_package(CUDAToolkit REQUIRED)

add_library(harpq_w4_fit SHARED EXCLUDE_FROM_ALL ../src/w4_fit.cu)
target_compile_features(harpq_w4_fit PRIVATE cuda_std_17)
set_target_properties(harpq_w4_fit PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
target_link_libraries(harpq_w4_fit PRIVATE CUDA::cudart)

add_library(harpq_w2_first SHARED EXCLUDE_FROM_ALL ../src/w2_first.cu)
add_library(harpq_v4_role SHARED EXCLUDE_FROM_ALL ../src/v4_role.cu)
target_compile_features(harpq_v4_role PRIVATE cuda_std_17)
set_target_properties(harpq_v4_role PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
target_link_libraries(harpq_v4_role PRIVATE CUDA::cudart)
add_library(harpq_funded_live SHARED EXCLUDE_FROM_ALL ../src/funded_live.cu)
target_compile_features(harpq_funded_live PRIVATE cuda_std_17)
set_target_properties(harpq_funded_live PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
target_link_libraries(harpq_funded_live PRIVATE CUDA::cudart)
add_library(harpq_wide_live SHARED EXCLUDE_FROM_ALL ../src/funded_live.cu)
target_compile_definitions(harpq_wide_live PRIVATE HARPQ_WIDE=1)
target_compile_features(harpq_wide_live PRIVATE cuda_std_17)
set_target_properties(harpq_wide_live PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
target_link_libraries(harpq_wide_live PRIVATE CUDA::cudart)
target_compile_features(harpq_w2_first PRIVATE cuda_std_17)
set_target_properties(harpq_w2_first PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
target_link_libraries(harpq_w2_first PRIVATE CUDA::cudart)

add_library(harpq_w2_exception SHARED EXCLUDE_FROM_ALL ../src/w2_exception.cu)
target_compile_features(harpq_w2_exception PRIVATE cuda_std_17)
set_target_properties(harpq_w2_exception PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
target_link_libraries(harpq_w2_exception PRIVATE CUDA::cudart)

add_library(harpq_gate_table SHARED EXCLUDE_FROM_ALL ../src/gate_table.cu)
target_compile_features(harpq_gate_table PRIVATE cuda_std_17)
set_target_properties(harpq_gate_table PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
target_link_libraries(harpq_gate_table PRIVATE CUDA::cudart)

add_library(harpq_mask_project SHARED EXCLUDE_FROM_ALL ../src/anchor_fused.cu)
target_compile_definitions(harpq_mask_project PRIVATE HARPQ_MB1=1)
target_compile_features(harpq_mask_project PRIVATE cuda_std_17)
set_target_properties(harpq_mask_project PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
target_link_libraries(harpq_mask_project PRIVATE CUDA::cudart)

add_library(harpq_base_inflate SHARED EXCLUDE_FROM_ALL ../src/base_inflate.cu)
target_compile_features(harpq_base_inflate PRIVATE cuda_std_17)
target_link_libraries(harpq_base_inflate PRIVATE CUDA::cudart)
set_target_properties(harpq_base_inflate PROPERTIES CUDA_RUNTIME_LIBRARY Shared)

add_library(harpq_marian_unpack SHARED EXCLUDE_FROM_ALL ../src/marian_unpack.cu)
target_compile_features(harpq_marian_unpack PRIVATE cuda_std_17)
target_link_libraries(harpq_marian_unpack PRIVATE CUDA::cudart)

# Experimental x86-64 Linux evidence worker. No runtime dependency for the library.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$" AND HARPQ_PACKET_CRYPTO)
  foreach(worker IN ITEMS harpq_granite_moe harpq_granite_full)
    add_executable(${worker} EXCLUDE_FROM_ALL ../src/granite_moe.cu ../../scripts/granite_ggml_budget.cpp)
    target_compile_features(${worker} PRIVATE cxx_std_17 cuda_std_17)
    if(worker STREQUAL "harpq_granite_full" AND HARPQ_GRANITE_TIGHT_FULL)
      target_compile_definitions(${worker} PRIVATE HARPQ_GRANITE_CAP_MIB=288)
    else()
      target_compile_definitions(${worker} PRIVATE HARPQ_GRANITE_CAP_MIB=320)
    endif()
    target_compile_options(${worker} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-msse4.2>)
    target_link_options(${worker} PRIVATE -Wl,--export-dynamic)
    set_target_properties(${worker} PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    target_link_libraries(${worker} PRIVATE CUDA::cudart CUDA::cuda_driver ${HARPQ_PACKET_CRYPTO} ${CMAKE_DL_LIBS})
  endforeach()
  target_compile_definitions(harpq_granite_full PRIVATE HARPQ_GRANITE_FULL=1)
  if(HARPQ_GRANITE_TERMINAL_WAIT)
    target_compile_definitions(harpq_granite_full PRIVATE HARPQ_GRANITE_TERMINAL_WAIT=1)
  endif()
  if(HARPQ_GRANITE_CONTEXT64)
    target_compile_definitions(harpq_granite_full PRIVATE HARPQ_GRANITE_CONTEXT64=1)
  endif()
  if(HARPQ_GRANITE_PHASES)
    target_compile_definitions(harpq_granite_full PRIVATE HARPQ_GRANITE_PHASES=1)
  endif()
  if(HARPQ_GRANITE_CONTEXT32)
    add_library(harpq_granite_causal64 SHARED EXCLUDE_FROM_ALL ../tests/granite_causal64.cu)
    target_include_directories(harpq_granite_causal64 PRIVATE ../src)
    target_compile_features(harpq_granite_causal64 PRIVATE cuda_std_17)
    set_target_properties(harpq_granite_causal64 PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    target_compile_definitions(harpq_granite_full PRIVATE HARPQ_GRANITE_CONTEXT32=1)
    if(HARPQ_GRANITE_ATTENTION32)
      target_compile_definitions(harpq_granite_full PRIVATE HARPQ_GRANITE_ATTENTION32=1)
    endif()
    add_executable(harpq_granite_vendor_witness EXCLUDE_FROM_ALL
      ../tests/granite_vendor_witness.cpp ../../scripts/granite_ggml_budget.cpp)
    target_compile_features(harpq_granite_vendor_witness PRIVATE cxx_std_17)
    target_compile_definitions(harpq_granite_vendor_witness PRIVATE
      HARPQ_GRANITE_CAP_MIB=$<IF:$<BOOL:${HARPQ_GRANITE_TIGHT_FULL}>,288,320>)
    target_link_options(harpq_granite_vendor_witness PRIVATE -Wl,--export-dynamic)
    target_link_libraries(harpq_granite_vendor_witness PRIVATE CUDA::cudart CUDA::cuda_driver ${CMAKE_DL_LIBS})
    add_executable(harpq_granite_compact_witness EXCLUDE_FROM_ALL ../tests/granite_vendor_witness.cpp
      ../tests/granite_compact_witness.cu ../../scripts/granite_ggml_budget.cpp)
    target_include_directories(harpq_granite_compact_witness PRIVATE ../src)
    target_compile_features(harpq_granite_compact_witness PRIVATE cxx_std_17 cuda_std_17)
    set_target_properties(harpq_granite_compact_witness PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    target_compile_definitions(harpq_granite_compact_witness PRIVATE HARPQ_GRANITE_COMPACT_WITNESS=1
      HARPQ_GRANITE_CAP_MIB=$<IF:$<BOOL:${HARPQ_GRANITE_TIGHT_FULL}>,288,320>)
    target_link_options(harpq_granite_compact_witness PRIVATE -Wl,--export-dynamic)
    target_link_libraries(harpq_granite_compact_witness PRIVATE CUDA::cudart CUDA::cuda_driver ${CMAKE_DL_LIBS})
  endif()
endif()

add_library(harpq_sym_gemv SHARED
  ../src/symmetric_progressive.cpp
  ../src/symmetric_progressive_gemv.cu
  ../src/symmetric_gemv_c_api.cu
)
target_include_directories(harpq_sym_gemv
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(harpq_sym_gemv PRIVATE cxx_std_17 cuda_std_17)
target_link_libraries(harpq_sym_gemv PRIVATE CUDA::cudart)
set_target_properties(harpq_sym_gemv PROPERTIES
  CXX_EXTENSIONS OFF
  CUDA_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
  CUDA_RUNTIME_LIBRARY Shared
)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  find_package(Threads REQUIRED)
  add_executable(harpq_run
    ../src/symmetric_progressive.cpp
    ../src/symmetric_progressive_gemv.cu
    ../tools/harpq_run.cu
  )
  target_include_directories(harpq_run PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include)
  target_compile_features(harpq_run PRIVATE cxx_std_17 cuda_std_17)
  target_compile_options(harpq_run PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-msse4.2>)
  target_link_libraries(harpq_run PRIVATE CUDA::cudart Threads::Threads)
  set_target_properties(harpq_run PROPERTIES
    CXX_EXTENSIONS OFF
    CUDA_EXTENSIONS OFF
    CUDA_RUNTIME_LIBRARY Shared
  )

  add_executable(harpq_run_moe
    ../src/symmetric_progressive.cpp
    ../src/symmetric_progressive_gemv.cu
    ../tools/harpq_run_moe.cu
  )
  target_include_directories(harpq_run_moe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include)
  target_compile_features(harpq_run_moe PRIVATE cxx_std_17 cuda_std_17)
  target_compile_options(harpq_run_moe PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-msse4.2>)
  target_link_libraries(harpq_run_moe PRIVATE CUDA::cudart Threads::Threads)
  set_target_properties(harpq_run_moe PROPERTIES
    CXX_EXTENSIONS OFF
    CUDA_EXTENSIONS OFF
    CUDA_RUNTIME_LIBRARY Shared
  )

  add_executable(harpq_run_gptoss
    ../src/symmetric_progressive.cpp
    ../src/symmetric_progressive_gemv.cu
    ../tools/harpq_run_gptoss.cu
  )
  target_include_directories(harpq_run_gptoss PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include)
  target_compile_features(harpq_run_gptoss PRIVATE cxx_std_17 cuda_std_17)
  target_compile_options(harpq_run_gptoss PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-msse4.2>)
  target_link_libraries(harpq_run_gptoss PRIVATE CUDA::cudart Threads::Threads)
  set_target_properties(harpq_run_gptoss PROPERTIES
    CXX_EXTENSIONS OFF
    CUDA_EXTENSIONS OFF
    CUDA_RUNTIME_LIBRARY Shared
  )

  add_executable(harpq_run_glm5
    ../src/symmetric_progressive.cpp
    ../src/symmetric_progressive_gemv.cu
    ../tools/harpq_run_glm5.cu
  )
  target_include_directories(harpq_run_glm5 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include)
  target_compile_features(harpq_run_glm5 PRIVATE cxx_std_17 cuda_std_17)
  target_compile_options(harpq_run_glm5 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-msse4.2>)
  target_link_libraries(harpq_run_glm5 PRIVATE CUDA::cudart Threads::Threads)
  set_target_properties(harpq_run_glm5 PROPERTIES
    CXX_EXTENSIONS OFF
    CUDA_EXTENSIONS OFF
    CUDA_RUNTIME_LIBRARY Shared
  )

  add_executable(harpq_run_dense_stream
    ../src/symmetric_progressive.cpp
    ../src/symmetric_progressive_gemv.cu
    ../tools/harpq_run_dense_stream.cu
  )
  target_include_directories(harpq_run_dense_stream PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include)
  target_compile_features(harpq_run_dense_stream PRIVATE cxx_std_17 cuda_std_17)
  target_compile_options(harpq_run_dense_stream PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-msse4.2>)
  target_link_libraries(harpq_run_dense_stream PRIVATE CUDA::cudart Threads::Threads)
  set_target_properties(harpq_run_dense_stream PROPERTIES
    CXX_EXTENSIONS OFF
    CUDA_EXTENSIONS OFF
    CUDA_RUNTIME_LIBRARY Shared
  )

  add_executable(harpq_run_dense_neuron
    ../src/symmetric_progressive.cpp
    ../src/symmetric_progressive_gemv.cu
    ../tools/harpq_run_dense_neuron.cu
  )
  target_include_directories(harpq_run_dense_neuron PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include)
  target_compile_features(harpq_run_dense_neuron PRIVATE cxx_std_17 cuda_std_17)
  target_compile_options(harpq_run_dense_neuron PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-msse4.2>)
  target_link_libraries(harpq_run_dense_neuron PRIVATE CUDA::cudart Threads::Threads)
  set_target_properties(harpq_run_dense_neuron PROPERTIES
    CXX_EXTENSIONS OFF
    CUDA_EXTENSIONS OFF
    CUDA_RUNTIME_LIBRARY Shared
  )
endif()

add_library(harpq_anchor_fused SHARED ../src/anchor_fused.cu)
target_compile_features(harpq_anchor_fused PRIVATE cuda_std_17)
target_link_libraries(harpq_anchor_fused PRIVATE CUDA::cudart)

# MC1 refinements are unsigned subcell indices, not HQRA signed digits.
add_library(harpq_mistral_cell_fused SHARED ../src/anchor_fused.cu)
target_compile_definitions(harpq_mistral_cell_fused PRIVATE HARPQ_MC1_ONLY=1)
target_compile_features(harpq_mistral_cell_fused PRIVATE cuda_std_17)
target_link_libraries(harpq_mistral_cell_fused PRIVATE CUDA::cudart)

# Independent opt-in MBL1 candidate. Do not change the pinned MC1 projection library.
add_library(harpq_mc1_band_gemv SHARED EXCLUDE_FROM_ALL ../src/mc1_band_gemv.cu)
target_compile_features(harpq_mc1_band_gemv PRIVATE cuda_std_17)
target_link_libraries(harpq_mc1_band_gemv PRIVATE CUDA::cudart)

add_library(harpq_k_fused SHARED ../src/k_fused.cu)
target_compile_features(harpq_k_fused PRIVATE cuda_std_17)
target_link_libraries(harpq_k_fused PRIVATE CUDA::cudart)

add_library(harpq_k_expand SHARED ../src/k_expand.cu)
target_compile_features(harpq_k_expand PRIVATE cuda_std_17)
target_link_libraries(harpq_k_expand PRIVATE CUDA::cudart)

if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 11.8)
  message(FATAL_ERROR "HARP-Q CUDA targets require CUDA toolkit 11.8 or newer")
endif()

if(NOT TARGET HARPQ::packet_io)
  message(FATAL_ERROR
    "HARP-Q CUDA packet-ring targets currently require POSIX packet I/O; "
    "configure with HARPQ_ENABLE_CUDA=OFF on unsupported hosts")
endif()

add_library(harpq_device_finite STATIC ../src/device_finite.cu)
target_compile_features(harpq_device_finite PUBLIC cxx_std_17 cuda_std_17)
target_link_libraries(harpq_device_finite PUBLIC CUDA::cudart)
set_target_properties(harpq_device_finite PROPERTIES
  CXX_EXTENSIONS OFF CUDA_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)

add_library(harpq_cuda_oracle STATIC
  ../src/cuda_oracle.cu
)
add_library(HARPQ::cuda_oracle ALIAS harpq_cuda_oracle)

target_include_directories(harpq_cuda_oracle
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(harpq_cuda_oracle PUBLIC cxx_std_17 cuda_std_17)
target_link_libraries(harpq_cuda_oracle
  PUBLIC
    HARPQ::native
    CUDA::cudart
    CUDA::cublas
)
set_target_properties(harpq_cuda_oracle PROPERTIES
  CXX_EXTENSIONS OFF
  CUDA_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
)

add_library(harpq_progressive_gemv STATIC
  ../src/progressive_gemv.cu
  ../src/symmetric_progressive_gemv.cu
)
add_library(HARPQ::progressive_gemv ALIAS harpq_progressive_gemv)
if(HARPQ_CANONICAL_PACKET)
  target_compile_definitions(harpq_progressive_gemv PRIVATE HARPQ_CANONICAL_PACKET=1)
endif()
if(HARPQ_WIDE_RESIDENT_W4)
  target_compile_definitions(harpq_progressive_gemv PRIVATE HARPQ_WIDE_RESIDENT_W4=1)
endif()
target_include_directories(harpq_progressive_gemv
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(harpq_progressive_gemv PUBLIC cxx_std_17 cuda_std_17)
target_link_libraries(harpq_progressive_gemv
  PUBLIC
    HARPQ::native
    CUDA::cudart
)
set_target_properties(harpq_progressive_gemv PROPERTIES
  CXX_EXTENSIONS OFF
  CUDA_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
)

add_library(harpq_cuda_packet_ring STATIC
  ../src/cuda_packet_ring.cpp
)
add_library(HARPQ::cuda_packet_ring ALIAS harpq_cuda_packet_ring)
target_include_directories(harpq_cuda_packet_ring
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(harpq_cuda_packet_ring PUBLIC cxx_std_17)
target_link_libraries(harpq_cuda_packet_ring
  PUBLIC
    HARPQ::packet_io
    CUDA::cudart
)
set_target_properties(harpq_cuda_packet_ring PROPERTIES
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
)

if(HARPQ_HAS_IO_URING)
  add_library(harpq_cached_chunk_session STATIC ../src/cached_chunk_session.cpp
    ../src/cached_chunk_execution.cpp ../src/device_projection_validation.cpp ../src/device_projection.cpp)
  target_link_libraries(harpq_cached_chunk_session PRIVATE CUDA::cuda_driver harpq_device_finite)
  add_library(HARPQ::cached_chunk_session ALIAS harpq_cached_chunk_session)
  target_compile_definitions(harpq_cached_chunk_session PRIVATE HARPQ_CACHED_CUDA=1)
  if(HARPQ_PARALLEL_EXTENT_AUTH)
    target_compile_definitions(harpq_cached_chunk_session PRIVATE HARPQ_PARALLEL_EXTENT_AUTH=1)
  endif()
  target_link_libraries(harpq_cached_chunk_session PUBLIC HARPQ::container HARPQ::cuda_direct_packet_io HARPQ::progressive_gemv)
  target_compile_options(harpq_cached_chunk_session PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(harpq_cached_chunk_session PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
  add_library(harpq_torch_projection SHARED ../src/torch_projection_bridge.cpp)
  if(HARPQ_TRACE_PACK_SUBMITS)
    target_sources(harpq_torch_projection PRIVATE ../benchmarks/trace_pack_submit.cpp)
    target_link_options(harpq_torch_projection PRIVATE -Wl,--wrap=io_uring_submit)
  endif()
  target_link_libraries(harpq_torch_projection PRIVATE HARPQ::cached_chunk_session)
  target_compile_options(harpq_torch_projection PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_library(harpq_cuda_direct_packet_io STATIC ../src/cuda_direct_packet_io.cpp)
  add_library(HARPQ::cuda_direct_packet_io ALIAS harpq_cuda_direct_packet_io)
  target_compile_features(harpq_cuda_direct_packet_io PUBLIC cxx_std_17)
  target_link_libraries(harpq_cuda_direct_packet_io
    PUBLIC HARPQ::cuda_packet_ring HARPQ::direct_packet_io)
  target_compile_options(harpq_cuda_direct_packet_io PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(harpq_cuda_direct_packet_io PROPERTIES
    CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
  add_library(harpq_container_gemv STATIC ../src/container_gemv.cpp)
  add_library(HARPQ::container_gemv ALIAS harpq_container_gemv)
  add_library(harpq_chunked_container_gemv STATIC ../src/chunked_container_gemv.cpp)
  add_library(HARPQ::chunked_container_gemv ALIAS harpq_chunked_container_gemv)
  target_link_libraries(harpq_chunked_container_gemv PUBLIC
    HARPQ::container HARPQ::cuda_direct_packet_io HARPQ::progressive_gemv)
  target_compile_options(harpq_chunked_container_gemv PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(harpq_chunked_container_gemv PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(harpq_container_gemv PUBLIC
    HARPQ::container HARPQ::cuda_direct_packet_io HARPQ::progressive_gemv)
  target_compile_options(harpq_container_gemv PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(harpq_container_gemv PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
  add_executable(harpq_transfer_benchmark ../benchmarks/transfer_benchmark.cpp)
  target_link_libraries(harpq_transfer_benchmark PRIVATE HARPQ::cuda_direct_packet_io)
  target_compile_options(harpq_transfer_benchmark PRIVATE -Wall -Wextra -Wpedantic)
  add_executable(harpq_chunk_benchmark ../benchmarks/chunk_benchmark.cpp)
  target_link_libraries(harpq_chunk_benchmark PRIVATE HARPQ::chunked_container_gemv)
  target_include_directories(harpq_chunk_benchmark SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../third_party)
  target_compile_options(harpq_chunk_benchmark PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_executable(harpq_weight_cache_benchmark ../benchmarks/weight_cache_benchmark.cpp)
  target_link_libraries(harpq_weight_cache_benchmark PRIVATE HARPQ::cached_chunk_session HARPQ::chunked_container_gemv)
  target_include_directories(harpq_weight_cache_benchmark SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../third_party)
  target_compile_options(harpq_weight_cache_benchmark PRIVATE -Wall -Wextra -Wpedantic -Werror)
  foreach(target IN ITEMS harpq_cuda_direct_packet_io harpq_cached_chunk_session harpq_chunked_container_gemv harpq_weight_cache_benchmark harpq_torch_projection)
    target_link_libraries(${target} PRIVATE harpq_cache_diagnostics)
  endforeach()
  if(BUILD_TESTING)
    add_executable(harpq_projection_boundary_test ../tests/device_projection_boundary_test.cpp)
    target_link_libraries(harpq_projection_boundary_test PRIVATE HARPQ::cached_chunk_session)
    add_test(NAME native.device_projection.boundary COMMAND harpq_projection_boundary_test)
    add_executable(harpq_device_projection_probe ../tests/device_projection_probe.cpp
      ../tests/device_projection_faults.cpp ../tests/device_projection_ledger.cpp)
    target_link_options(harpq_device_projection_probe PRIVATE -Wl,--wrap=cudaMalloc
      -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaMemcpy2DAsync -Wl,--wrap=cudaMemcpy -Wl,--wrap=cudaFree
      -Wl,--wrap=cudaHostRegister -Wl,--wrap=cudaHostUnregister
      -Wl,--wrap=cudaEventRecord -Wl,--wrap=cudaStreamWaitEvent
      -Wl,--wrap=_Znam -Wl,--wrap=_ZdaPv -Wl,--wrap=_ZdaPvm)
    target_link_libraries(harpq_device_projection_probe PRIVATE HARPQ::cached_chunk_session)
    target_include_directories(harpq_device_projection_probe SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../third_party)
    target_compile_options(harpq_device_projection_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME native.device_projection COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/scripts/check_native_device_projection.py --probe $<TARGET_FILE:harpq_device_projection_probe>)
    set_tests_properties(native.device_projection PROPERTIES TIMEOUT 240)
    add_executable(harpq_cached_chunk_probe ../tests/cached_chunk_probe.cpp)
    target_link_libraries(harpq_cached_chunk_probe PRIVATE harpq_cache_diagnostics)
    target_link_libraries(harpq_cached_chunk_probe PRIVATE HARPQ::cached_chunk_session)
    target_link_libraries(harpq_cached_chunk_probe PRIVATE HARPQ::chunked_container_gemv)
    target_include_directories(harpq_cached_chunk_probe SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../third_party)
    target_compile_definitions(harpq_cached_chunk_probe PRIVATE HARPQ_CACHED_CUDA=1)
    target_compile_options(harpq_cached_chunk_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_link_options(harpq_cached_chunk_probe PRIVATE -Wl,--wrap=cudaMalloc -Wl,--wrap=cudaFree
      -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaMemcpy
      -Wl,--wrap=io_uring_queue_init -Wl,--wrap=io_uring_queue_exit -Wl,--wrap=io_uring_submit
      -Wl,--wrap=cudaHostRegister -Wl,--wrap=cudaHostUnregister)
    add_test(NAME native.cached_chunk_lifetime COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/scripts/check_native_cached_lifetime.py --probe $<TARGET_FILE:harpq_cached_chunk_probe>)
    set_tests_properties(native.cached_chunk_lifetime PROPERTIES TIMEOUT 90)
    add_test(NAME native.cached_chunk_gemv COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/scripts/check_native_cached_gemv.py --probe $<TARGET_FILE:harpq_cached_chunk_probe>)
    set_tests_properties(native.cached_chunk_gemv PROPERTIES TIMEOUT 240)
    add_test(NAME native.compact_ram COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/scripts/check_compact_ram.py $<TARGET_FILE:harpq_cached_chunk_probe>)
    set_tests_properties(native.compact_ram PROPERTIES TIMEOUT 90)
    add_test(NAME native.stage_source COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/scripts/check_stage_source.py $<TARGET_FILE:harpq_cached_chunk_probe>)
    set_tests_properties(native.stage_source PROPERTIES TIMEOUT 90)
    add_test(NAME native.extent_reads COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/scripts/check_native_extents.py $<TARGET_FILE:harpq_cached_chunk_probe>)
    set_tests_properties(native.extent_reads PROPERTIES TIMEOUT 90)
    add_test(NAME native.extent_auth_integrity COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/scripts/check_parallel_auth.py $<TARGET_FILE:harpq_cached_chunk_probe>
      $<BOOL:${HARPQ_PARALLEL_EXTENT_AUTH}>)
    set_tests_properties(native.extent_auth_integrity PROPERTIES TIMEOUT 90)
    add_executable(harpq_chunked_container_gemv_probe ../tests/chunked_container_probe.cpp)
    target_link_libraries(harpq_chunked_container_gemv_probe PRIVATE harpq_cache_diagnostics)
    target_link_libraries(harpq_chunked_container_gemv_probe PRIVATE HARPQ::chunked_container_gemv)
    target_include_directories(harpq_chunked_container_gemv_probe SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../third_party)
    target_compile_definitions(harpq_chunked_container_gemv_probe PRIVATE HARPQ_CHUNK_GPU=1)
    add_test(NAME native.chunk_container_gemv COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/scripts/check_native_chunks.py --probe $<TARGET_FILE:harpq_chunked_container_gemv_probe> --gpu)
    set_tests_properties(native.chunk_container_gemv PROPERTIES TIMEOUT 240)
    add_executable(harpq_container_gemv_probe ../tests/container_probe.cpp)
    target_link_libraries(harpq_container_gemv_probe PRIVATE
      HARPQ::container_gemv)
    target_include_directories(harpq_container_gemv_probe SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../third_party)
    target_compile_options(harpq_container_gemv_probe PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_definitions(harpq_container_gemv_probe PRIVATE HARPQ_CONTAINER_GPU=1
      HARPQ_TEST_REQUIRE_CUDA=$<STREQUAL:${HARPQ_ENABLE_CUDA},ON>
      HARPQ_TEST_REQUIRE_IO=$<STREQUAL:${HARPQ_ENABLE_IO_URING},ON>)
    add_test(NAME native.container_gemv COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/scripts/check_native_container.py --probe $<TARGET_FILE:harpq_container_gemv_probe> --gpu)
    set_tests_properties(native.container_gemv PROPERTIES TIMEOUT 90 SKIP_RETURN_CODE 77)
    add_executable(harpq_streamed_gemv_test ../tests/streamed_gemv_test.cpp)
    target_link_libraries(harpq_streamed_gemv_test PRIVATE
      HARPQ::cuda_direct_packet_io HARPQ::progressive_gemv)
    target_compile_options(harpq_streamed_gemv_test PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_definitions(harpq_streamed_gemv_test PRIVATE
      HARPQ_TEST_REQUIRE_CUDA=$<STREQUAL:${HARPQ_ENABLE_CUDA},ON>
      HARPQ_TEST_REQUIRE_IO=$<STREQUAL:${HARPQ_ENABLE_IO_URING},ON>)
    add_test(NAME native.streamed_gemv COMMAND harpq_streamed_gemv_test)
    set_tests_properties(native.streamed_gemv PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77)
    add_executable(harpq_cuda_direct_packet_io_test ../tests/cuda_direct_packet_io_test.cpp)
    target_link_libraries(harpq_cuda_direct_packet_io_test PRIVATE HARPQ::cuda_direct_packet_io)
    target_compile_definitions(harpq_cuda_direct_packet_io_test PRIVATE
      HARPQ_TEST_REQUIRE_CUDA=$<STREQUAL:${HARPQ_ENABLE_CUDA},ON>
      HARPQ_TEST_REQUIRE_IO=$<STREQUAL:${HARPQ_ENABLE_IO_URING},ON>)
    add_test(NAME native.cuda_direct_packet_io COMMAND harpq_cuda_direct_packet_io_test)
    set_tests_properties(native.cuda_direct_packet_io PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77)
  endif()
endif()

add_executable(harpq_destination_benchmark ../benchmarks/destination_benchmark.cpp)
target_link_libraries(harpq_destination_benchmark PRIVATE HARPQ::cuda_packet_ring)
target_compile_options(harpq_destination_benchmark PRIVATE -Wall -Wextra -Wpedantic)

add_executable(harpq_h2d_benchmark
  ../benchmarks/h2d_benchmark.cu
)
target_compile_features(harpq_h2d_benchmark PRIVATE cxx_std_17 cuda_std_17)
target_link_libraries(harpq_h2d_benchmark PRIVATE CUDA::cudart)
set_target_properties(harpq_h2d_benchmark PROPERTIES
  CXX_EXTENSIONS OFF
  CUDA_EXTENSIONS OFF
)

add_executable(harpq_gemv_benchmark
  ../benchmarks/gemv_benchmark.cu
)
target_compile_features(harpq_gemv_benchmark PRIVATE cxx_std_17 cuda_std_17)
target_link_libraries(harpq_gemv_benchmark
  PRIVATE
    HARPQ::progressive_gemv
    CUDA::cudart
)
set_target_properties(harpq_gemv_benchmark PROPERTIES
  CXX_EXTENSIONS OFF
  CUDA_EXTENSIONS OFF
)

if(BUILD_TESTING)
  add_executable(harpq_device_finite_test ../tests/device_finite_test.cu)
  target_compile_features(harpq_device_finite_test PRIVATE cxx_std_17 cuda_std_17)
  target_link_libraries(harpq_device_finite_test PRIVATE harpq_device_finite)
  set_target_properties(harpq_device_finite_test PROPERTIES CXX_EXTENSIONS OFF CUDA_EXTENSIONS OFF)
  add_test(NAME native.device_finite COMMAND harpq_device_finite_test)
  set_tests_properties(native.device_finite PROPERTIES TIMEOUT 30)
  add_test(NAME native.destination_benchmark_smoke COMMAND harpq_destination_benchmark --smoke)
  set_tests_properties(native.destination_benchmark_smoke PROPERTIES TIMEOUT 30)
  add_executable(harpq_cuda_oracle_test
    ../tests/cuda_oracle_test.cu
  )
  target_include_directories(harpq_cuda_oracle_test
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/../tests
  )
  target_compile_features(harpq_cuda_oracle_test PRIVATE cxx_std_17 cuda_std_17)
  target_link_libraries(harpq_cuda_oracle_test PRIVATE HARPQ::cuda_oracle)
  set_target_properties(harpq_cuda_oracle_test PROPERTIES
    CXX_EXTENSIONS OFF
    CUDA_EXTENSIONS OFF
  )
  add_test(NAME native.cuda_oracle COMMAND harpq_cuda_oracle_test)

  add_executable(harpq_progressive_gemv_test
    ../tests/progressive_gemv_test.cu
  )
  target_include_directories(harpq_progressive_gemv_test
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/../tests
  )
  target_compile_features(
    harpq_progressive_gemv_test PRIVATE cxx_std_17 cuda_std_17)
  target_link_libraries(harpq_progressive_gemv_test
    PRIVATE
      HARPQ::progressive_gemv
      HARPQ::cuda_oracle
  )
  set_target_properties(harpq_progressive_gemv_test PROPERTIES
    CXX_EXTENSIONS OFF
    CUDA_EXTENSIONS OFF
  )
  add_test(NAME native.progressive_gemv COMMAND harpq_progressive_gemv_test)

  add_executable(harpq_symmetric_progressive_cuda_test
    ../tests/symmetric_progressive_cuda_test.cu
  )
  target_compile_features(
    harpq_symmetric_progressive_cuda_test PRIVATE cxx_std_17 cuda_std_17)
  target_link_libraries(harpq_symmetric_progressive_cuda_test
    PRIVATE HARPQ::progressive_gemv
  )
  set_target_properties(harpq_symmetric_progressive_cuda_test PROPERTIES
    CXX_EXTENSIONS OFF
    CUDA_EXTENSIONS OFF
  )
  add_test(NAME native.symmetric_progressive_cuda COMMAND harpq_symmetric_progressive_cuda_test)

  add_executable(harpq_cuda_packet_ring_test
    ../tests/cuda_packet_ring_test.cpp
  )
  target_compile_features(harpq_cuda_packet_ring_test PRIVATE cxx_std_17)
  target_link_libraries(harpq_cuda_packet_ring_test
    PRIVATE HARPQ::cuda_packet_ring)
  set_target_properties(harpq_cuda_packet_ring_test PROPERTIES
    CXX_EXTENSIONS OFF
  )
  add_test(NAME native.cuda_packet_ring COMMAND harpq_cuda_packet_ring_test)
  set_tests_properties(native.cuda_packet_ring PROPERTIES TIMEOUT 30)

  add_test(
    NAME native.h2d_smoke
    COMMAND harpq_h2d_benchmark
      --bytes 1048576
      --warmup 2
      --iterations 5
      --json
  )
  set_tests_properties(native.h2d_smoke PROPERTIES TIMEOUT 30)

  add_executable(harpq_symmetric_gemv_benchmark
    ../benchmarks/symmetric_gemv_benchmark.cu
  )
  target_compile_features(
    harpq_symmetric_gemv_benchmark PRIVATE cxx_std_17 cuda_std_17)
  target_link_libraries(harpq_symmetric_gemv_benchmark
    PRIVATE
      HARPQ::progressive_gemv
      CUDA::cublas
  )
  set_target_properties(harpq_symmetric_gemv_benchmark PROPERTIES
    CXX_EXTENSIONS OFF
    CUDA_EXTENSIONS OFF
  )

  add_test(
    NAME native.symmetric_gemv_benchmark_smoke
    COMMAND harpq_symmetric_gemv_benchmark --smoke
  )
  set_tests_properties(native.symmetric_gemv_benchmark_smoke PROPERTIES TIMEOUT 30)

  add_test(
    NAME native.gemv_benchmark_smoke
    COMMAND harpq_gemv_benchmark
      --rows 257
      --columns 513
      --tile 128
      --group 128
      --prefix 2
      --warmup 1
      --iterations 5
      --repeats 3
      --json
  )
  set_tests_properties(native.gemv_benchmark_smoke PROPERTIES TIMEOUT 30)

  if(HARPQ_ENABLE_CUDA STREQUAL "AUTO")
    set_tests_properties(
      native.cuda_oracle
      native.progressive_gemv
      native.symmetric_progressive_cuda
      native.cuda_packet_ring
      native.h2d_smoke
      native.destination_benchmark_smoke
      native.symmetric_gemv_benchmark_smoke
      native.gemv_benchmark_smoke
      PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()
