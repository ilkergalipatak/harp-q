include(GNUInstallDirs)
find_package(Threads REQUIRED)

set(_HARPQ_X86_SIMD_FLAGS "")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
  set(_HARPQ_X86_SIMD_FLAGS "-msse4.2")
endif()

# ---------------------------------------------------------------------------
# 1. Portable C++17 CPU core library (progressive codec + CRC32C)
# ---------------------------------------------------------------------------
add_library(harpq_core STATIC
  src/stage_codec.cpp
  src/symmetric_progressive.cpp
)
target_include_directories(harpq_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
set_target_properties(harpq_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(harpq_core PRIVATE -O3 -Wall -Wextra ${_HARPQ_X86_SIMD_FLAGS})

# ---------------------------------------------------------------------------
# 2. CUDA progressive GEMV/MMA library & standalone streaming LLM engines
# ---------------------------------------------------------------------------
if(HARPQ_HAS_CUDA)
  set(_HARPQ_CUDA_HOST_FLAGS "-Wall,-Wextra")
  if(_HARPQ_X86_SIMD_FLAGS)
    set(_HARPQ_CUDA_HOST_FLAGS "${_HARPQ_CUDA_HOST_FLAGS},${_HARPQ_X86_SIMD_FLAGS}")
  endif()

  # Core CUDA progressive GEMV + pipelined MMA object library (reused across all engines)
  add_library(harpq_cuda_kernels OBJECT
    src/symmetric_progressive.cpp
    src/symmetric_progressive_gemv.cu
  )
  target_include_directories(harpq_cuda_kernels PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
  set_target_properties(harpq_cuda_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_options(harpq_cuda_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra ${_HARPQ_X86_SIMD_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xcompiler=${_HARPQ_CUDA_HOST_FLAGS}>
  )

  # Shared C-API library (used by harpq pack & hardware SSE4.2 CRC32C verifier)
  add_library(harpq_sym_gemv SHARED
    $<TARGET_OBJECTS:harpq_cuda_kernels>
    src/symmetric_gemv_c_api.cu
  )
  target_include_directories(harpq_sym_gemv PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_compile_options(harpq_sym_gemv PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xcompiler=${_HARPQ_CUDA_HOST_FLAGS}>
  )
  if(HARPQ_STATIC_CUDART)
    set_target_properties(harpq_sym_gemv PROPERTIES CUDA_RUNTIME_LIBRARY Static)
  endif()

  # Helper to define each standalone zero-Host-RAM-mirror CUDA engine
  function(harpq_add_cuda_engine target_name source_file)
    add_executable(${target_name}
      $<TARGET_OBJECTS:harpq_cuda_kernels>
      ${source_file}
    )
    target_include_directories(${target_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(${target_name} PRIVATE Threads::Threads)
    target_compile_options(${target_name} PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xcompiler=${_HARPQ_CUDA_HOST_FLAGS},-pthread>
    )
    if(HARPQ_STATIC_CUDART)
      set_target_properties(${target_name} PROPERTIES CUDA_RUNTIME_LIBRARY Static)
    endif()
  endfunction()

  harpq_add_cuda_engine(harpq_run              engines/harpq_run.cu)
  harpq_add_cuda_engine(harpq_run_dense_stream engines/harpq_run_dense_stream.cu)
  harpq_add_cuda_engine(harpq_run_moe          engines/harpq_run_moe.cu)
  harpq_add_cuda_engine(harpq_run_gptoss       engines/harpq_run_gptoss.cu)
  harpq_add_cuda_engine(harpq_run_glm5         engines/harpq_run_glm5.cu)

  set(_HARPQ_INSTALL_ENGINES
    harpq_run
    harpq_run_dense_stream
    harpq_run_moe
    harpq_run_gptoss
    harpq_run_glm5
  )

  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    harpq_add_cuda_engine(harpq_run_dense_neuron engines/harpq_run_dense_neuron.cu)
    list(APPEND _HARPQ_INSTALL_ENGINES harpq_run_dense_neuron)
  else()
    message(STATUS "Skipping harpq_run_dense_neuron (requires Linux io_uring)")
  endif()

  if(BUILD_TESTING)
    harpq_add_cuda_engine(harpq_symmetric_progressive_cuda_test tests/symmetric_progressive_cuda_test.cu)
    add_test(NAME harpq_symmetric_progressive_cuda_test COMMAND harpq_symmetric_progressive_cuda_test)
  endif()

  install(TARGETS harpq_sym_gemv ${_HARPQ_INSTALL_ENGINES}
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  )
endif()

install(TARGETS harpq_core ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(DIRECTORY include/harpq DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
