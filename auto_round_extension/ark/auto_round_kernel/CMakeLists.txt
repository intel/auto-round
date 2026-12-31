cmake_minimum_required(VERSION 3.5...3.31)
project(ark LANGUAGES CXX)

option(ARK_XPU "Build XPU kernels" OFF)
option(ARK_UT "Build XPU kernels UT" OFF)
option(ARK_RESCALE "Experimental" OFF)
option(ARK_SPARSE_BF16_ONLY "Temporary: build only the BF16 sparse SDPA benchmark binding" OFF)
set(ARK_SPARSE_SCHEDULE_BARRIER_PERIOD 1 CACHE STRING
    "Benchmark knob: synchronize the scheduled sparse mainloop every N rounds (0 disables)")
if(ARK_XPU)
  option(ARK_DNNL "Build oneDNN-backed kernels" OFF)
  option(ARK_JOINT_MATRIX "Build BestLA joint_matrix S8 backend" OFF)
  set(ARK_MXFP_BDPAS_CUTLASS_DIR "" CACHE PATH "Optional CUTLASS tree containing Xe BDPAS block-scaled grouped GEMM headers")
else()
  option(ARK_DNNL "Build oneDNN-backed kernels" ON)
endif()

# ARK_SYCL_TLA defaults to ON when ARK_XPU is enabled
if(ARK_XPU AND NOT DEFINED ARK_SYCL_TLA)
  set(ARK_SYCL_TLA ON CACHE BOOL "Build SYCL TLA (auto-enabled with ARK_XPU)")
else()
  option(ARK_SYCL_TLA "Build SYCL TLA" OFF)
endif()

if(ARK_SYCL_TLA AND NOT ARK_XPU)
  message(FATAL_ERROR "ARK_SYCL_TLA requires ARK_XPU=ON")
endif()

if(ARK_XPU AND NOT ARK_DNNL AND NOT ARK_SYCL_TLA)
  message(FATAL_ERROR "XPU build requires ARK_SYCL_TLA=ON or ARK_DNNL=ON")
endif()

if(ARK_SPARSE_BF16_ONLY AND (NOT ARK_XPU OR NOT ARK_SYCL_TLA))
  message(FATAL_ERROR "ARK_SPARSE_BF16_ONLY requires ARK_XPU=ON and ARK_SYCL_TLA=ON")
endif()

if(ARK_SPARSE_BF16_ONLY)
  message(WARNING "ARK_SPARSE_BF16_ONLY is a temporary benchmark-only build: production bindings and non-BF16 sparse kernels are disabled")
endif()

if(ARK_XPU AND NOT ARK_SYCL_TLA AND NOT ARK_JOINT_MATRIX)
  message(FATAL_ERROR "XPU S8 WOQ requires ARK_SYCL_TLA=ON unless ARK_JOINT_MATRIX=ON")
endif()

include(FetchContent)
FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v3.0.1
)
FetchContent_MakeAvailable(pybind11)

include(FindOpenMP)

set(BTLA_ENABLE_OPENMP ON CACHE BOOL "BesTLA enable compiling OpenMP threading")

set(libs)

if(ARK_DNNL)
  set(ARK_DNNL_BUILD_SOURCE ON CACHE BOOL "Build oneDNN from source" FORCE)
  FetchContent_Declare(
      dnnl
      GIT_REPOSITORY https://github.com/uxlfoundation/oneDNN.git
      GIT_TAG v3.10.2
  )
  list(APPEND libs dnnl)
  set(DNNL_LIBRARY_TYPE "STATIC" CACHE INTERNAL "")
  set(DNNL_ENABLE_PRIMITIVE "MATMUL;ELTWISE;REDUCTION;REORDER" CACHE STRING "oneDNN primitives used by ARK production code")
  set(DNNL_BUILD_EXAMPLES OFF CACHE INTERNAL "")
  set(DNNL_BUILD_TESTS OFF CACHE INTERNAL "")
  set(DNNL_BUILD_DOC OFF CACHE INTERNAL "")
  set(ONEDNN_BUILD_GRAPH OFF CACHE INTERNAL "")
  set(ONEDNN_ENABLE_WORKLOAD "INFERENCE" CACHE INTERNAL "")
endif()

if(ARK_XPU)
    if(ARK_DNNL)
      set(DNNL_CPU_RUNTIME "NONE" CACHE INTERNAL "")
      set(DNNL_GPU_RUNTIME "SYCL" CACHE INTERNAL "")
      FetchContent_MakeAvailable(dnnl)
    endif()
    set(BTLA_SYCL ON CACHE BOOL "BesTLA with SYCL")
    set(PY_NAME auto_round_kernel_xpu)
    set(ARK_TYPE ARK_XPU)
    find_package(IntelSYCL REQUIRED)
    list(APPEND libs IntelSYCL::SYCL_CXX)
else()
    if(ARK_DNNL)
      set(DNNL_CPU_RUNTIME "OMP" CACHE INTERNAL "")
      set(DNNL_CPU_THREADING_RUNTIME "OMP")
      set(DNNL_GPU_RUNTIME "NONE" CACHE INTERNAL "")
      FetchContent_MakeAvailable(dnnl)
    endif()
    set(BTLA_SYCL OFF CACHE BOOL "BesTLA without SYCL")
    set(PY_NAME auto_round_kernel_cpu)
    set(ARK_TYPE ARK_CPU)
endif()

add_subdirectory(bestla)
if(MSVC)
    target_compile_options(bestla INTERFACE /w)
else()
    target_compile_options(bestla INTERFACE -w)
endif()
list(APPEND libs bestla)

if(ARK_SPARSE_BF16_ONLY)
    # Temporary fast-iteration target: do not compile the production bindings,
    # dense SDPA, INT8 SAGE, MoE, or the generated dense GEMM families.
    set(SRCS
        ${CMAKE_CURRENT_SOURCE_DIR}/sparse_bf16_bench.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/sdpa_sparse_sdpa.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/sparse_execution_schedule.cpp
    )
else()
    file(GLOB SRCS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
    list(FILTER SRCS EXCLUDE REGEX "/sparse_bf16_bench\\.cpp$")
    if(NOT ARK_XPU OR NOT ARK_SYCL_TLA)
      list(REMOVE_ITEM SRCS ${CMAKE_CURRENT_SOURCE_DIR}/sycl_tla_moe_prefill_hmt_mxfp4_mxfp4.cpp)
    endif()
    if(NOT ARK_XPU)
        list(APPEND SRCS
            ${CMAKE_CURRENT_SOURCE_DIR}/ark/cpu/mha_dense.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/ark/cpu/sdpa.cpp
        )
    endif()
endif()
set(SDPA_GENERATED_SRCS)
set(SDPA_KERNEL_DECLARATIONS)
set(SDPA_SPARSE_KERNEL_DECLARATIONS)
set(SYCL_TLA_GENERATED_SRCS)

include_directories(wrapper/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# Build flash_attn_wrapper as a separate static library with sycl-tla flags
if(ARK_XPU AND ARK_SYCL_TLA)
  # Fetch sycl-tla headers (header-only, don't build)
  set(SYCL_TLA_GIT_REPOSITORY "https://github.com/intel/sycl-tla.git" CACHE STRING "sycl-tla git repository")
  set(SYCL_TLA_GIT_TAG "a272068a5561e9937e3ff425fd58f73aa9ecaec9" CACHE STRING "sycl-tla git tag/commit")

  FetchContent_Declare(
    sycl_tla
    GIT_REPOSITORY ${SYCL_TLA_GIT_REPOSITORY}
    GIT_TAG ${SYCL_TLA_GIT_TAG}
  )

  # Map target to device name for -Xs flag
  set(DPCPP_SYCL_TARGET "intel_gpu_bmg_g21" CACHE STRING "SYCL target (intel_gpu_pvc, intel_gpu_bmg_g31, intel_gpu_bmg_g21)")

  if(DPCPP_SYCL_TARGET STREQUAL "intel_gpu_bmg_g21")
    set(SYCL_DEVICE_NAME "bmg-g21")
  elseif(DPCPP_SYCL_TARGET STREQUAL "intel_gpu_bmg_g31")
    set(SYCL_DEVICE_NAME "bmg-g31")
  elseif(DPCPP_SYCL_TARGET STREQUAL "bmg")
    set(SYCL_DEVICE_NAME "bmg-g21,bmg-g31")
  elseif(DPCPP_SYCL_TARGET STREQUAL "intel_gpu_cri" OR DPCPP_SYCL_TARGET STREQUAL "cri")
    set(SYCL_DEVICE_NAME "cri")
  elseif(DPCPP_SYCL_TARGET STREQUAL "intel_gpu_pvc" OR DPCPP_SYCL_TARGET STREQUAL "pvc")
    set(SYCL_DEVICE_NAME "pvc")
  else()
    set(SYCL_DEVICE_NAME "${DPCPP_SYCL_TARGET}")
  endif()

  # Link flags for sycl-tla (applied to final module)
  set(SYCL_TLA_LINK_FLAGS
    -fsycl
    -fsycl-targets=spir64
    "-Xs" "-device ${SYCL_DEVICE_NAME}"
    -Xspirv-translator
    "-spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate")

  set(CUTLASS_ENABLE_SYCL ON)
  set(CUTLASS_ENABLE_BENCHMARKS OFF)
  set(CUTLASS_ENABLE_EXAMPLES OFF)
  set(CUTLASS_ENABLE_TESTS OFF)
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
  set(CUTLASS_ENABLE_LIBRARY OFF)
  set(CUTLASS_ENABLE_TOOLS OFF)
  set(CUTLASS_ENABLE_GDC_FOR_SM100_DEFAULT
      OFF
      CACHE BOOL "DISABLE CUDA")
  FetchContent_MakeAvailable(sycl_tla)

  set(_sycl_tla_include_dirs
    ${CUTLASS_DIR}/include
    ${CUTLASS_DIR}/applications
    ${CUTLASS_DIR}/applications/flash_attention_v2
    ${CUTLASS_DIR}/tools/util/include
    ${CUTLASS_DIR}/examples/common
    ${CUTLASS_DIR}/examples/06_bmg_flash_attention
    ${CUTLASS_DIR}/examples/12_bmg_moe_gemm_cute_interface
  )
  include(${CMAKE_CURRENT_LIST_DIR}/sdpa_generation.cmake)
  if(NOT ARK_SPARSE_BF16_ONLY)
    include(${CMAKE_CURRENT_LIST_DIR}/sycl_tla_generation.cmake)
  endif()
endif()

pybind11_add_module(${PY_NAME} ${SRCS} ${HEADERS} ${SDPA_GENERATED_SRCS} ${SYCL_TLA_GENERATED_SRCS})
target_compile_features(${PY_NAME} PRIVATE cxx_std_17)
target_compile_definitions(${PY_NAME} PRIVATE PY_NAME=${PY_NAME} ${ARK_TYPE}=1)
if(ARK_DNNL)
  target_compile_definitions(${PY_NAME} PRIVATE ARK_DNNL=1)
endif()

if(ARK_XPU AND ARK_JOINT_MATRIX)
  target_compile_definitions(${PY_NAME} PRIVATE ARK_JOINT_MATRIX=1)
endif()

if(ARK_RESCALE)
    target_compile_definitions(${PY_NAME} PRIVATE ARK_RESCALE=1)
endif()

if(ARK_SPARSE_BF16_ONLY)
  target_compile_definitions(${PY_NAME} PRIVATE ARK_SPARSE_BF16_ONLY=1)
endif()

target_compile_definitions(${PY_NAME} PRIVATE
  ARK_SPARSE_SCHEDULE_BARRIER_PERIOD=${ARK_SPARSE_SCHEDULE_BARRIER_PERIOD})

if(ARK_XPU AND ARK_SYCL_TLA)
  target_compile_definitions(
    ${PY_NAME}
    PRIVATE
      ARK_SYCL_TLA=1
      CUTLASS_ENABLE_SYCL=1
      SYCL_INTEL_TARGET=1
      ARK_SYCL_TARGET_NAME="${DPCPP_SYCL_TARGET}"
  )
  if(ARK_MXFP_BDPAS_CUTLASS_DIR)
    if(NOT EXISTS "${ARK_MXFP_BDPAS_CUTLASS_DIR}/include/cutlass/gemm/collective/xe_array_mma_blockscaled_native.hpp")
      message(FATAL_ERROR "ARK_MXFP_BDPAS_CUTLASS_DIR must point to a CUTLASS tree with Xe block-scaled grouped GEMM headers")
    endif()
    target_compile_definitions(${PY_NAME} PRIVATE ARK_MXFP_BDPAS_CUTLASS=1)
    set_source_files_properties(
      ${CMAKE_CURRENT_SOURCE_DIR}/sycl_tla_moe_prefill_mxfp8_mxfp4_bdpas.cpp
      PROPERTIES
        COMPILE_DEFINITIONS "__SYCL_TARGET_INTEL_GPU_CRI__;SYCL_INTEL_TARGET;CUTLASS_ENABLE_SYCL;CUTE_ENABLE_XE_BLOCK_2D_ASSERT"
        COMPILE_OPTIONS "-std=c++17;-DCUTLASS_VERSIONS_GENERATED;-I${ARK_MXFP_BDPAS_CUTLASS_DIR}/include;-I${ARK_MXFP_BDPAS_CUTLASS_DIR}/build/include;-I${ARK_MXFP_BDPAS_CUTLASS_DIR}/tools/util/include")
  endif()
  target_include_directories(${PY_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/wrapper/include)
  target_include_directories(${PY_NAME} PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated/sdpa)
  if(ARK_ONEMKL_INSTALL_DIR AND EXISTS "${ARK_ONEMKL_INSTALL_DIR}/include")
    target_include_directories(${PY_NAME} SYSTEM PRIVATE "${ARK_ONEMKL_INSTALL_DIR}/include")
  endif()
  # sycl-tla may provision oneMKL through an ExternalProject. Wire its staged
  # headers into this module directly so parallel builds do not compile before
  # oneMKL has been downloaded and installed.
  if(TARGET onemkl_project)
    add_dependencies(${PY_NAME} onemkl_project)
    target_include_directories(${PY_NAME} SYSTEM PRIVATE ${CMAKE_BINARY_DIR}/deps/oneMKL/include)
  elseif(TARGET MKL::MKL)
    target_link_libraries(${PY_NAME} PRIVATE MKL::MKL)
    if(DEFINED ENV{MKLROOT} AND EXISTS "$ENV{MKLROOT}/include")
      target_include_directories(${PY_NAME} SYSTEM PRIVATE "$ENV{MKLROOT}/include")
    endif()
  endif()
  # Use SYSTEM include directories for sycl-tla to suppress warnings/errors from third-party headers
  # (e.g., std::common_type specialization issues in traits.hpp)
  foreach(_inc_dir IN LISTS _sycl_tla_include_dirs)
    if(EXISTS "${_inc_dir}")
      target_include_directories(${PY_NAME} SYSTEM PRIVATE "${_inc_dir}")
    endif()
  endforeach()
  target_compile_options(${PY_NAME} PRIVATE -fsycl -fno-sycl-instrument-device-code)
  target_link_options(${PY_NAME} PRIVATE ${SYCL_TLA_LINK_FLAGS})
endif()
target_link_libraries(${PY_NAME} PRIVATE ${libs})

if(ARK_UT)
    set(TEST_NAME test_${ARK_TYPE})
    set(TEST_SRCS wrapper/test/test_main.cpp)
    if(ARK_XPU AND ARK_SYCL_TLA)
      list(APPEND TEST_SRCS sdpa.cpp)
      list(APPEND TEST_SRCS ${SDPA_GENERATED_SRCS})
    endif()
    add_executable(${TEST_NAME} ${TEST_SRCS})
    target_compile_features(${TEST_NAME} PRIVATE cxx_std_17)
    target_compile_definitions(${TEST_NAME} PRIVATE ${ARK_TYPE}=1)
    target_include_directories(${TEST_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/wrapper/include)
    if(ARK_XPU AND ARK_SYCL_TLA)
      target_compile_definitions(${TEST_NAME} PRIVATE ARK_SYCL_TLA=1 CUTLASS_ENABLE_SYCL=1 SYCL_INTEL_TARGET=1)
      target_include_directories(${TEST_NAME} PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated/sdpa)
      if(TARGET onemkl_project)
        add_dependencies(${TEST_NAME} onemkl_project)
        target_include_directories(${TEST_NAME} SYSTEM PRIVATE ${CMAKE_BINARY_DIR}/deps/oneMKL/include)
      elseif(TARGET MKL::MKL)
        target_link_libraries(${TEST_NAME} PRIVATE MKL::MKL)
        if(DEFINED ENV{MKLROOT} AND EXISTS "$ENV{MKLROOT}/include")
          target_include_directories(${TEST_NAME} SYSTEM PRIVATE "$ENV{MKLROOT}/include")
        endif()
      endif()
      foreach(_inc_dir IN LISTS _sycl_tla_include_dirs)
        if(EXISTS "${_inc_dir}")
          target_include_directories(${TEST_NAME} SYSTEM PRIVATE "${_inc_dir}")
        endif()
      endforeach()
      target_compile_options(${TEST_NAME} PRIVATE -fsycl -fno-sycl-instrument-device-code)
      target_link_options(${TEST_NAME} PRIVATE ${SYCL_TLA_LINK_FLAGS})
    endif()
    if(ARK_DNNL)
      target_compile_definitions(${TEST_NAME} PRIVATE ARK_DNNL=1)
    endif()
    if(ARK_XPU AND ARK_JOINT_MATRIX)
      target_compile_definitions(${TEST_NAME} PRIVATE ARK_JOINT_MATRIX=1)
    endif()
    target_link_libraries(${TEST_NAME} PRIVATE ${libs})
endif()
