cmake_minimum_required(VERSION 3.28)

project(rtx3080_cuda135_kernels LANGUAGES CXX CUDA)

# Require C++20 and CUDA 20 for CUDA 13.5 headers (including cuda_tile.h compatibility)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

find_package(CUDAToolkit REQUIRED)

option(RTX3080_ENABLE_VOLTA_V100 "Allow CUDA 12.8+ legacy build targeting Volta V100 (sm_70)" OFF)
option(RTX3080_INCLUDE_SERVER_T4 "Include Turing T4 (sm_75) server GPU in CUDA 13.5 fatbin" ON)
option(RTX3080_INCLUDE_HOST_BLACKWELL "Include sm_120a in fatbin for Blackwell RTX 50-series" ON)
option(RTX3080_USE_FAST_MATH "Enable --use_fast_math for non-reference compute kernels" OFF)

if(RTX3080_ENABLE_VOLTA_V100)
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0")
        message(FATAL_ERROR
            "Volta V100 (sm_70) was removed in CUDA 13.0+. "
            "Use CUDA 12.8 (e.g. -DCMAKE_CUDA_COMPILER=.../CUDA/v12.8/bin/nvcc.exe) with -DRTX3080_ENABLE_VOLTA_V100=ON.")
    endif()
    set(RTX3080_TARGET_ARCHS "70-real;75-real;86-real;86-virtual")
else()
    if(CUDAToolkit_VERSION VERSION_LESS "13.5")
        message(FATAL_ERROR
            "CUDA Toolkit 13.5+ is required, found ${CUDAToolkit_VERSION}. "
            "Run scripts/use-cuda135.ps1, pass -DCMAKE_CUDA_COMPILER=<path-to-v13.5/bin/nvcc.exe>, "
            "or enable -DRTX3080_ENABLE_VOLTA_V100=ON with CUDA 12.8 for V100.")
    endif()

    set(RTX3080_TARGET_ARCHS "86-real;86-virtual")
    if(RTX3080_INCLUDE_SERVER_T4)
        list(PREPEND RTX3080_TARGET_ARCHS "75-real")
    endif()
    if(RTX3080_INCLUDE_HOST_BLACKWELL)
        # 120a-real unlocks native Blackwell FP4 (e2m1x2) conversion instructions on RTX 5060 Ti
        list(APPEND RTX3080_TARGET_ARCHS "120a-real")
    endif()
endif()

message(STATUS "Configured CUDA Toolkit: ${CUDAToolkit_VERSION} (${CMAKE_CUDA_COMPILER})")
set(CMAKE_CUDA_ARCHITECTURES "${RTX3080_TARGET_ARCHS}" CACHE STRING "CUDA target architectures" FORCE)
message(STATUS "Target CUDA Architectures: ${RTX3080_TARGET_ARCHS}")

# Common CUDA 13.5 + Ampere (sm_86) kernel optimization flags
set(RTX3080_CUDA_FLAGS
    --expt-relaxed-constexpr
    --generate-line-info
    -Xptxas=-v,-warn-spills,-warn-lmem-usage
    -Xfatbin=-compress-all
)

if(RTX3080_USE_FAST_MATH)
    list(APPEND RTX3080_CUDA_FLAGS --use_fast_math)
endif()

set(RTX3080_PTX_HOST_FLAGS)
if(MSVC)
    set(RTX3080_HOST_WARN_FLAGS /W4 /WX /permissive- /utf-8)
    list(APPEND RTX3080_CUDA_FLAGS -Xcompiler=/W4,/utf-8,/permissive-)
    list(APPEND RTX3080_PTX_HOST_FLAGS -Xcompiler=/utf-8)
else()
    set(RTX3080_HOST_WARN_FLAGS -Wall -Wextra -Wpedantic -Werror)
    list(APPEND RTX3080_CUDA_FLAGS -Xcompiler=-Wall,-Wextra)
endif()

# Custom PTX commands must use the same explicitly selected host compiler as
# normal CUDA targets, while preserving nvcc's default when none was selected.
if(CMAKE_CUDA_HOST_COMPILER)
    list(APPEND RTX3080_PTX_HOST_FLAGS -ccbin "${CMAKE_CUDA_HOST_COMPILER}")
endif()

add_library(rtx3080_kernels STATIC
    src/gemm_ampere_wmma_async.cu
    src/gemm_ampere_fp16acc_promoted.cu
    src/gemm_ampere_evo_swizzle.cu
    src/gemm_ampere_evo_v2.cu
    src/gemm_ampere_ptx_ldmatrix_xor.cu
    src/memory_bound_ampere.cu
    src/warp_compute_cuda135.cu
    src/w4a16_gemm_ampere.cu
    src/flash_attention2_ampere.cu
    src/nvfp4_bridge_blackwell.cu
    src/nvfp4_so8_rotation.cu
    src/so8t_octonion_triality.cu
    src/so8t_octonion_tc_gemm.cu
    src/so8t_triality_triple_tc_gemm.cu
    src/tensorcore_compat_nvfp4.cu
    src/tensorcore_rate_probe.cu
)

target_include_directories(rtx3080_kernels
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(rtx3080_kernels
    PUBLIC
        CUDA::cudart
        CUDA::cublas
)

target_compile_options(rtx3080_kernels
    PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${RTX3080_CUDA_FLAGS}>
        $<$<COMPILE_LANGUAGE:CXX>:${RTX3080_HOST_WARN_FLAGS}>
)

set_target_properties(rtx3080_kernels PROPERTIES
    CUDA_ARCHITECTURES "${RTX3080_TARGET_ARCHS}"
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

add_executable(rtx3080_kernel_suite
    src/main.cu
)

set_target_properties(rtx3080_kernel_suite PROPERTIES
    CUDA_ARCHITECTURES "${RTX3080_TARGET_ARCHS}"
)

target_link_libraries(rtx3080_kernel_suite
    PRIVATE
        rtx3080_kernels
        CUDA::cudart
        CUDA::cublas
)

target_compile_options(rtx3080_kernel_suite
    PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${RTX3080_CUDA_FLAGS}>
        $<$<COMPILE_LANGUAGE:CXX>:${RTX3080_HOST_WARN_FLAGS}>
)

# Dedicated sm_86 PTX generation targets for static inspection of RTX 3080 instructions (cp.async, mma.sync, etc.)
set(SM86_PTX_DIR "${CMAKE_BINARY_DIR}/sm86_ptx")
file(MAKE_DIRECTORY "${SM86_PTX_DIR}")

foreach(KERNEL_SRC
    gemm_ampere_wmma_async
    memory_bound_ampere
    warp_compute_cuda135
    w4a16_gemm_ampere
    flash_attention2_ampere
    nvfp4_bridge_blackwell
    tensorcore_compat_nvfp4)
    add_custom_command(
        OUTPUT "${SM86_PTX_DIR}/${KERNEL_SRC}.sm_86.ptx"
        COMMAND "${CMAKE_CUDA_COMPILER}"
            -ptx
            -std=c++20
            -O3
            --expt-relaxed-constexpr
            ${RTX3080_PTX_HOST_FLAGS}
            -arch=sm_86
            "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
            -o "${SM86_PTX_DIR}/${KERNEL_SRC}.sm_86.ptx"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/${KERNEL_SRC}.cu"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/${KERNEL_SRC}.cu"
                "${CMAKE_CURRENT_SOURCE_DIR}/include/rtx3080/kernels.hpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/include/rtx3080/cuda_runtime_utils.hpp"
        COMMENT "Generating sm_86 PTX for ${KERNEL_SRC}.cu (RTX 3080 static audit)"
        VERBATIM
    )
    list(APPEND SM86_PTX_OUTPUTS "${SM86_PTX_DIR}/${KERNEL_SRC}.sm_86.ptx")
endforeach()

# Generate Blackwell PTX only when Blackwell is actually in the target set.
# This excludes it from strict sm_86 builds and the legacy CUDA 12.8 V100 path.
if("120a-real" IN_LIST RTX3080_TARGET_ARCHS)
    foreach(BW_SRC nvfp4_bridge_blackwell tensorcore_compat_nvfp4)
        add_custom_command(
            OUTPUT "${SM86_PTX_DIR}/${BW_SRC}.sm_120a.ptx"
            COMMAND "${CMAKE_CUDA_COMPILER}"
                -ptx
                -std=c++20
                -O3
                --expt-relaxed-constexpr
                ${RTX3080_PTX_HOST_FLAGS}
                -arch=sm_120a
                "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
                -o "${SM86_PTX_DIR}/${BW_SRC}.sm_120a.ptx"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/${BW_SRC}.cu"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/${BW_SRC}.cu"
                    "${CMAKE_CURRENT_SOURCE_DIR}/include/rtx3080/kernels.hpp"
                    "${CMAKE_CURRENT_SOURCE_DIR}/include/rtx3080/cuda_runtime_utils.hpp"
            COMMENT "Generating sm_120a PTX for ${BW_SRC}.cu (Blackwell native FP4/TC audit)"
            VERBATIM
        )
        list(APPEND SM86_PTX_OUTPUTS "${SM86_PTX_DIR}/${BW_SRC}.sm_120a.ptx")
    endforeach()
endif()

add_custom_target(inspect_sm86_ptx DEPENDS ${SM86_PTX_OUTPUTS})

enable_testing()
add_test(NAME rtx3080_kernel_suite_smoke COMMAND rtx3080_kernel_suite --verify-only)
