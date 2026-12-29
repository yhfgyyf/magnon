cmake_minimum_required(VERSION 3.24)
project(magnon_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Default to SM89 (RTX 4090); override via -DMAGNON_CUDA_ARCHS="120a" or "89;120a"
set(MAGNON_CUDA_ARCHS "89" CACHE STRING "Target CUDA architectures (e.g. 89, 120a, or 89;120a)")
set(CMAKE_CUDA_ARCHITECTURES ${MAGNON_CUDA_ARCHS})

set(MAGNON_BUILD_SM120 OFF)
if("${MAGNON_CUDA_ARCHS}" MATCHES "120")
    set(MAGNON_BUILD_SM120 ON)
endif()

find_package(CUDAToolkit REQUIRED)

set(MAGNON_CUDA_FLAGS
    -O3
    --use_fast_math
    --expt-relaxed-constexpr
    --extended-lambda
    -Xptxas=-v,-warn-spills
    -Xcompiler=-O3,-fPIC,-Wall,-Wextra,-Wno-unused-parameter
)

set(MAGNON_CXX_FLAGS
    -O3
    -march=native
    -fPIC
    -Wall
    -Wextra
    -Wno-unused-parameter
)

# Core C++ runtime + HAL + Memory + Model IR
file(GLOB_RECURSE MAGNON_CPP_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/*.cpp"
)

# CUDA kernels (common + df11 + lm_head + sm89 + shared Muse SM89/SM120 kernels)
file(GLOB_RECURSE MAGNON_CUDA_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/kernels/common/*.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/kernels/df11/*.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/kernels/lm_head/*.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/kernels/sm89/*.cu"
)
# Shared Muse-Glimmer kernels support BOTH SM89 (RTX 4090 unlocked) and SM120 (RTX PRO 6000)
list(APPEND MAGNON_CUDA_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/kernels/sm120/muse_attn_sm120.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/kernels/sm120/muse_dflash2_sm120.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/kernels/sm120/muse_ops_sm120.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/kernels/sm120/muse_vision_sm120.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/kernels/sm120/nvfp4_gemm_sm120.cu"
)
if(MAGNON_BUILD_SM120)
    list(APPEND MAGNON_CUDA_SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/kernels/sm120/backend_sm120.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/kernels/sm120/hy4_ops_sm120.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/kernels/sm120/hy4_mla_sm120.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/kernels/sm120/hy4_tiered_kv_sm120.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/kernels/sm120/hy4_moe_sm120.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/kernels/sm120/hy4_vision_sm120.cu"
    )
endif()

add_library(magnon_engine SHARED
    ${MAGNON_CPP_SOURCES}
    ${MAGNON_CUDA_SOURCES}
)

if(MAGNON_BUILD_SM120)
    target_compile_definitions(magnon_engine PUBLIC MAGNON_HAS_SM120=1)
    option(MAGNON_HY4_PTXAS_TUNING "Use measured Hy4 kernel names on SM120a with CUDA 13.2.51" ON)
    set(MAGNON_HY4_PTXAS_ACTIVE OFF)
    if(MAGNON_HY4_PTXAS_TUNING AND MAGNON_CUDA_ARCHS STREQUAL "120a"
       AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_CUDA_COMPILER_VERSION VERSION_EQUAL "13.2.51")
        set(MAGNON_HY4_PTXAS_ACTIVE ON)
        set_property(SOURCE engine/kernels/sm120/hy4_mla_sm120.cu engine/kernels/sm120/hy4_ops_sm120.cu
                     APPEND PROPERTY COMPILE_DEFINITIONS MAGNON_HY4_PTXAS_TUNING=1)
    endif()
endif()

target_include_directories(magnon_engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/engine/include
    ${CMAKE_CURRENT_SOURCE_DIR}/engine/kernels
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_compile_options(magnon_engine PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${MAGNON_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${MAGNON_CUDA_FLAGS}>
)

target_link_libraries(magnon_engine PUBLIC
    CUDA::cudart
    CUDA::cuda_driver
    CUDA::cublasLt
    CUDA::cublas
)

set_target_properties(magnon_engine PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    POSITION_INDEPENDENT_CODE ON
)

# Unit tests for CUDA/C++ kernels
enable_testing()
if(MAGNON_BUILD_SM120 AND EXISTS "${CUDAToolkit_BIN_DIR}/cuobjdump" AND EXISTS "${CUDAToolkit_BIN_DIR}/cu++filt")
    add_test(NAME test_hy4_codegen COMMAND ${CMAKE_COMMAND}
        -DENGINE=$<TARGET_FILE:magnon_engine> -DCUDA_BIN=${CUDAToolkit_BIN_DIR}
        -DTUNED=${MAGNON_HY4_PTXAS_ACTIVE} -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit_cpp/test_hy4_codegen.cmake)
endif()
file(GLOB MAGNON_UNIT_TESTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit_cpp/test_*.cu")
foreach(test_src ${MAGNON_UNIT_TESTS})
    get_filename_component(test_name ${test_src} NAME_WE)
    add_executable(${test_name} ${test_src})
    target_link_libraries(${test_name} PRIVATE magnon_engine)
    target_compile_options(${test_name} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${MAGNON_CUDA_FLAGS}>
    )
    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()
