# Check the linked device symbols. A template edit can silently affect other
# specializations even when all numerical tests still pass.
execute_process(
    COMMAND "${CUDA_BIN}/cuobjdump" --dump-resource-usage "${ENGINE}"
    COMMAND "${CUDA_BIN}/cu++filt" -p
    OUTPUT_VARIABLE resources COMMAND_ERROR_IS_FATAL ANY)

if(NOT resources MATCHES "hy4_indexpool_prefill_pool_k")
    message(FATAL_ERROR "Missing Hy4 device kernels in ${ENGINE}")
endif()
if(resources MATCHES "cutlass_codegen>:[^\n]*\n[^\n]*(STACK|LOCAL):[1-9]")
    message(FATAL_ERROR "Unexpected stack or local memory in a tuned Hy4 kernel")
endif()

string(REGEX REPLACE "\\((int|bool)\\)|magnon::sm120::" "" names "${resources}")
string(REGEX MATCHALL "hy4_[a-zA-Z0-9_]+<[^>\n]*cutlass_codegen>" actual "${names}")
list(SORT actual)
set(expected "")
if(TUNED)
    set(expected
        "hy4_ihc_fused_prefill_k<4, 0, 0, cutlass_codegen>"
        "hy4_indexpool_prefill_pool_k<cutlass_codegen>"
        "hy4_indexpool_score_tc_k<8, cutlass_codegen>"
        "hy4_mla_tc_splitk_decode_k<1, cutlass_codegen>"
        "hy4_mxfp8_gemm_w8a8_mxf8tc_smem_k<64, 2, 1, 0, 1, 0, cutlass_codegen>")
endif()
if(NOT "${actual}" STREQUAL "${expected}")
    message(FATAL_ERROR "Expected [${expected}], found [${actual}]")
endif()
