#pragma once

#include <type_traits>

namespace magnon::sm120 {

// ptxas 13.2.51 changes code generation for symbols containing lowercase
// "cutlass". A type tag puts it in just the measured specializations, with
// no kernel argument or CUTLASS dependency. Recheck SASS and spills before
// extending the CMake toolchain guard or adding another specialization.
#ifdef MAGNON_HY4_PTXAS_TUNING
struct cutlass_codegen {};
template <bool Selected>
using Hy4PtxasTag = std::conditional_t<Selected, cutlass_codegen, void>;
#else
template <bool Selected>
using Hy4PtxasTag = void;
#endif

}  // namespace magnon::sm120
