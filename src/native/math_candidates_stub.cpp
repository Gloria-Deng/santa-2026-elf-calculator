#include "gpu_iface.hpp"

namespace santa_native {

bool gpu_generate_math_candidates(
    const std::vector<std::uint64_t>&,
    const std::vector<std::uint64_t>&,
    const std::vector<std::uint64_t>&,
    const std::vector<std::uint64_t>&,
    std::uint64_t,
    std::vector<RawMathCandidate>&,
    std::size_t) {
    return false;
}

}
