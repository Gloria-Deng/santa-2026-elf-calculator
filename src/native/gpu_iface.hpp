#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace santa_native {

struct RawMathCandidate {
    std::uint32_t target_index = 0;
    std::uint32_t hub_index = 0;
    std::uint32_t q_index = 0;
    std::uint64_t residue = 0;
    std::int8_t sign = 1;
    std::uint8_t form = 1;
};

bool gpu_generate_math_candidates(
    const std::vector<std::uint64_t>& targets,
    const std::vector<std::uint64_t>& hubs,
    const std::vector<std::uint64_t>& q_values,
    const std::vector<std::uint64_t>& residues,
    std::uint64_t limit,
    std::vector<RawMathCandidate>& out,
    std::size_t capacity);

}
