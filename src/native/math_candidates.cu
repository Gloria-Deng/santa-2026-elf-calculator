#include "gpu_iface.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <string>
#include <stdexcept>

namespace santa_native {

namespace {

struct DeviceCandidate {
    std::uint32_t target_index;
    std::uint32_t hub_index;
    std::uint32_t q_index;
    std::uint64_t residue;
    std::int8_t sign;
    std::uint8_t form;
};

__device__ bool valid_product(std::uint64_t a, std::uint64_t b, std::uint64_t limit, std::uint64_t& out) {
    if (a == 0 || b == 0 || a > limit / b) return false;
    out = a * b;
    return out > 0;
}

__device__ bool contains_sorted(const std::uint64_t* values, std::uint32_t count, std::uint64_t needle) {
    std::uint32_t lo = 0;
    std::uint32_t hi = count;
    while (lo < hi) {
        const std::uint32_t mid = lo + (hi - lo) / 2;
        if (values[mid] < needle) lo = mid + 1;
        else hi = mid;
    }
    return lo < count && values[lo] == needle;
}

__device__ void emit_candidate(
    std::uint32_t target_index,
    std::uint32_t hub_index,
    std::uint32_t q_index,
    std::uint64_t residue,
    std::int8_t sign,
    std::uint8_t form,
    DeviceCandidate* out,
    std::uint32_t capacity,
    std::uint32_t* count) {
    const std::uint32_t slot = atomicAdd(count, 1u);
    if (slot < capacity) {
        out[slot] = DeviceCandidate{target_index, hub_index, q_index, residue, sign, form};
    }
}

__global__ void affine_kernel(
    const std::uint64_t* targets,
    std::uint32_t nt,
    const std::uint64_t* hubs,
    std::uint32_t nh,
    const std::uint64_t* qs,
    std::uint32_t nq,
    const std::uint64_t* residues,
    std::uint32_t nr,
    std::uint64_t limit,
    DeviceCandidate* out,
    std::uint32_t capacity,
    std::uint32_t* count) {
    const std::uint64_t work = static_cast<std::uint64_t>(nt) * nh * nq;
    const std::uint64_t tid = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= work) return;

    const std::uint32_t q_index = static_cast<std::uint32_t>(tid % nq);
    const std::uint64_t plane = tid / nq;
    const std::uint32_t hub_index = static_cast<std::uint32_t>(plane % nh);
    const std::uint32_t target_index = static_cast<std::uint32_t>(plane / nh);

    const std::uint64_t target = targets[target_index];
    std::uint64_t product = 0;
    if (valid_product(hubs[hub_index], qs[q_index], limit, product) && target != product) {
        const std::uint64_t residue = target > product ? target - product : product - target;
        if (residue != 0 && residue <= limit && contains_sorted(residues, nr, residue)) {
            emit_candidate(target_index, hub_index, q_index, residue,
                           static_cast<std::int8_t>(target > product ? 1 : -1), 1,
                           out, capacity, count);
        }
    }

    if (target <= limit / qs[q_index]) {
        const std::uint64_t intermediate = target * qs[q_index];
        if (intermediate != hubs[hub_index]) {
            const std::uint64_t residue = intermediate > hubs[hub_index]
                ? intermediate - hubs[hub_index]
                : hubs[hub_index] - intermediate;
            if (residue != 0 && residue <= limit && contains_sorted(residues, nr, residue)) {
                emit_candidate(target_index, hub_index, q_index, residue,
                               static_cast<std::int8_t>(intermediate > hubs[hub_index] ? 1 : -1), 2,
                               out, capacity, count);
            }
        }
    }
}

void cuda_check(cudaError_t code, const char* where) {
    if (code != cudaSuccess) {
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(code));
    }
}

}

bool gpu_generate_math_candidates(
    const std::vector<std::uint64_t>& targets,
    const std::vector<std::uint64_t>& hubs,
    const std::vector<std::uint64_t>& q_values,
    const std::vector<std::uint64_t>& residues,
    std::uint64_t limit,
    std::vector<RawMathCandidate>& out,
    std::size_t capacity) {
    if (targets.empty() || hubs.empty() || q_values.empty() || capacity == 0) return true;
    if (targets.size() * hubs.size() * q_values.size() > 0x7fffffffULL) return false;

    std::uint64_t* d_targets = nullptr;
    std::uint64_t* d_hubs = nullptr;
    std::uint64_t* d_qs = nullptr;
    std::uint64_t* d_residues = nullptr;
    DeviceCandidate* d_out = nullptr;
    std::uint32_t* d_count = nullptr;

    try {
        cuda_check(cudaMalloc(&d_targets, targets.size() * sizeof(std::uint64_t)), "cudaMalloc targets");
        cuda_check(cudaMalloc(&d_hubs, hubs.size() * sizeof(std::uint64_t)), "cudaMalloc hubs");
        cuda_check(cudaMalloc(&d_qs, q_values.size() * sizeof(std::uint64_t)), "cudaMalloc q values");
        cuda_check(cudaMalloc(&d_residues, residues.size() * sizeof(std::uint64_t)), "cudaMalloc residues");
        cuda_check(cudaMalloc(&d_out, capacity * sizeof(DeviceCandidate)), "cudaMalloc candidates");
        cuda_check(cudaMalloc(&d_count, sizeof(std::uint32_t)), "cudaMalloc count");
        cuda_check(cudaMemcpy(d_targets, targets.data(), targets.size() * sizeof(std::uint64_t), cudaMemcpyHostToDevice), "copy targets");
        cuda_check(cudaMemcpy(d_hubs, hubs.data(), hubs.size() * sizeof(std::uint64_t), cudaMemcpyHostToDevice), "copy hubs");
        cuda_check(cudaMemcpy(d_qs, q_values.data(), q_values.size() * sizeof(std::uint64_t), cudaMemcpyHostToDevice), "copy q values");
        cuda_check(cudaMemcpy(d_residues, residues.data(), residues.size() * sizeof(std::uint64_t), cudaMemcpyHostToDevice), "copy residues");
        cuda_check(cudaMemset(d_count, 0, sizeof(std::uint32_t)), "clear count");

        const std::uint64_t work = static_cast<std::uint64_t>(targets.size()) * hubs.size() * q_values.size();
        const int threads = 256;
        const int blocks = static_cast<int>((work + threads - 1) / threads);
        affine_kernel<<<blocks, threads>>>(
            d_targets,
            static_cast<std::uint32_t>(targets.size()),
            d_hubs,
            static_cast<std::uint32_t>(hubs.size()),
            d_qs,
            static_cast<std::uint32_t>(q_values.size()),
            d_residues,
            static_cast<std::uint32_t>(residues.size()),
            limit,
            d_out,
            static_cast<std::uint32_t>(capacity),
            d_count);
        cuda_check(cudaGetLastError(), "launch affine kernel");
        cuda_check(cudaDeviceSynchronize(), "synchronize affine kernel");

        std::uint32_t count = 0;
        cuda_check(cudaMemcpy(&count, d_count, sizeof(count), cudaMemcpyDeviceToHost), "copy count");
        count = std::min<std::uint32_t>(count, static_cast<std::uint32_t>(capacity));
        std::vector<DeviceCandidate> tmp(count);
        if (count != 0) {
            cuda_check(cudaMemcpy(tmp.data(), d_out, count * sizeof(DeviceCandidate), cudaMemcpyDeviceToHost), "copy candidates");
        }
        out.reserve(out.size() + tmp.size());
        for (const auto& item : tmp) {
            out.push_back(RawMathCandidate{
                item.target_index,
                item.hub_index,
                item.q_index,
                item.residue,
                item.sign,
                item.form,
            });
        }
    } catch (...) {
        if (d_targets) cudaFree(d_targets);
        if (d_hubs) cudaFree(d_hubs);
        if (d_qs) cudaFree(d_qs);
        if (d_residues) cudaFree(d_residues);
        if (d_out) cudaFree(d_out);
        if (d_count) cudaFree(d_count);
        throw;
    }

    cudaFree(d_targets);
    cudaFree(d_hubs);
    cudaFree(d_qs);
    cudaFree(d_residues);
    cudaFree(d_out);
    cudaFree(d_count);
    return true;
}

}
