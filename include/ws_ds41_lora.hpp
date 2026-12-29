// Local extension for Project Maya a47693d. No weight rewriting, no change
// to the number of experts. Only the inspected DeepSeek 1214 rank-2 layout.
#pragma once
#include <array>
#include <cstdlib>
#include <type_traits>
#include <sycl/sycl.hpp>
#include "ds4_ablate.hpp"

namespace maya::ds4::wsr2 {
struct DevicePair {
    float* ab = nullptr; // two contiguous input rows, then [5120, 2] output
    int width = 0;
};

struct HostPair {
    std::vector<float> a, b;
    int width = 0;

    bool load(const GgufFile& file, const std::string& path, std::string base, int k, std::string& err) {
        const auto* left = file.find(base + ".lora_a");
        const auto* right = file.find(base + ".lora_b");
        if (!left || !right || left->shape != std::vector<uint64_t>{uint64_t(k), 2} ||
            right->shape != std::vector<uint64_t>{2, 5120}) {
            err = "rank-2 layout mismatch: " + base;
            return false;
        }
        if (!ablate::read_f32(file, path, base + ".lora_a", 2*k, a, err) ||
            !ablate::read_f32(file, path, base + ".lora_b", 2*5120, b, err)) return false;
        for (const auto* v : {&a, &b}) {
            double n2 = 0;
            for (float x : *v) n2 += double(x) * x;
            if (!std::isfinite(n2) || n2 == 0) {
                err = "invalid LoRA data in " + base;
                return false;
            }
        }
        width = k;
        return true;
    }

    std::vector<float> part(int first, int k) const {
        if (first < 0 || k <= 0 || first > width - k)
            throw std::runtime_error("rank-2 projection slice outside the adapter");
        std::vector<float> v;
        v.reserve(2*k + b.size());
        for (int r = 0; r < 2; ++r) {
            auto src = a.begin() + first + r*width;
            v.insert(v.end(), src, src + k);
        }
        v.insert(v.end(), b.begin(), b.end());
        return v;
    }
};

struct Adapter {
    std::array<HostPair,40> wo, sh;
    bool active = false;
    bool load(const std::string& path, std::string& err) {
        active = false;
        try {
            GgufFile file(path);
            const auto* alpha = file.get("adapter.lora.alpha");
            auto meta = [&](const char* name, const char* value) {
                const auto* field = file.get(name);
                return field && field->s == value;
            };
            if (file.tensors().size() != 160 || !alpha || alpha->num() != 2.0 ||
                !meta("general.type","adapter") || !meta("adapter.type","lora") ||
                !meta("general.architecture","deepseek41")) {
                err = "expected DeepSeek 1214 F32 rank-2 LoRA, alpha=2, 160 matrices";
                return false;
            }
            for (int i = 0; i < 40; ++i) {
                auto prefix = "blk." + std::to_string(i) + ".";
                if (!wo[i].load(file,path,prefix+"attn_output_b.weight",8192,err) ||
                    !sh[i].load(file,path,prefix+"ffn_down_shexp.weight",2304,err)) return false;
            }
            active = true;
            return true;
        } catch (const std::exception& e) {
            err = std::string("loading LoRA: ") + e.what();
            return false;
        }
    }
};

// One workgroup per token. Compute the entire low-rank update in FP32, then add
// to the original quantized projection, before residuals and tensor all-reduce.
// The GGUF uses alpha/rank=2/2=1. With a tensor split, A and X have the same
// slice. B stays whole. Each rank only contributes its partial dot products.
template<class T>
inline void apply(sycl::queue& q, const DevicePair& pair, const T* x, int stride, float* y, int rows) {
    if (!pair.ab || rows <= 0) return;
    const int k = pair.width;
    if (stride < k) throw std::runtime_error("invalid LoRA input stride");
    constexpr size_t WG = 256;
    const float* a = pair.ab;
    q.parallel_for(sycl::nd_range<1>(size_t(rows)*WG, WG), [=](sycl::nd_item<1> it) {
        const size_t row = it.get_group(0);
        const int tid = int(it.get_local_id(0));
        float u = 0, v = 0;
        for (int i = tid; i < k; i += int(WG)) {
            float value;
            if constexpr (std::is_same_v<T,float>) value = x[row*stride+i];
            else value = float(sycl::bit_cast<sycl::half>(x[row*stride+i]));
            u = sycl::fma(a[i], value, u);
            v = sycl::fma(a[k+i], value, v);
        }
        u = sycl::reduce_over_group(it.get_group(), u, sycl::plus<float>());
        v = sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>());
        const float* b = a + 2*k;
        for (int j = tid; j < 5120; j += int(WG)) {
            float delta = sycl::fma(b[2*j],u,b[2*j+1]*v);
            y[row*5120+j] += delta;
        }
    });
}
} // namespace maya::ds4::wsr2
