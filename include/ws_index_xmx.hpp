#pragma once
// Intel Xe2 score kernel for DeepSeek 1214's 32 x 128 FP4 indexer.
// Only for contiguous, non-tree keys. Routing, top-k, value attention,
// speculative verification and all original weight files stay unchanged.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <cstdint>
#include <limits>

namespace wsindex {
namespace mm = sycl::ext::oneapi::experimental::matrix;
using BF = sycl::ext::oneapi::bfloat16;

struct Lengths {
    int count[16] = {};
    long long prefix = 0;
    int ratio = 0;
    int at(int t) const {
        return ratio ? int((prefix + t + 1) / ratio) : count[t];
    }
};

// E2M1 code times a UE8M0 scale. Both products in a dot are already
// on this grid. They fit exactly in BF16 without requantizing the keys.
inline float unpack(unsigned c, unsigned scale) {
    constexpr float mag[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    const float v = mag[c & 7] * sycl::bit_cast<float>(scale << 23);
    return c & 8 ? -v : v;
}

inline sycl::event submit(sycl::queue &queue, const float *q, const float *w,
                          const uint8_t *key, int rows, int n, Lengths bounds,
                          float *out, long long stride) {
    constexpr int B = 64, H = 32, D = 128, NZ = 80;
    using S = sycl::sub_group;
    using A = mm::joint_matrix<S, BF, mm::use::a, 8, 16, mm::layout::row_major>;
    using K = mm::joint_matrix<S, BF, mm::use::b, 16, 16, mm::layout::row_major>;
    using C = mm::joint_matrix<S, float, mm::use::accumulator, 8, 16>;
    constexpr auto AS = sycl::access::address_space::local_space;
    constexpr auto DEC = sycl::access::decorated::no;
    const size_t blocks = (n + B - 1) / B;
    sycl::nd_range<2> range({size_t(rows), blocks * B}, {1, B});
    return queue.parallel_for(range, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        auto grp = it.get_group();
        S sg = it.get_sub_group();
        const int t = int(it.get_group(0)), j = int(it.get_local_id(1));
        const int i = int(it.get_global_id(1)), b = i - j;
        const int cap = sycl::min(n, bounds.at(t));
        const float neg = -std::numeric_limits<float>::infinity();
        auto *dst = out + t * stride;
        if (b >= cap) {
            if (i < n) dst[i] = neg;
            return;  // uniform across the workgroup
        }
        auto &qs = *sycl::ext::oneapi::group_local_memory_for_overwrite<BF[H * D]>(grp);
        auto &kv = *sycl::ext::oneapi::group_local_memory_for_overwrite<BF[D * B]>(grp);
        auto &dots = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[H * B]>(grp);
        for (int x = j; x < H * D; x += B) qs[x] = BF(q[size_t(t) * H * D + x]);
        // Clamp the final tile before reading, then mask its invalid columns.
        const auto *src = key + size_t(i < cap ? i : b) * NZ;
        for (int g = 0; g < 4; ++g) {
            const unsigned e = src[64 + g];
#pragma unroll
            for (int pair = 0; pair < 16; ++pair) {
                const unsigned data = src[g * 16 + pair];
                const int z = (g * 32 + pair * 2) * B + j;
                kv[z] = BF(unpack(data, e));
                kv[z + B] = BF(unpack(data >> 4, e));
            }
        }
        sycl::group_barrier(grp);
        const int col = int(sg.get_group_linear_id()) * 16;
        C scores[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) mm::joint_matrix_fill(sg, scores[p], 0.f);
#pragma unroll
        for (int z = 0; z < D; z += 16) {
            K k;
            mm::joint_matrix_load(sg, k, sycl::address_space_cast<AS, DEC>(&kv[z * B + col]), B);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                A a;
                mm::joint_matrix_load(sg, a, sycl::address_space_cast<AS, DEC>(&qs[p * 8 * D + z]), D);
                mm::joint_matrix_mad(sg, scores[p], a, k, scores[p]);
            }
        }
#pragma unroll
        for (int p = 0; p < 4; ++p)
            mm::joint_matrix_store(sg, scores[p],
                    sycl::address_space_cast<AS, DEC>(&dots[p * 8 * B + col]), B, mm::layout::row_major);
        sycl::group_barrier(grp);
        float v = 0.f;
#pragma unroll
        for (int h = 0; h < H; ++h)
            v += sycl::fmax(dots[h * B + j], 0.f) * w[size_t(t) * 64 + h];
        if (i < n) dst[i] = i < cap ? v : neg;
    });
}
} // namespace wsindex
