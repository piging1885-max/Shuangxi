#pragma once
#include "ws_index_xmx.hpp"
#include <algorithm>

// B60, SIMD16. Four or two queries share a single tile of 64 keys.
// Reuse the single-row path when padding would exceed the useful work.
// Callers keep tree attention, gather lists and short inputs on the Maya path.
namespace wsindex::multi {
// The codebook has magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6. Only use bit
// assembly where both exponent and mantissa are exactly representable.
inline BF unpack_fast(unsigned code, unsigned scale) {
    const unsigned m = code & 7;
    if (scale == 1 || scale > 252) return BF(unpack(code, scale));
    unsigned v = m > 1 ? (scale << 7) + ((m - 2u) << 6) : (scale - 1u) << 7;
    v = (m && scale ? v : 0u) | ((code & 8u) << 12);
    return sycl::bit_cast<BF>(uint16_t(v));
}

inline constexpr int prefix_floats = 32 * 128 * sizeof(BF) / sizeof(float);
static_assert(prefix_floats == 2048);

template <int R, bool Packed = false>
inline sycl::event tile(sycl::queue &queue, const float *q, const float *w,
                        const uint8_t *key, int rows, int n, Lengths bounds,
                        float *out, long long stride) {
    static_assert(R >= 1 && R <= 4);
    constexpr int B = 64, H = 32, D = 128, NZ = 80;
    using S = sycl::sub_group;
    using A = mm::joint_matrix<S, BF, mm::use::a, 8, 16, mm::layout::row_major>;
    using K = mm::joint_matrix<S, BF, mm::use::b, 16, 16, Packed ? mm::layout::ext_intel_packed : mm::layout::row_major>;
    using C = mm::joint_matrix<S, float, mm::use::accumulator, 8, 16>;
    constexpr auto AS = sycl::access::address_space::local_space;
    constexpr auto DEC = sycl::access::decorated::no;
    constexpr int begin = Packed ? prefix_floats : 0;
    const size_t blocks = (n - begin + B - 1) / B;
    constexpr int WG = R * B;
    sycl::nd_range<2> range({size_t((rows+R-1)/R), blocks*WG},{1,WG});
    return queue.parallel_for(range,[=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const int x = int(sg.get_group_linear_id()) * 16 + int(sg.get_local_linear_id()), j = x % B, r = x / B;
        // Fill the last incomplete tile from an actual query. Mask stores below.
        const int t0 = int(it.get_group(0)) * R, t = sycl::min(rows - 1, t0 + r);
        const int b = begin + int(it.get_group(1)) * B, i = b + j;
        const int cap = sycl::min(n,bounds.at(t));
        // Visibility can differ across queries within the tile.
        int hi = 0;
#pragma unroll
        for (int o = 0; o < R; ++o)
            hi = sycl::max(hi, bounds.at(sycl::min(rows - 1, t0 + o)));
        const float neg = -std::numeric_limits<float>::infinity();
        auto *dst = out + t * stride;
        if (b >= hi) {
            if (i < n && t0 + r < rows) dst[i] = neg;
            return;
        }
        auto &kv = *sycl::ext::oneapi::group_local_memory_for_overwrite<BF[D * B]>(grp);
        auto &qs = *sycl::ext::oneapi::group_local_memory_for_overwrite<BF[Packed ? 1 : H * D * R]>(grp);
        if constexpr (!Packed) {
            for (int a = j; a < H * D; a += B) qs[r*H*D + a] = BF(q[size_t(t)*H*D + a]);
        }
        const auto *src = key + size_t(i < n && i < hi ? i : b) * NZ;
        // At most one lane unpacks each pair of adjacent elements.
        for (int g = r; g < 4; g += R) {
            const unsigned e = src[64 + g];
#pragma unroll
            for (int pair = 0; pair < 16; ++pair) {
                const unsigned data = src[g * 16 + pair];
                const int z = (g * 32 + pair * 2) * B + (Packed ? 2 : 1) * j;
                if constexpr (Packed) {
                    kv[z] = unpack_fast(data, e);
                    kv[z + 1] = unpack_fast(data >> 4, e);
                } else {
                    kv[z] = BF(unpack(data, e));
                    kv[z + B] = BF(unpack(data >> 4, e));
                }
            }
        }
        sycl::group_barrier(grp);
        const int col = j - int(sg.get_local_linear_id());
        C scores[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) mm::joint_matrix_fill(sg, scores[p], 0.f);
#pragma unroll
        for (int z = 0; z < D; z += 16) {
            K k;
            mm::joint_matrix_load(sg, k, sycl::address_space_cast<AS, DEC>(&kv[z * B + (Packed ? 2 : 1) * col]), (Packed ? 2 : 1) * B);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                A a;
                if constexpr (Packed) {
                    constexpr auto gs = sycl::access::address_space::global_space;
                    const BF *src_q = reinterpret_cast<const BF *>(dst);
                    mm::joint_matrix_load(sg, a, sycl::address_space_cast<gs, DEC>(src_q + p*8*D + z), D);
                } else {
                    mm::joint_matrix_load(sg, a, sycl::address_space_cast<AS, DEC>(&qs[r * H * D + p * 8 * D + z]), D);
                }
                mm::joint_matrix_mad(sg, scores[p], a, k, scores[p]);
            }
        }
        // BMG-G21 joint_matrix C[8,16] has one column per lane. Keep all
        // four accumulators in registers for the weighted head reduction.
        float v = 0.f;
#pragma unroll
        for (int p = 0; p < 4; ++p)
            sycl::ext::intel::experimental::matrix::joint_matrix_apply(
                sg, scores[p], [&](float &f, size_t row, size_t) {
                    v += sycl::fmax(f,0.f) * w[size_t(t) * 64 + p * 8 + row];
                });
        if (i < n && t0 + r < rows) dst[i] = i < cap ? v : neg;
    });
}

inline sycl::event submit(sycl::queue &queue, const float *q, const float *w,
                          const uint8_t *key, int rows, int n, Lengths bounds,
                          float *out, long long stride) {
    if (rows == 1) return wsindex::submit(queue, q, w, key, rows, n, bounds, out, stride);
    if (rows <= 2) return tile<2>(queue, q, w, key, rows, n, bounds, out, stride);
    return tile<4>(queue, q, w, key, rows, n, bounds, out, stride);
}

// The first 2048 destination scores per row are temporary storage. Write
// packed Q once, score only the disjoint tail, then overwrite this short
// prefix with the reference tiling. No queue sync, per-call allocation,
// new lifetime, persistent state or additional pointers in the model.
inline bool can_pack(const sycl::queue &queue, const float *out, int rows, int n, long long stride) {
    return queue.is_in_order() && stride >= n && stride % 16 == 0 &&
           (reinterpret_cast<uintptr_t>(out) & 63) == 0 && n >= (rows == 1 ? 196608 : 65536);
}

inline sycl::event submit_tiles(sycl::queue &queue, const float *q, const float *w,
                                 const uint8_t *key, int rows, int n, Lengths bounds,
                                 float *out, long long stride, sycl::event *start = nullptr) {
    if (!can_pack(queue, out, rows, n, stride)) {
        auto e = wsindex::multi::submit(queue, q, w, key, rows, n, bounds, out, stride);
        if (start) *start = e;
        return e;
    }
    constexpr int qsize = 32*128;
    auto e = queue.parallel_for(sycl::range<1>(size_t(rows)*qsize), [=](sycl::id<1> pos) {
        const size_t i = pos[0], t = i / qsize;
        reinterpret_cast<BF *>(out + t * stride)[i % qsize] = BF(q[i]);
    });
    if (start) *start = e;
    if (rows == 1) tile<1,true>(queue, q, w, key, rows, n, bounds, out, stride);
    else if (rows == 2) tile<2,true>(queue, q, w, key, rows, n, bounds, out, stride);
    else if (rows == 3 || rows == 5 || rows == 6) tile<3,true>(queue, q, w, key, rows, n, bounds, out, stride);
    else tile<4,true>(queue, q, w, key, rows, n, bounds, out, stride);
    return wsindex::multi::submit(queue, q, w, key, rows, prefix_floats, bounds, out, stride);
}

// For long prompt batches only. The first S rows temporarily hold a band of
// keys packed as BF16 pairs for DPAS. Every store is inside a real score row.
// A single in-order queue owns all three phases and the final repair passes.
inline bool stripes_ok(sycl::queue &queue, float *out, int rows, int n,
                       Lengths bounds, long long stride) {
    return can_pack(queue, out, rows, n, stride) && rows >= 128 && rows % 8 == 0 &&
           n >= 65536 && n <= 1048576 && bounds.ratio > 0;
}
inline sycl::event submit_packed(sycl::queue &queue, const float *q, const float *w,
                                 const uint8_t *key, int rows, int n, Lengths bounds,
                                 float *out, long long stride, sycl::event *start = nullptr) {
    if (!stripes_ok(queue, out, rows, n, bounds, stride))
        return submit_tiles(queue,q,w,key,rows,n,bounds,out,stride,start);
    constexpr int S = 8, D = 128, H = 32, NZ = 80, W = 16;
    using SG = sycl::sub_group;
    using A = mm::joint_matrix<SG, BF, mm::use::a, 8, 16, mm::layout::row_major>;
    using K = mm::joint_matrix<SG, BF, mm::use::b, 16, 16, mm::layout::ext_intel_packed>;
    using C = mm::joint_matrix<SG, float, mm::use::accumulator, 8, 16>;
    constexpr auto GS = sycl::access::address_space::global_space;
    constexpr auto DEC = sycl::access::decorated::no;
    // All query rows not in the scratch region are packed in their first 2048 slots.
    auto e = queue.parallel_for(sycl::range<1>(size_t(rows-S)*D*H), [=](sycl::id<1> pos) {
        const size_t i=pos[0], t=S + i/(D*H);
        reinterpret_cast<BF *>(out + t*stride)[i%(D*H)] = BF(q[i+S*D*H]);
    });
    if (start) *start=e;
    // One 16-key tile costs 16*128 BF16 values, or 1024 floats.
    const int tiles_per_row=n/1024, band=tiles_per_row*S*W;
    for (int first=prefix_floats;first<n;first+=band) {
        const int groups=(std::min(n-first,band)+W-1)/W;
        queue.parallel_for(sycl::range<1>(size_t(groups)*W), [=](sycl::id<1> pos) {
            const int i=pos[0], block=i/W, lane=i%W;
            const auto *src=key + size_t(first+i<n?first+i:first)*NZ;
            BF *to=reinterpret_cast<BF *>(out+size_t(block/tiles_per_row)*stride)
                     + (block%tiles_per_row)*D*W + lane*2;
            for(int g=0;g<4;++g) {
                const unsigned exp=src[64+g];
#pragma unroll
                for(int pair=0;pair<16;++pair) {
                    const unsigned c=src[g*16+pair];
                    const int z=(g*16+pair)*2*W;
                    to[z]=unpack_fast(c,exp);
                    to[z+1]=unpack_fast(c>>4,exp);
                }
            }
        });
        sycl::nd_range<2> grid({size_t(groups),size_t(rows-S)*W},{1,8*W});
        queue.parallel_for(grid,[=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg=it.get_sub_group();
            const int block=it.get_group(0);
            const int t=S+int(it.get_group(1))*8+int(sg.get_group_linear_id());
            const int i=first+block*W+int(sg.get_local_linear_id());
            const BF *key_tile=reinterpret_cast<const BF *>(out+size_t(block/tiles_per_row)*stride)
                               +(block%tiles_per_row)*D*W;
            float *dst=out+size_t(t)*stride;
            const BF *qq=reinterpret_cast<const BF *>(dst);
            C acc[4];
#pragma unroll
            for(int p=0;p<4;++p)mm::joint_matrix_fill(sg,acc[p],0.f);
#pragma unroll
            for(int z=0;z<D;z+=16) {
                K k;
                mm::joint_matrix_load(sg,k,sycl::address_space_cast<GS,DEC>(key_tile+z*W),2*W);
#pragma unroll
                for(int p=0;p<4;++p) {
                    A a;
                    mm::joint_matrix_load(sg,a,sycl::address_space_cast<GS,DEC>(qq+p*8*D+z),D);
                    mm::joint_matrix_mad(sg,acc[p],a,k,acc[p]);
                }
            }
            float v=0.f;
#pragma unroll
            for(int p=0;p<4;++p)
                sycl::ext::intel::experimental::matrix::joint_matrix_apply(
                    sg,acc[p],[&](float &f,size_t row,size_t) {
                        v+=sycl::fmax(f,0.f)*w[size_t(t)*64+p*8+row];
                    });
            if(i<n)dst[i]=i<bounds.at(t)?v:-std::numeric_limits<float>::infinity();
        });
    }
    // All scratch consumers have now been submitted. Restore both margins.
    Lengths rest=bounds;
    rest.prefix+=S;
    wsindex::multi::submit(queue,q+S*D*H,w+S*64,key,rows-S,prefix_floats,rest,
                           out+S*stride,stride);
    return submit_tiles(queue,q,w,key,S,n,bounds,out,stride);
}
} // namespace wsindex::multi
