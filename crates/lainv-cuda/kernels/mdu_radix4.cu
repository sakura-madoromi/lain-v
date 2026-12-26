// Native CUDA C++ Cooperative Persistent Shared-Memory-Tiled Tensor-Core Megakernel
// for Lain-V Radix-4 Neural MDU (Turing sm_75 `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`).
//
// Key Optimizations:
//   1. BM=16 x BN=32 x BK=32 Shared-Memory Block-Tiled Tensor-Core GEMM (100% coalesced uint4/uint2 loads!)
//   2. Fused QK-Norm + 1D-RoPE directly inside QKV block (BN=32 == MDU_HD=32 -> eliminates 16 barriers/cycle!)
//   3. Tensor-Core FlashDecoding Attention (`mma.m16n8k8`) over 34 tokens (3 chunks of 16 -> 0 loops!)
//   4. Lossless Skip-Zero (special_done / DIV clz / MUL ctz) inside ONE single persistent kernel launch!

#ifndef QUANT_W8A16
#define QUANT_W8A16 0
#endif

static constexpr int MDU_S = 34;
static constexpr int MDU_S_PAD = 48; // 3 * 16
static constexpr int MDU_M16 = 3;
static constexpr int MDU_D = 128;
static constexpr int MDU_H = 4;
static constexpr int MDU_HD = 32;
static constexpr int MDU_FF = 352;
static constexpr int MDU_T = 8;

static constexpr int SMEM_STRIDE_32 = 40;
static constexpr int SMEM_STRIDE_16 = 24;

struct MduWeights {
    const unsigned short* bit_triplet_emb;
    const unsigned short* bit_pos_baked;
    const unsigned short* ctrl_slot_emb;
    const unsigned short* phase_emb;
    const unsigned short* funct3_emb;
    const unsigned short* flags_emb;
    const unsigned short* loop_emb;
    const float* rope_cos;
    const float* rope_sin;

    const float* norm1_w[2];
    const void*  qkv_w[2];
    const float* qkv_s[2];
    const float* qkv_b[2];
    const float* q_scale[2];
    const float* k_norm_w[2];
    const void*  o_w[2];
    const float* o_s[2];
    const float* o_b[2];
    const float* norm2_w[2];
    const void*  w12_w[2];
    const float* w12_s[2];
    const float* w12_b[2];
    const void*  w3_w[2];
    const float* w3_s[2];
    const float* w3_b[2];

    const float* final_norm_w;
    const float* head_hi_w;
    const float* head_hi_b;
    const float* head_lo_w;
    const float* head_lo_b;
    const float* head_b_w;
    const float* head_b_b;
    const float* head_fl_w;
    const float* head_fl_b;
};

struct MduScratch {
    float* x_f32;                // [48, 128]
    unsigned short* h_f16;       // [48, 128]
    unsigned short* q_f16;       // [48, 128]
    unsigned short* k_f16;       // [48, 128]
    unsigned short* v_f16;       // [48, 128]
    unsigned short* act_f16;     // [48, 352]
    unsigned int* out_bits;      // [34]
    int* bar_count;
    unsigned long long* bar_gen;
};

struct MduSharedMem {
    union {
        struct {
            unsigned short sA[16 * SMEM_STRIDE_32];
            unsigned short sB0[32 * SMEM_STRIDE_32];
            unsigned short sB1[32 * SMEM_STRIDE_32];
        } gemm;
        float qk_stage[16 * 32]; // 16 tokens x 32 head_dim (2048 B)
        struct {
            unsigned short sK[3 * 16 * SMEM_STRIDE_32];  // 3 warps x [16, 40] f16
            unsigned short sVt[3 * 32 * SMEM_STRIDE_16]; // 3 warps x [32, 24] f16
        } attn_kv;
        struct {
            float o_part[3 * 16 * 32];                   // 3 warps x [16, 32] f32
            float m_part[3 * 16];
            float s_part[3 * 16];
        } attn_merge;
    };
    unsigned int state[4];
};

__device__ __forceinline__ float h2f(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short f2h(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ unsigned int pack_f2_to_h2(float a, float b) {
    return (unsigned int)f2h(a) | ((unsigned int)f2h(b) << 16);
}

__device__ __forceinline__ uint4 unpack_i8x8_to_h2x4(uint2 raw) {
    uint4 out;
    out.x = pack_f2_to_h2((float)(signed char)(raw.x & 0xFFu),         (float)(signed char)((raw.x >> 8) & 0xFFu));
    out.y = pack_f2_to_h2((float)(signed char)((raw.x >> 16) & 0xFFu), (float)(signed char)((raw.x >> 24) & 0xFFu));
    out.z = pack_f2_to_h2((float)(signed char)(raw.y & 0xFFu),         (float)(signed char)((raw.y >> 8) & 0xFFu));
    out.w = pack_f2_to_h2((float)(signed char)((raw.y >> 16) & 0xFFu), (float)(signed char)((raw.y >> 24) & 0xFFu));
    return out;
}

__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int b0
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0)
    );
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ void grid_sync(
    int* bar_count,
    unsigned long long* bar_gen,
    unsigned long long* local_gen,
    int total_blocks
) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        unsigned long long next_gen = *local_gen + 1ULL;
        int old = atomicAdd(bar_count, 1);
        if (old == total_blocks - 1) {
            asm volatile("st.relaxed.gpu.s32 [%0], 0;" :: "l"(bar_count));
            asm volatile("st.release.gpu.u64 [%0], %1;" :: "l"(bar_gen), "l"(next_gen));
        } else {
            unsigned long long g;
            do {
                asm volatile("ld.acquire.gpu.u64 %0, [%1];" : "=l"(g) : "l"(bar_gen));
            } while (g < next_gen);
        }
        *local_gen = next_gen;
    }
    __syncthreads();
}

// Coalesced load of 16x32 FP16 tile into smem[16][SMEM_STRIDE_32] (128 threads -> 1 uint2/thread)
__device__ __forceinline__ void load_tile_16x32_f16(
    unsigned short* __restrict__ smem,
    const unsigned short* __restrict__ src,
    int row0,
    int col0,
    int K,
    int tid
) {
    int lr = tid >> 3;        // 0..15
    int lc = (tid & 7) * 4;   // 0,4,8,12,16,20,24,28
    uint2 v = *reinterpret_cast<const uint2*>(src + (row0 + lr) * K + col0 + lc);
    *reinterpret_cast<uint2*>(smem + lr * SMEM_STRIDE_32 + lc) = v;
}

// Coalesced load of 32x32 weight tile into smem[32][SMEM_STRIDE_32] (128 threads -> 1 uint4 FP16 / 1 uint2 INT8)
__device__ __forceinline__ void load_wtile_32x32(
    unsigned short* __restrict__ smem,
    const void* __restrict__ w_base,
    int row0,
    int col0,
    int K,
    int tid
) {
    int lr = tid >> 2;        // 0..31
    int lc = (tid & 3) * 8;   // 0, 8, 16, 24
    int r = row0 + lr;
#if QUANT_W8A16
    const unsigned char* wb = reinterpret_cast<const unsigned char*>(w_base);
    uint2 raw = *reinterpret_cast<const uint2*>(wb + r * K + col0 + lc);
    *reinterpret_cast<uint4*>(smem + lr * SMEM_STRIDE_32 + lc) = unpack_i8x8_to_h2x4(raw);
#else
    const unsigned short* wh = reinterpret_cast<const unsigned short*>(w_base);
    *reinterpret_cast<uint4*>(smem + lr * SMEM_STRIDE_32 + lc) =
        *reinterpret_cast<const uint4*>(wh + r * K + col0 + lc);
#endif
}

__device__ __forceinline__ void warp_rmsnorm_128_to_f16(
    const float* __restrict__ x_row,
    const float* __restrict__ w,
    unsigned short* __restrict__ out_row,
    int lane
) {
    int k0 = lane * 4;
    float v0 = x_row[k0 + 0], v1 = x_row[k0 + 1], v2 = x_row[k0 + 2], v3 = x_row[k0 + 3];
    float sq = warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);
    unsigned int* dst = reinterpret_cast<unsigned int*>(out_row);
    dst[lane * 2 + 0] = pack_f2_to_h2(v0 * inv * w[k0 + 0], v1 * inv * w[k0 + 1]);
    dst[lane * 2 + 1] = pack_f2_to_h2(v2 * inv * w[k0 + 2], v3 * inv * w[k0 + 3]);
}

template <int K>
__device__ __forceinline__ void mdu_block_gemm_add_res_128(
    MduSharedMem& smem,
    const unsigned short* __restrict__ a_f16,
    const void* __restrict__ w_base,
    const float* __restrict__ s_base,
    const float* __restrict__ b_base,
    float* __restrict__ x_f32,
    int bid,
    int total_blocks,
    int tid,
    int warp,
    int gid,
    int tid_m
) {
    unsigned short* sA = smem.gemm.sA;
    unsigned short* sB = smem.gemm.sB0;
    // 3 M16-tiles x 4 N32-tiles = 12 block tiles (each warp computes 16x8!)
    for (int tile = bid; tile < MDU_M16 * 4; tile += total_blocks) {
        int mb = tile >> 2;
        int nb = tile & 3;
        int m0 = mb * 16;
        int n0 = nb * 32;
        int wn = warp * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < K; k += 32) {
            load_tile_16x32_f16(sA, a_f16, m0, k, K, tid);
            load_wtile_32x32(sB, w_base, n0, k, K, tid);
            __syncthreads();
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 8) {
                int kk = ks + tid_m * 2;
                unsigned int a0 = *reinterpret_cast<const unsigned int*>(sA + gid * SMEM_STRIDE_32 + kk);
                unsigned int a1 = *reinterpret_cast<const unsigned int*>(sA + (gid + 8) * SMEM_STRIDE_32 + kk);
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(sB + (wn + gid) * SMEM_STRIDE_32 + kk);
                mma_m16n8k8_f32_f16(d0, d1, d2, d3, a0, a1, b0);
            }
            __syncthreads();
        }
        int r0 = m0 + gid, r1 = r0 + 8;
        int c0 = n0 + wn + tid_m * 2, c1 = c0 + 1;
#if QUANT_W8A16
        float sc0 = s_base[c0], sc1 = s_base[c1];
        d0 *= sc0; d2 *= sc0; d1 *= sc1; d3 *= sc1;
#endif
        float bc0 = b_base[c0], bc1 = b_base[c1];
        if (r0 < MDU_S) {
            x_f32[r0 * MDU_D + c0] += d0 + bc0;
            x_f32[r0 * MDU_D + c1] += d1 + bc1;
        }
        if (r1 < MDU_S) {
            x_f32[r1 * MDU_D + c0] += d2 + bc0;
            x_f32[r1 * MDU_D + c1] += d3 + bc1;
        }
    }
}

__device__ __forceinline__ void run_mdu_one_cycle(
    MduSharedMem& smem,
    const MduWeights& W,
    const MduScratch& S,
    unsigned long long* local_gen,
    int total_blocks,
    unsigned int phase,
    unsigned int funct3,
    unsigned int acc_hi,
    unsigned int acc_lo,
    unsigned int op_b,
    unsigned int flags,
    float* debug_logits
) {
    const int bid = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wid = bid * 4 + warp;
    const int n_warps = total_blocks * 4;
    const int gid = lane >> 2;
    const int tid_m = lane & 3;

    // 1. Build 34 tokens into x_f32[0..33, 128] + zero pad [34..47]
    for (int s = wid; s < MDU_S_PAD; s += n_warps) {
        if (s < 32) {
            unsigned int trip = (((acc_hi >> s) & 1u) << 2)
                              | (((acc_lo >> s) & 1u) << 1)
                              | ((op_b >> s) & 1u);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = lane * 4 + i;
                S.x_f32[s * MDU_D + d] = h2f(W.bit_triplet_emb[trip * MDU_D + d])
                                       + h2f(W.bit_pos_baked[s * MDU_D + d]);
            }
        } else if (s < MDU_S) {
            int c = s - 32;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = lane * 4 + i;
                S.x_f32[s * MDU_D + d] = h2f(W.phase_emb[phase * MDU_D + d])
                                       + h2f(W.funct3_emb[funct3 * MDU_D + d])
                                       + h2f(W.flags_emb[flags * MDU_D + d])
                                       + h2f(W.ctrl_slot_emb[c * MDU_D + d]);
            }
        } else {
            unsigned int* hp = reinterpret_cast<unsigned int*>(S.h_f16 + s * MDU_D);
            hp[lane * 2 + 0] = 0u; hp[lane * 2 + 1] = 0u;
            unsigned int* ap = reinterpret_cast<unsigned int*>(S.act_f16 + s * MDU_FF);
            for (int i = lane; i < MDU_FF / 2; i += 32) ap[i] = 0u;
        }
    }
    grid_sync(S.bar_count, S.bar_gen, local_gen, total_blocks);

    // 2. Recurrent body: T=8 loops x L=2 layers = 16 layers
    for (int t = 0; t < MDU_T; ++t) {
        for (int l = 0; l < 2; ++l) {
            // --- loop_emb (l==0) + RMSNorm1 -> h_f16 ---
            for (int s = wid; s < MDU_S; s += n_warps) {
                float* xr = S.x_f32 + s * MDU_D;
                if (l == 0) {
                    int k0 = lane * 4;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) xr[k0 + i] += h2f(W.loop_emb[t * MDU_D + k0 + i]);
                }
                warp_rmsnorm_128_to_f16(xr, W.norm1_w[l], S.h_f16 + s * MDU_D, lane);
            }
            grid_sync(S.bar_count, S.bar_gen, local_gen, total_blocks);

            // --- QKV-Proj + FUSED QK-Norm + 1D-RoPE (3 M16 x 12 N32 = 36 block tiles!) ---
            // BN=32 == MDU_HD=32 -> 1 block computes 16 tokens x 1 complete head of Q, K, or V!
            for (int tile = bid; tile < MDU_M16 * 12; tile += total_blocks) {
                int mb = tile / 12;
                int nb = tile - mb * 12;
                int m0 = mb * 16;
                int n0 = nb * 32;
                int wn = warp * 8;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int k = 0; k < MDU_D; k += 32) {
                    load_tile_16x32_f16(smem.gemm.sA, S.h_f16, m0, k, MDU_D, tid);
                    load_wtile_32x32(smem.gemm.sB0, W.qkv_w[l], n0, k, MDU_D, tid);
                    __syncthreads();
                    #pragma unroll
                    for (int ks = 0; ks < 32; ks += 8) {
                        int kk = ks + tid_m * 2;
                        unsigned int a0 = *reinterpret_cast<const unsigned int*>(smem.gemm.sA + gid * SMEM_STRIDE_32 + kk);
                        unsigned int a1 = *reinterpret_cast<const unsigned int*>(smem.gemm.sA + (gid + 8) * SMEM_STRIDE_32 + kk);
                        unsigned int b0 = *reinterpret_cast<const unsigned int*>(smem.gemm.sB0 + (wn + gid) * SMEM_STRIDE_32 + kk);
                        mma_m16n8k8_f32_f16(d0, d1, d2, d3, a0, a1, b0);
                    }
                    __syncthreads();
                }
                int c0 = n0 + wn + tid_m * 2, c1 = c0 + 1;
#if QUANT_W8A16
                float sc0 = W.qkv_s[l][c0], sc1 = W.qkv_s[l][c1];
                d0 *= sc0; d2 *= sc0; d1 *= sc1; d3 *= sc1;
#endif
                float bc0 = W.qkv_b[l][c0], bc1 = W.qkv_b[l][c1];
                d0 += bc0; d1 += bc1; d2 += bc0; d3 += bc1;

                if (n0 < 256) {
                    int lc0 = wn + tid_m * 2;
                    smem.qk_stage[gid * 32 + lc0 + 0] = d0;
                    smem.qk_stage[gid * 32 + lc0 + 1] = d1;
                    smem.qk_stage[(gid + 8) * 32 + lc0 + 0] = d2;
                    smem.qk_stage[(gid + 8) * 32 + lc0 + 1] = d3;
                    __syncthreads();

                    bool is_q = (n0 < 128);
                    int h_off = is_q ? n0 : (n0 - 128);
                    float scale_w = is_q ? W.q_scale[l][h_off + lane] : W.k_norm_w[l][lane];
                    for (int rr = warp; rr < 16; rr += 4) {
                        int s_glob = m0 + rr;
                        if (s_glob < MDU_S) {
                            float v = smem.qk_stage[rr * 32 + lane];
                            float inv = rsqrtf(warp_sum(v * v) * (1.0f / 32.0f) + 1e-6f);
                            v = v * inv * scale_w;
                            float vp = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                            float r_cos = W.rope_cos[s_glob * 16 + (lane >> 1)];
                            float r_sin = W.rope_sin[s_glob * 16 + (lane >> 1)];
                            float rot = (lane & 1) ? (vp * r_sin + v * r_cos)
                                                   : (v * r_cos - vp * r_sin);
                            if (is_q) S.q_f16[s_glob * MDU_D + h_off + lane] = f2h(rot);
                            else      S.k_f16[s_glob * MDU_D + h_off + lane] = f2h(rot);
                        }
                    }
                    __syncthreads();
                } else {
                    int r0 = m0 + gid, r1 = r0 + 8;
                    int lh = (c0 - 256) >> 1;
                    unsigned int* v_u32 = reinterpret_cast<unsigned int*>(S.v_f16);
                    if (r0 < MDU_S) v_u32[r0 * (MDU_D >> 1) + lh] = pack_f2_to_h2(d0, d1);
                    if (r1 < MDU_S) v_u32[r1 * (MDU_D >> 1) + lh] = pack_f2_to_h2(d2, d3);
                }
            }
            grid_sync(S.bar_count, S.bar_gen, local_gen, total_blocks);

            // --- Tensor-Core FlashDecoding Self-Attention (3 M16 x 4 heads = 12 blocks!) ---
            // Warps 0, 1, 2 handle chunks j0 = 0, 16, 32 (all 34 keys in 1 single shot, ZERO loop!)
            for (int task = bid; task < MDU_M16 * MDU_H; task += total_blocks) {
                int mb = task >> 2;
                int h = task & 3;
                int m0 = mb * 16;
                int h_off = h * MDU_HD;

                // Load Q[m0..m0+15, h_off..+31] into smem.attn_kv.sK[0..16*40], then into 8 regs
                for (int r = warp; r < 16; r += 4) {
                    int sg = m0 + r;
                    smem.attn_kv.sK[r * SMEM_STRIDE_32 + lane] =
                        (sg < MDU_S) ? S.q_f16[sg * MDU_D + h_off + lane] : (unsigned short)0;
                }
                __syncthreads();
                unsigned int q_a0[4], q_a1[4];
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int kk = ks * 8 + tid_m * 2;
                    q_a0[ks] = *reinterpret_cast<const unsigned int*>(smem.attn_kv.sK + gid * SMEM_STRIDE_32 + kk);
                    q_a1[ks] = *reinterpret_cast<const unsigned int*>(smem.attn_kv.sK + (gid + 8) * SMEM_STRIDE_32 + kk);
                }
                __syncthreads();

                float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float o2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float o3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float m_r0 = -1e30f, sum_r0 = 0.0f;
                float m_r1 = -1e30f, sum_r1 = 0.0f;

                if (warp < 3) {
                    int j0 = warp * 16;
                    unsigned short* my_sK = smem.attn_kv.sK + warp * (16 * SMEM_STRIDE_32);
                    unsigned short* my_sVt = smem.attn_kv.sVt + warp * (32 * SMEM_STRIDE_16);
                    #pragma unroll
                    for (int iter = 0; iter < 2; ++iter) {
                        int idx = iter * 32 + lane;
                        int jr = idx >> 2;
                        int jc = (idx & 3) * 8;
                        int jg = j0 + jr;
                        uint4 kv = (jg < MDU_S)
                            ? *reinterpret_cast<const uint4*>(S.k_f16 + jg * MDU_D + h_off + jc)
                            : make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4*>(my_sK + jr * SMEM_STRIDE_32 + jc) = kv;

                        uint4 vv = (jg < MDU_S)
                            ? *reinterpret_cast<const uint4*>(S.v_f16 + jg * MDU_D + h_off + jc)
                            : make_uint4(0u, 0u, 0u, 0u);
                        my_sVt[(jc + 0) * SMEM_STRIDE_16 + jr] = (unsigned short)(vv.x & 0xFFFFu);
                        my_sVt[(jc + 1) * SMEM_STRIDE_16 + jr] = (unsigned short)(vv.x >> 16);
                        my_sVt[(jc + 2) * SMEM_STRIDE_16 + jr] = (unsigned short)(vv.y & 0xFFFFu);
                        my_sVt[(jc + 3) * SMEM_STRIDE_16 + jr] = (unsigned short)(vv.y >> 16);
                        my_sVt[(jc + 4) * SMEM_STRIDE_16 + jr] = (unsigned short)(vv.z & 0xFFFFu);
                        my_sVt[(jc + 5) * SMEM_STRIDE_16 + jr] = (unsigned short)(vv.z >> 16);
                        my_sVt[(jc + 6) * SMEM_STRIDE_16 + jr] = (unsigned short)(vv.w & 0xFFFFu);
                        my_sVt[(jc + 7) * SMEM_STRIDE_16 + jr] = (unsigned short)(vv.w >> 16);
                    }
                    __syncwarp();

                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        int kk = ks * 8 + tid_m * 2;
                        unsigned int bk0 = *reinterpret_cast<const unsigned int*>(my_sK + gid * SMEM_STRIDE_32 + kk);
                        unsigned int bk1 = *reinterpret_cast<const unsigned int*>(my_sK + (gid + 8) * SMEM_STRIDE_32 + kk);
                        mma_m16n8k8_f32_f16(s0, s1, s2, s3, q_a0[ks], q_a1[ks], bk0);
                        mma_m16n8k8_f32_f16(s4, s5, s6, s7, q_a0[ks], q_a1[ks], bk1);
                    }

                    int c0 = j0 + tid_m * 2, c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
                    if (c0 >= MDU_S) { s0 = -1e30f; s2 = -1e30f; }
                    if (c1 >= MDU_S) { s1 = -1e30f; s3 = -1e30f; }
                    if (c2 >= MDU_S) { s4 = -1e30f; s6 = -1e30f; }
                    if (c3 >= MDU_S) { s5 = -1e30f; s7 = -1e30f; }

                    m_r0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
                    m_r0 = fmaxf(m_r0, __shfl_xor_sync(0xFFFFFFFFu, m_r0, 2));
                    m_r0 = fmaxf(m_r0, __shfl_xor_sync(0xFFFFFFFFu, m_r0, 1));
                    m_r1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
                    m_r1 = fmaxf(m_r1, __shfl_xor_sync(0xFFFFFFFFu, m_r1, 2));
                    m_r1 = fmaxf(m_r1, __shfl_xor_sync(0xFFFFFFFFu, m_r1, 1));

                    float p0 = __expf(s0 - m_r0), p1 = __expf(s1 - m_r0);
                    float p4 = __expf(s4 - m_r0), p5 = __expf(s5 - m_r0);
                    float p2 = __expf(s2 - m_r1), p3 = __expf(s3 - m_r1);
                    float p6 = __expf(s6 - m_r1), p7 = __expf(s7 - m_r1);

                    sum_r0 = p0 + p1 + p4 + p5;
                    sum_r0 += __shfl_xor_sync(0xFFFFFFFFu, sum_r0, 2);
                    sum_r0 += __shfl_xor_sync(0xFFFFFFFFu, sum_r0, 1);
                    sum_r1 = p2 + p3 + p6 + p7;
                    sum_r1 += __shfl_xor_sync(0xFFFFFFFFu, sum_r1, 2);
                    sum_r1 += __shfl_xor_sync(0xFFFFFFFFu, sum_r1, 1);

                    unsigned int pa0_0 = pack_f2_to_h2(p0, p1);
                    unsigned int pa1_0 = pack_f2_to_h2(p2, p3);
                    unsigned int pa0_1 = pack_f2_to_h2(p4, p5);
                    unsigned int pa1_1 = pack_f2_to_h2(p6, p7);

                    #pragma unroll
                    for (int dn = 0; dn < 4; ++dn) {
                        int v_row = dn * 8 + gid;
                        unsigned int bv0 = *reinterpret_cast<const unsigned int*>(my_sVt + v_row * SMEM_STRIDE_16 + tid_m * 2);
                        unsigned int bv1 = *reinterpret_cast<const unsigned int*>(my_sVt + v_row * SMEM_STRIDE_16 + 8 + tid_m * 2);
                        mma_m16n8k8_f32_f16(o0[dn], o1[dn], o2[dn], o3[dn], pa0_0, pa1_0, bv0);
                        mma_m16n8k8_f32_f16(o0[dn], o1[dn], o2[dn], o3[dn], pa0_1, pa1_1, bv1);
                    }
                }
                __syncthreads();

                if (warp < 3) {
                    float* my_op = smem.attn_merge.o_part + warp * (16 * 32);
                    #pragma unroll
                    for (int dn = 0; dn < 4; ++dn) {
                        int col0 = dn * 8 + tid_m * 2;
                        my_op[gid * 32 + col0 + 0] = o0[dn];
                        my_op[gid * 32 + col0 + 1] = o1[dn];
                        my_op[(gid + 8) * 32 + col0 + 0] = o2[dn];
                        my_op[(gid + 8) * 32 + col0 + 1] = o3[dn];
                    }
                    if (tid_m == 0) {
                        smem.attn_merge.m_part[warp * 16 + gid] = m_r0;
                        smem.attn_merge.s_part[warp * 16 + gid] = sum_r0;
                        smem.attn_merge.m_part[warp * 16 + gid + 8] = m_r1;
                        smem.attn_merge.s_part[warp * 16 + gid + 8] = sum_r1;
                    }
                }
                __syncthreads();

                for (int r = warp; r < 16; r += 4) {
                    int sg = m0 + r;
                    if (sg < MDU_S) {
                        float m0p = smem.attn_merge.m_part[0 * 16 + r];
                        float m1p = smem.attn_merge.m_part[1 * 16 + r];
                        float m2p = smem.attn_merge.m_part[2 * 16 + r];
                        float mf = fmaxf(fmaxf(m0p, m1p), m2p);
                        float w0 = __expf(m0p - mf);
                        float w1 = __expf(m1p - mf);
                        float w2 = __expf(m2p - mf);
                        float denom = w0 * smem.attn_merge.s_part[0 * 16 + r]
                                    + w1 * smem.attn_merge.s_part[1 * 16 + r]
                                    + w2 * smem.attn_merge.s_part[2 * 16 + r];
                        float val = w0 * smem.attn_merge.o_part[(0 * 16 + r) * 32 + lane]
                                  + w1 * smem.attn_merge.o_part[(1 * 16 + r) * 32 + lane]
                                  + w2 * smem.attn_merge.o_part[(2 * 16 + r) * 32 + lane];
                        S.h_f16[sg * MDU_D + h_off + lane] = f2h(val / denom);
                    }
                }
                __syncthreads();
            }
            grid_sync(S.bar_count, S.bar_gen, local_gen, total_blocks);

            // --- Out-Proj + Residual (12 block tiles of 16x32) ---
            mdu_block_gemm_add_res_128<MDU_D>(
                smem, S.h_f16, W.o_w[l], W.o_s[l], W.o_b[l], S.x_f32, bid, total_blocks, tid, warp, gid, tid_m
            );
            grid_sync(S.bar_count, S.bar_gen, local_gen, total_blocks);

            // --- RMSNorm2 -> h_f16 ---
            for (int s = wid; s < MDU_S; s += n_warps) {
                warp_rmsnorm_128_to_f16(S.x_f32 + s * MDU_D, W.norm2_w[l], S.h_f16 + s * MDU_D, lane);
            }
            grid_sync(S.bar_count, S.bar_gen, local_gen, total_blocks);

            // --- Fused SwiGLU W12: 3 M16 x 11 N32-pair = 33 block tiles sharing sA! ---
            for (int tile = bid; tile < MDU_M16 * 11; tile += total_blocks) {
                int mb = tile / 11;
                int nb = tile - mb * 11;
                int m0 = mb * 16;
                int n0 = nb * 32;
                int wn = warp * 8;
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                #pragma unroll
                for (int k = 0; k < MDU_D; k += 32) {
                    load_tile_16x32_f16(smem.gemm.sA, S.h_f16, m0, k, MDU_D, tid);
                    load_wtile_32x32(smem.gemm.sB0, W.w12_w[l], n0, k, MDU_D, tid);
                    load_wtile_32x32(smem.gemm.sB1, W.w12_w[l], n0 + MDU_FF, k, MDU_D, tid);
                    __syncthreads();
                    #pragma unroll
                    for (int ks = 0; ks < 32; ks += 8) {
                        int kk = ks + tid_m * 2;
                        unsigned int a0 = *reinterpret_cast<const unsigned int*>(smem.gemm.sA + gid * SMEM_STRIDE_32 + kk);
                        unsigned int a1 = *reinterpret_cast<const unsigned int*>(smem.gemm.sA + (gid + 8) * SMEM_STRIDE_32 + kk);
                        unsigned int bg = *reinterpret_cast<const unsigned int*>(smem.gemm.sB0 + (wn + gid) * SMEM_STRIDE_32 + kk);
                        unsigned int bu = *reinterpret_cast<const unsigned int*>(smem.gemm.sB1 + (wn + gid) * SMEM_STRIDE_32 + kk);
                        mma_m16n8k8_f32_f16(g0, g1, g2, g3, a0, a1, bg);
                        mma_m16n8k8_f32_f16(u0, u1, u2, u3, a0, a1, bu);
                    }
                    __syncthreads();
                }
                int r0 = m0 + gid, r1 = r0 + 8;
                int c0 = n0 + wn + tid_m * 2, c1 = c0 + 1;
#if QUANT_W8A16
                float sg0 = W.w12_s[l][c0], sg1 = W.w12_s[l][c1];
                float su0 = W.w12_s[l][c0 + MDU_FF], su1 = W.w12_s[l][c1 + MDU_FF];
                g0 *= sg0; g2 *= sg0; g1 *= sg1; g3 *= sg1;
                u0 *= su0; u2 *= su0; u1 *= su1; u3 *= su1;
#endif
                float bg0 = W.w12_b[l][c0], bg1 = W.w12_b[l][c1];
                float bu0 = W.w12_b[l][c0 + MDU_FF], bu1 = W.w12_b[l][c1 + MDU_FF];
                g0 += bg0; g1 += bg1; g2 += bg0; g3 += bg1;
                u0 += bu0; u1 += bu1; u2 += bu0; u3 += bu1;
                unsigned int* dst_act = reinterpret_cast<unsigned int*>(S.act_f16);
                int ch = c0 >> 1;
                if (r0 < MDU_S) dst_act[r0 * (MDU_FF >> 1) + ch] = pack_f2_to_h2(
                    (g0 / (1.0f + __expf(-g0))) * u0, (g1 / (1.0f + __expf(-g1))) * u1
                );
                if (r1 < MDU_S) dst_act[r1 * (MDU_FF >> 1) + ch] = pack_f2_to_h2(
                    (g2 / (1.0f + __expf(-g2))) * u2, (g3 / (1.0f + __expf(-g3))) * u3
                );
            }
            grid_sync(S.bar_count, S.bar_gen, local_gen, total_blocks);

            // --- FFN W3 + Residual (12 block tiles of 16x32, K = 352 = 11 * 32) ---
            mdu_block_gemm_add_res_128<MDU_FF>(
                smem, S.act_f16, W.w3_w[l], W.w3_s[l], W.w3_b[l], S.x_f32, bid, total_blocks, tid, warp, gid, tid_m
            );
            grid_sync(S.bar_count, S.bar_gen, local_gen, total_blocks);
        }
    }

    // 3. Final RMSNorm + Exact FP32 Readout Heads
    for (int s = wid; s < 33; s += n_warps) {
        const float* xr = S.x_f32 + s * MDU_D;
        int k0 = lane * 4;
        float v0 = xr[k0 + 0], v1 = xr[k0 + 1], v2 = xr[k0 + 2], v3 = xr[k0 + 3];
        float inv = rsqrtf(warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) * (1.0f / 128.0f) + 1e-6f);
        float h0 = v0 * inv * W.final_norm_w[k0 + 0];
        float h1 = v1 * inv * W.final_norm_w[k0 + 1];
        float h2 = v2 * inv * W.final_norm_w[k0 + 2];
        float h3 = v3 * inv * W.final_norm_w[k0 + 3];

        if (s < 32) {
            float l_hi = warp_sum(h0 * W.head_hi_w[k0 + 0] + h1 * W.head_hi_w[k0 + 1]
                                + h2 * W.head_hi_w[k0 + 2] + h3 * W.head_hi_w[k0 + 3]) + W.head_hi_b[0];
            float l_lo = warp_sum(h0 * W.head_lo_w[k0 + 0] + h1 * W.head_lo_w[k0 + 1]
                                + h2 * W.head_lo_w[k0 + 2] + h3 * W.head_lo_w[k0 + 3]) + W.head_lo_b[0];
            float l_b  = warp_sum(h0 * W.head_b_w[k0 + 0]  + h1 * W.head_b_w[k0 + 1]
                                + h2 * W.head_b_w[k0 + 2]  + h3 * W.head_b_w[k0 + 3])  + W.head_b_b[0];
            if (lane == 0) {
                S.out_bits[s] = ((l_hi > 0.0f) ? 1u : 0u)
                              | ((l_lo > 0.0f) ? 2u : 0u)
                              | ((l_b  > 0.0f) ? 4u : 0u);
                if (debug_logits != nullptr) {
                    debug_logits[s] = l_hi;
                    debug_logits[32 + s] = l_lo;
                    debug_logits[64 + s] = l_b;
                }
            }
        } else {
            float l0 = warp_sum(h0 * W.head_fl_w[k0 + 0] + h1 * W.head_fl_w[k0 + 1]
                              + h2 * W.head_fl_w[k0 + 2] + h3 * W.head_fl_w[k0 + 3]) + W.head_fl_b[0];
            float l1 = warp_sum(h0 * W.head_fl_w[MDU_D + k0 + 0] + h1 * W.head_fl_w[MDU_D + k0 + 1]
                              + h2 * W.head_fl_w[MDU_D + k0 + 2] + h3 * W.head_fl_w[MDU_D + k0 + 3]) + W.head_fl_b[1];
            if (lane == 0) {
                S.out_bits[32] = ((l0 > 0.0f) ? 1u : 0u) | ((l1 > 0.0f) ? 2u : 0u);
                if (debug_logits != nullptr) {
                    debug_logits[96] = l0;
                    debug_logits[97] = l1;
                }
            }
        }
    }
    grid_sync(S.bar_count, S.bar_gen, local_gen, total_blocks);
}

extern "C" __global__ void mdu_persistent_exec(
    MduWeights W,
    MduScratch S,
    int total_blocks,
    unsigned int funct3,
    unsigned int rs1,
    unsigned int rs2,
    unsigned int enable_skip_zero,
    unsigned int* out_host_mapped
) {
    unsigned long long local_gen;
    asm volatile("ld.acquire.gpu.u64 %0, [%1];" : "=l"(local_gen) : "l"(S.bar_gen));

    __shared__ __align__(16) MduSharedMem smem;

    unsigned int acc_hi = 0u;
    unsigned int acc_lo = rs1;
    unsigned int op_b   = rs2;
    unsigned int flags  = 0u;

    // --- Cycle 0: INIT ---
    run_mdu_one_cycle(smem, W, S, &local_gen, total_blocks, 0u, funct3, acc_hi, acc_lo, op_b, flags, nullptr);

    if (threadIdx.x < 32) {
        unsigned int packed = S.out_bits[threadIdx.x];
        unsigned int hi = __ballot_sync(0xFFFFFFFFu, (packed & 1u) != 0u);
        unsigned int lo = __ballot_sync(0xFFFFFFFFu, (packed & 2u) != 0u);
        unsigned int ob = __ballot_sync(0xFFFFFFFFu, (packed & 4u) != 0u);
        if (threadIdx.x == 0) {
            smem.state[0] = hi;
            smem.state[1] = lo;
            smem.state[2] = ob;
            smem.state[3] = S.out_bits[32];
        }
    }
    __syncthreads();
    acc_hi = smem.state[0];
    acc_lo = smem.state[1];
    op_b   = smem.state[2];
    flags  = smem.state[3];

    int rem_steps = 16;
    if (enable_skip_zero) {
        if ((flags & 2u) != 0u) {
            rem_steps = 0;
        } else if (funct3 >= 4u) {
            if (acc_lo == 0u) {
                rem_steps = 0;
            } else {
                int sk = __clz(acc_lo) >> 1;
                acc_lo <<= (sk << 1);
                rem_steps = 16 - sk;
            }
        } else {
            if (acc_lo == 0u || op_b == 0u) {
                acc_hi = 0u;
                acc_lo = 0u;
                rem_steps = 0;
            } else {
                int sk = (__ffs(acc_lo) - 1) >> 1;
                acc_lo >>= (sk << 1);
                rem_steps = 16 - sk;
            }
        }
    }

    // --- Cycles 1..rem_steps: Radix-4 STEPs ---
    for (int st = 0; st < rem_steps; ++st) {
        run_mdu_one_cycle(smem, W, S, &local_gen, total_blocks, 1u, funct3, acc_hi, acc_lo, op_b, flags, nullptr);
        if (threadIdx.x < 32) {
            unsigned int packed = S.out_bits[threadIdx.x];
            unsigned int hi = __ballot_sync(0xFFFFFFFFu, (packed & 1u) != 0u);
            unsigned int lo = __ballot_sync(0xFFFFFFFFu, (packed & 2u) != 0u);
            if (threadIdx.x == 0) {
                smem.state[0] = hi;
                smem.state[1] = lo;
            }
        }
        __syncthreads();
        acc_hi = smem.state[0];
        acc_lo = smem.state[1];
    }

    // --- Final Cycle: FINAL ---
    run_mdu_one_cycle(smem, W, S, &local_gen, total_blocks, 2u, funct3, acc_hi, acc_lo, op_b, flags, nullptr);

    if (blockIdx.x == 0 && threadIdx.x < 32) {
        unsigned int packed = S.out_bits[threadIdx.x];
        unsigned int res = __ballot_sync(0xFFFFFFFFu, (packed & 2u) != 0u);
        if (threadIdx.x == 0) {
            out_host_mapped[0] = res;
            out_host_mapped[1] = (unsigned int)(2 + rem_steps);
        }
    }
}

extern "C" __global__ void mdu_single_step_debug(
    MduWeights W,
    MduScratch S,
    int total_blocks,
    unsigned int phase,
    unsigned int funct3,
    unsigned int acc_hi,
    unsigned int acc_lo,
    unsigned int op_b,
    unsigned int flags,
    float* out_logits
) {
    unsigned long long local_gen;
    asm volatile("ld.acquire.gpu.u64 %0, [%1];" : "=l"(local_gen) : "l"(S.bar_gen));
    __shared__ __align__(16) MduSharedMem smem;
    run_mdu_one_cycle(smem, W, S, &local_gen, total_blocks, phase, funct3, acc_hi, acc_lo, op_b, flags, out_logits);
}
