// Native CUDA C++ Cooperative Persistent Shared-Memory-Tiled Tensor-Core Megakernel
// for Lain-V W=4 Superscalar RV32I CPU (Turing sm_75 `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`).
//
// Key Optimizations:
//   1. Pre-baked CA K/V lookup tables & reinjection tables (zero inst encoder, zero CA KV GEMM, zero reinj GEMM)
//   2. BM=32 x BN=32 Shared-Memory Block-Tiled Tensor Core GEMM with 128-bit coalesced uint4 (FP16) /
//      64-bit coalesced uint2 (W8A16) global loads and zero-bank-conflict smem layout (stride 40 halves)
//   3. Fused SwiGLU W12 sharing sA tile across gate & up projections
//   4. Shared-Memory Head-Tiled FlashAttention (8 query tokens share every 32x32 sK/sV tile, 1 expf/key)
//   5. Entire 24-layer window + exact FP32 hardware bus readout in ONE cooperative kernel launch!

#ifndef QUANT_W8A16
#define QUANT_W8A16 0
#endif

static constexpr int CPU_S = 172;
static constexpr int CPU_S_PAD = 192; // 6 * 32
static constexpr int CPU_M32 = 6;
static constexpr int CPU_INST_S = 128;
static constexpr int CPU_D = 256;
static constexpr int CPU_H = 8;
static constexpr int CPU_HD = 32;
static constexpr int CPU_FF = 688;
static constexpr int CPU_T = 12;

static constexpr int SMEM_STRIDE_32 = 40; // 32 + 8 padding halves -> 80 bytes (16B aligned, bank-conflict free)
static constexpr int SMEM_STRIDE_16 = 24; // 16 + 8 padding halves -> 48 bytes (16B aligned, bank-conflict free)

struct CpuWeights {
    const unsigned short* ca_k_table;
    const unsigned short* ca_v_table;

    const unsigned short* w_bit_state;
    const unsigned short* w_pos_lane;
    const unsigned short* w_ctrl_init;
    const unsigned short* w_pc_bit;
    const unsigned short* w_pc_pos;
    const unsigned short* w_glob_init;

    const unsigned short* reinj_bit_state;
    const unsigned short* reinj_pos_lane;
    const unsigned short* reinj_ctrl;
    const unsigned short* reinj_pc_bit;
    const unsigned short* reinj_pc_pos;
    const unsigned short* reinj_glob;

    const unsigned short* loop_step_emb;
    const float* rope2d_cos;
    const float* rope2d_sin;

    const float* norm_ca_w;
    const float* norm_ca_b;
    const void*  ca_q_w;
    const float* ca_q_s;
    const float* ca_q_b;
    const float* ca_q_scale;
    const void*  ca_o_w;
    const float* ca_o_s;
    const float* ca_o_b;

    const float* norm_sa_w[2];
    const float* norm_sa_b[2];
    const void*  sa_qkv_w[2];
    const float* sa_qkv_s[2];
    const float* sa_qkv_b[2];
    const float* sa_q_scale[2];
    const float* sa_k_norm_w[2];
    const void*  sa_o_w[2];
    const float* sa_o_s[2];
    const float* sa_o_b[2];

    const float* norm_ffn_w[2];
    const float* norm_ffn_b[2];
    const void*  w12_w[2];
    const float* w12_s[2];
    const float* w12_b[2];
    const void*  w3_w[2];
    const float* w3_s[2];
    const float* w3_b[2];

    const float* final_norm_w;
    const float* final_norm_b;
    const float* bit_head_w;
    const float* bit_head_b;
    const float* commit_head_w;
    const float* commit_head_b;
    const float* rd_we_head_w;
    const float* rd_we_head_b;
    const float* mem_op_head_w;
    const float* mem_op_head_b;
    const float* next_pc_head_w;
    const float* next_pc_head_b;
    const float* halt_head_w;
    const float* halt_head_b;
};

struct CpuScratch {
    unsigned short* ca_k_f16;    // [128, 256]
    unsigned short* ca_v_f16;    // [128, 256]
    float* w_f32;                // [192, 256]
    unsigned short* reinj_f16;   // [172, 256]
    unsigned short* h_f16;       // [192, 256]
    float* q_f32;                // [172, 256]
    unsigned short* k_f16;       // [172, 256]
    unsigned short* v_f16;       // [172, 256]
    float* k_raw_f32;            // [172, 256]
    unsigned short* act_f16;     // [192, 688]
    unsigned int* out_bit_flags; // [128]
    unsigned int* out_pc_bits;   // [32]
    unsigned int* out_ctrl;      // [16]
    int* bar_count;
    unsigned long long* bar_gen;
};

struct CpuWindowInput {
    unsigned int pc_base;
    unsigned int insts[4];
    unsigned int rs1_vals[4];
    unsigned int rs2_vals[4];
};

struct CpuWindowOut {
    unsigned int alu_out[4];
    unsigned int mem_wdata[4];
    unsigned int commit[4];
    unsigned int rd_we[4];
    unsigned int mem_op[4];
    unsigned int next_pc;
    unsigned int halt;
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

__device__ __forceinline__ uint2 unpack_i8x4_to_h2x2(unsigned int raw) {
    uint2 out;
    out.x = pack_f2_to_h2((float)(signed char)(raw & 0xFFu),         (float)(signed char)((raw >> 8) & 0xFFu));
    out.y = pack_f2_to_h2((float)(signed char)((raw >> 16) & 0xFFu), (float)(signed char)((raw >> 24) & 0xFFu));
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

// Coalesced load of 32x32 FP16 tile from global [rows, K] into smem[32][SMEM_STRIDE_32]
__device__ __forceinline__ void load_tile_32x32_f16(
    unsigned short* __restrict__ smem,
    const unsigned short* __restrict__ src,
    int row0,
    int col0,
    int K,
    int tid
) {
    int lr = tid >> 2;         // 0..31
    int lc = (tid & 3) * 8;    // 0, 8, 16, 24
    uint4 v = *reinterpret_cast<const uint4*>(src + (row0 + lr) * K + col0 + lc);
    *reinterpret_cast<uint4*>(smem + lr * SMEM_STRIDE_32 + lc) = v;
}

// Coalesced load of 32x32 weight tile (FP16 or W8A16) into smem[32][SMEM_STRIDE_32]
__device__ __forceinline__ void load_wtile_32x32(
    unsigned short* __restrict__ smem,
    const void* __restrict__ w_base,
    int row0,
    int col0,
    int K,
    int max_rows,
    int tid
) {
    int lr = tid >> 2;         // 0..31
    int lc = (tid & 3) * 8;    // 0, 8, 16, 24
    int r = row0 + lr;
    uint4 v;
    if (r < max_rows) {
#if QUANT_W8A16
        const unsigned char* wb = reinterpret_cast<const unsigned char*>(w_base);
        uint2 raw = *reinterpret_cast<const uint2*>(wb + r * K + col0 + lc);
        v = unpack_i8x8_to_h2x4(raw);
#else
        const unsigned short* wh = reinterpret_cast<const unsigned short*>(w_base);
        v = *reinterpret_cast<const uint4*>(wh + r * K + col0 + lc);
#endif
    } else {
        v = make_uint4(0u, 0u, 0u, 0u);
    }
    *reinterpret_cast<uint4*>(smem + lr * SMEM_STRIDE_32 + lc) = v;
}

// Coalesced load of 32x16 FP16 tile from global [rows, K] into smem[32][SMEM_STRIDE_16]
__device__ __forceinline__ void load_tile_32x16_f16(
    unsigned short* __restrict__ smem,
    const unsigned short* __restrict__ src,
    int row0,
    int col0,
    int K,
    int tid
) {
    int lr = tid >> 2;         // 0..31
    int lc = (tid & 3) * 4;    // 0, 4, 8, 12
    uint2 v = *reinterpret_cast<const uint2*>(src + (row0 + lr) * K + col0 + lc);
    *reinterpret_cast<uint2*>(smem + lr * SMEM_STRIDE_16 + lc) = v;
}

// Coalesced load of 32x16 weight tile (FP16 or W8A16) into smem[32][SMEM_STRIDE_16]
__device__ __forceinline__ void load_wtile_32x16(
    unsigned short* __restrict__ smem,
    const void* __restrict__ w_base,
    int row0,
    int col0,
    int K,
    int tid
) {
    int lr = tid >> 2;
    int lc = (tid & 3) * 4;
    int r = row0 + lr;
#if QUANT_W8A16
    const unsigned char* wb = reinterpret_cast<const unsigned char*>(w_base);
    unsigned int raw = *reinterpret_cast<const unsigned int*>(wb + r * K + col0 + lc);
    *reinterpret_cast<uint2*>(smem + lr * SMEM_STRIDE_16 + lc) = unpack_i8x4_to_h2x2(raw);
#else
    const unsigned short* wh = reinterpret_cast<const unsigned short*>(w_base);
    uint2 v = *reinterpret_cast<const uint2*>(wh + r * K + col0 + lc);
    *reinterpret_cast<uint2*>(smem + lr * SMEM_STRIDE_16 + lc) = v;
#endif
}

// Exact nn.LayerNorm(256, eps=1e-5) -> h_f16 (1 warp per token, 8 elements/lane)
__device__ __forceinline__ void warp_layernorm_256_to_f16(
    const float* __restrict__ x_row,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    unsigned short* __restrict__ out_row,
    int lane
) {
    int k0 = lane * 8;
    float v[8];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = x_row[k0 + i];
        sum += v[i];
    }
    float mean = warp_sum(sum) * (1.0f / 256.0f);
    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float d = v[i] - mean;
        v[i] = d;
        var_sum += d * d;
    }
    float inv = rsqrtf(warp_sum(var_sum) * (1.0f / 256.0f) + 1e-5f);
    unsigned int* dst = reinterpret_cast<unsigned int*>(out_row);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c0 = k0 + i * 2;
        float y0 = v[i * 2 + 0] * inv * ln_w[c0 + 0] + ln_b[c0 + 0];
        float y1 = v[i * 2 + 1] * inv * ln_w[c0 + 1] + ln_b[c0 + 1];
        dst[lane * 4 + i] = pack_f2_to_h2(y0, y1);
    }
}

// Block-tiled BM=32 x BN=32 Tensor Core GEMM adding into w_f32[172, 256] (K=256 with BK=32)
__device__ __forceinline__ void block_gemm_256x256_add_res(
    unsigned short* __restrict__ sA,
    unsigned short* __restrict__ sB,
    const unsigned short* __restrict__ a_f16,
    const void* __restrict__ w_base,
    const float* __restrict__ s_base,
    const float* __restrict__ b_base,
    float* __restrict__ w_f32,
    int bid,
    int total_blocks,
    int tid,
    int warp,
    int gid,
    int tid_m
) {
    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 16;
    // 6 M-tiles x 8 N-tiles = 48 block tiles
    for (int tile = bid; tile < CPU_M32 * 8; tile += total_blocks) {
        int mb = tile >> 3;
        int nb = tile & 7;
        int m0 = mb * 32;
        int n0 = nb * 32;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

        #pragma unroll
        for (int k = 0; k < CPU_D; k += 32) {
            load_tile_32x32_f16(sA, a_f16, m0, k, CPU_D, tid);
            load_wtile_32x32(sB, w_base, n0, k, CPU_D, CPU_D, tid);
            __syncthreads();
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 8) {
                int kk = ks + tid_m * 2;
                unsigned int a0 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid) * SMEM_STRIDE_32 + kk);
                unsigned int a1 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid + 8) * SMEM_STRIDE_32 + kk);
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(sB + (wn + gid) * SMEM_STRIDE_32 + kk);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(sB + (wn + gid + 8) * SMEM_STRIDE_32 + kk);
                mma_m16n8k8_f32_f16(d0, d1, d2, d3, a0, a1, b0);
                mma_m16n8k8_f32_f16(e0, e1, e2, e3, a0, a1, b1);
            }
            __syncthreads();
        }

        int r0 = m0 + wm + gid;
        int r1 = r0 + 8;
        int c0 = n0 + wn + tid_m * 2;
        int c1 = c0 + 1;
        int c2 = c0 + 8;
        int c3 = c2 + 1;
#if QUANT_W8A16
        float sc0 = s_base[c0], sc1 = s_base[c1], sc2 = s_base[c2], sc3 = s_base[c3];
        d0 *= sc0; d2 *= sc0; d1 *= sc1; d3 *= sc1;
        e0 *= sc2; e2 *= sc2; e1 *= sc3; e3 *= sc3;
#endif
        float bc0 = b_base[c0], bc1 = b_base[c1], bc2 = b_base[c2], bc3 = b_base[c3];
        if (r0 < CPU_S) {
            w_f32[r0 * CPU_D + c0] += d0 + bc0;
            w_f32[r0 * CPU_D + c1] += d1 + bc1;
            w_f32[r0 * CPU_D + c2] += e0 + bc2;
            w_f32[r0 * CPU_D + c3] += e1 + bc3;
        }
        if (r1 < CPU_S) {
            w_f32[r1 * CPU_D + c0] += d2 + bc0;
            w_f32[r1 * CPU_D + c1] += d3 + bc1;
            w_f32[r1 * CPU_D + c2] += e2 + bc2;
            w_f32[r1 * CPU_D + c3] += e3 + bc3;
        }
    }
}

// Block-tiled BM=32 x BN=32 Tensor Core GEMM for FFN W3 adding into w_f32[172, 256] (K=688 with BK=16)
__device__ __forceinline__ void block_gemm_688x256_add_res(
    unsigned short* __restrict__ sA,
    unsigned short* __restrict__ sB,
    const unsigned short* __restrict__ act_f16,
    const void* __restrict__ w_base,
    const float* __restrict__ s_base,
    const float* __restrict__ b_base,
    float* __restrict__ w_f32,
    int bid,
    int total_blocks,
    int tid,
    int warp,
    int gid,
    int tid_m
) {
    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 16;
    for (int tile = bid; tile < CPU_M32 * 8; tile += total_blocks) {
        int mb = tile >> 3;
        int nb = tile & 7;
        int m0 = mb * 32;
        int n0 = nb * 32;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

        #pragma unroll 4
        for (int k = 0; k < CPU_FF; k += 16) {
            load_tile_32x16_f16(sA, act_f16, m0, k, CPU_FF, tid);
            load_wtile_32x16(sB, w_base, n0, k, CPU_FF, tid);
            __syncthreads();
            #pragma unroll
            for (int ks = 0; ks < 16; ks += 8) {
                int kk = ks + tid_m * 2;
                unsigned int a0 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid) * SMEM_STRIDE_16 + kk);
                unsigned int a1 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid + 8) * SMEM_STRIDE_16 + kk);
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(sB + (wn + gid) * SMEM_STRIDE_16 + kk);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(sB + (wn + gid + 8) * SMEM_STRIDE_16 + kk);
                mma_m16n8k8_f32_f16(d0, d1, d2, d3, a0, a1, b0);
                mma_m16n8k8_f32_f16(e0, e1, e2, e3, a0, a1, b1);
            }
            __syncthreads();
        }

        int r0 = m0 + wm + gid;
        int r1 = r0 + 8;
        int c0 = n0 + wn + tid_m * 2;
        int c1 = c0 + 1;
        int c2 = c0 + 8;
        int c3 = c2 + 1;
#if QUANT_W8A16
        float sc0 = s_base[c0], sc1 = s_base[c1], sc2 = s_base[c2], sc3 = s_base[c3];
        d0 *= sc0; d2 *= sc0; d1 *= sc1; d3 *= sc1;
        e0 *= sc2; e2 *= sc2; e1 *= sc3; e3 *= sc3;
#endif
        float bc0 = b_base[c0], bc1 = b_base[c1], bc2 = b_base[c2], bc3 = b_base[c3];
        if (r0 < CPU_S) {
            w_f32[r0 * CPU_D + c0] += d0 + bc0;
            w_f32[r0 * CPU_D + c1] += d1 + bc1;
            w_f32[r0 * CPU_D + c2] += e0 + bc2;
            w_f32[r0 * CPU_D + c3] += e1 + bc3;
        }
        if (r1 < CPU_S) {
            w_f32[r1 * CPU_D + c0] += d2 + bc0;
            w_f32[r1 * CPU_D + c1] += d3 + bc1;
            w_f32[r1 * CPU_D + c2] += e2 + bc2;
            w_f32[r1 * CPU_D + c3] += e3 + bc3;
        }
    }
}

// Shared-Memory union for GEMM (7.5 KB) and Tensor-Core FlashDecoding Attention (11.0 KB)
struct CpuSharedMem {
    union {
        struct {
            unsigned short sA[32 * SMEM_STRIDE_32];
            unsigned short sB0[32 * SMEM_STRIDE_32];
            unsigned short sB1[32 * SMEM_STRIDE_32];
        } gemm;
        struct {
            unsigned short sK[4 * 16 * SMEM_STRIDE_32];  // 4 warps x [16, 40] f16 (5120 B)
            unsigned short sVt[4 * 32 * SMEM_STRIDE_16]; // 4 warps x [32, 24] f16 (6144 B)
        } attn_kv;
        struct {
            float o_part[4 * 16 * 32];                   // 4 warps x [16, 32] f32 (8192 B)
            float m_part[4 * 16];                        // 4 warps x [16] f32 (256 B)
            float s_part[4 * 16];                        // 4 warps x [16] f32 (256 B)
        } attn_merge;
        float qk_stage[32 * 32];                         // 32 tokens x 32 head_dim f32 (4096 B) for fused QK-Norm+RoPE!
    };
};

// Tensor-Core FlashDecoding Attention (`mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`):
//   - 1 block (4 warps) processes 16 query tokens (1 M-tile) for 1 head (11 * 8 = 88 blocks!)
//   - Each of the 4 warps holds Q[16, 32] permanently in 8 registers and strides over 16-key chunks
//     of K/V (only 2 chunks/warp for CA=128, 2-3 chunks/warp for SA=172!)
//   - Output layout of Q@K^T (`m16n8k8`) is IDENTICAL to input A layout of P@V (`m16n8k8`) -> zero staging!
template <int LEN_KV, bool FUSE_CA_QNORM>
__device__ __forceinline__ void block_tc_flash_attn(
    CpuSharedMem& smem,
    const float* __restrict__ q_f32,          // [172, 256]
    const float* __restrict__ ca_q_scale,     // [256]
    const unsigned short* __restrict__ k_f16, // [LEN_KV, 256]
    const unsigned short* __restrict__ v_f16, // [LEN_KV, 256]
    unsigned short* __restrict__ out_h_f16,   // [192, 256]
    int bid,
    int total_blocks,
    int tid,
    int warp,
    int lane,
    int gid,
    int tid_m
) {
    // 11 M16-tiles (176 >= 172) x 8 heads = 88 block tasks
    const int n_m16 = 11;
    unsigned short* my_sK = smem.attn_kv.sK + warp * (16 * SMEM_STRIDE_32);
    unsigned short* my_sVt = smem.attn_kv.sVt + warp * (32 * SMEM_STRIDE_16);

    for (int task = bid; task < n_m16 * CPU_H; task += total_blocks) {
        int mb = task >> 3;
        int h = task & 7;
        int m0 = mb * 16;
        int h_off = h * CPU_HD;

        // 1. Load Q[m0..m0+15, h_off..h_off+31] into smem (fusing CA Q-Norm if needed), then into 8 regs!
        //    Use warp 0..3 collaboratively: 16 rows x 32 cols -> 4 rows per warp (1 warp per row!)
        //    Wait: 128 threads = 4 warps -> each warp handles 4 rows (r = warp + 4*i)!
        for (int r = warp; r < 16; r += 4) {
            int s_glob = m0 + r;
            float qv = (s_glob < CPU_S) ? q_f32[s_glob * CPU_D + h_off + lane] : 0.0f;
            if (FUSE_CA_QNORM && s_glob < CPU_S) {
                float inv = rsqrtf(warp_sum(qv * qv) * (1.0f / 32.0f) + 1e-6f);
                qv = qv * inv * ca_q_scale[h_off + lane];
            }
            // Temporarily stage normalized FP16 Q[16, 32] in smem.attn_kv.sK[0..16*40]
            smem.attn_kv.sK[r * SMEM_STRIDE_32 + lane] = f2h(qv);
        }
        __syncthreads();

        // All 4 warps load the exact same Q[16, 32] fragment into 8 registers (4 K-steps x 2 regs)!
        unsigned int q_a0[4], q_a1[4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int kk = ks * 8 + tid_m * 2;
            q_a0[ks] = *reinterpret_cast<const unsigned int*>(smem.attn_kv.sK + gid * SMEM_STRIDE_32 + kk);
            q_a1[ks] = *reinterpret_cast<const unsigned int*>(smem.attn_kv.sK + (gid + 8) * SMEM_STRIDE_32 + kk);
        }
        __syncthreads();

        // 2. Per-warp FlashAttention loop over 16-key chunks: j0 = warp*16, warp*16+64, ...
        //    O accumulator: 4 tiles of 8 along HD=32 -> 16 FP32 registers!
        float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float m_r0 = -1e30f, sum_r0 = 0.0f;
        float m_r1 = -1e30f, sum_r1 = 0.0f;

        for (int j0 = warp * 16; j0 < LEN_KV; j0 += 64) {
            // Warp-local cooperative load of K[j0..j0+15, 0..31] -> my_sK[16, 40]
            // and V[j0..j0+15, 0..31] transposed -> my_sVt[32, 24]
            // 32 lanes: each lane loads 16 halves = 2 uint4s (for 2 rows? No: 16 rows x 4 uint4s/row = 64 uint4s = 2/lane!)
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                int idx = iter * 32 + lane;  // 0..63
                int jr = idx >> 2;           // 0..15
                int jc = (idx & 3) * 8;      // 0, 8, 16, 24
                int jg = j0 + jr;
                uint4 kv = (jg < LEN_KV)
                    ? *reinterpret_cast<const uint4*>(k_f16 + jg * CPU_D + h_off + jc)
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(my_sK + jr * SMEM_STRIDE_32 + jc) = kv;

                uint4 vv = (jg < LEN_KV)
                    ? *reinterpret_cast<const uint4*>(v_f16 + jg * CPU_D + h_off + jc)
                    : make_uint4(0u, 0u, 0u, 0u);
                // Store 8 halves of V[jg, jc..jc+7] transposed into my_sVt[jc..jc+7, jr]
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

            // Q[16, 32] @ K[16, 32]^T -> S[16, 16] in (s0..s3 for cols 0..7, s4..s7 for cols 8..15)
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

            // Mask out-of-bounds keys (only active on last SA chunk j0=160 where LEN_KV=172)
            int c0 = j0 + tid_m * 2;
            int c1 = c0 + 1;
            int c2 = c0 + 8;
            int c3 = c2 + 1;
            if (c0 >= LEN_KV) { s0 = -1e30f; s2 = -1e30f; }
            if (c1 >= LEN_KV) { s1 = -1e30f; s3 = -1e30f; }
            if (c2 >= LEN_KV) { s4 = -1e30f; s6 = -1e30f; }
            if (c3 >= LEN_KV) { s5 = -1e30f; s7 = -1e30f; }

            // Exact 4-thread-group row-max for row gid (s0,s1,s4,s5) and row gid+8 (s2,s3,s6,s7)
            float bm0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 2));
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 1));
            float new_m0 = fmaxf(m_r0, bm0);

            float bm1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 2));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 1));
            float new_m1 = fmaxf(m_r1, bm1);

            // Rescale previous accumulators
            float al0 = __expf(m_r0 - new_m0);
            float al1 = __expf(m_r1 - new_m1);
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                o0[d] *= al0; o1[d] *= al0;
                o2[d] *= al1; o3[d] *= al1;
            }
            sum_r0 *= al0; m_r0 = new_m0;
            sum_r1 *= al1; m_r1 = new_m1;

            // Compute unnormalized probabilities (1 __expf per key!)
            float p0 = __expf(s0 - m_r0), p1 = __expf(s1 - m_r0);
            float p4 = __expf(s4 - m_r0), p5 = __expf(s5 - m_r0);
            float p2 = __expf(s2 - m_r1), p3 = __expf(s3 - m_r1);
            float p6 = __expf(s6 - m_r1), p7 = __expf(s7 - m_r1);

            float rs0 = p0 + p1 + p4 + p5;
            rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 2);
            rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 1);
            sum_r0 += rs0;

            float rs1 = p2 + p3 + p6 + p7;
            rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 2);
            rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 1);
            sum_r1 += rs1;

            // Pack P directly into m16n8k8 A-operands (identical register layout -> ZERO staging!)
            unsigned int pa0_0 = pack_f2_to_h2(p0, p1);
            unsigned int pa1_0 = pack_f2_to_h2(p2, p3);
            unsigned int pa0_1 = pack_f2_to_h2(p4, p5);
            unsigned int pa1_1 = pack_f2_to_h2(p6, p7);

            // P[16, 16] @ V[16, 32] -> accumulate into o0..o3[0..3]
            #pragma unroll
            for (int dn = 0; dn < 4; ++dn) {
                int v_row = dn * 8 + gid;
                unsigned int bv0 = *reinterpret_cast<const unsigned int*>(my_sVt + v_row * SMEM_STRIDE_16 + tid_m * 2);
                unsigned int bv1 = *reinterpret_cast<const unsigned int*>(my_sVt + v_row * SMEM_STRIDE_16 + 8 + tid_m * 2);
                mma_m16n8k8_f32_f16(o0[dn], o1[dn], o2[dn], o3[dn], pa0_0, pa1_0, bv0);
                mma_m16n8k8_f32_f16(o0[dn], o1[dn], o2[dn], o3[dn], pa0_1, pa1_1, bv1);
            }
            __syncwarp();
        }

        // 3. Merge the 4 warps' partial FlashAttention results via smem.attn_merge
        __syncthreads();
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
        __syncthreads();

        // 4 warps merge 16 rows (4 rows per warp, 1 lane per head_dim 0..31!)
        for (int r = warp; r < 16; r += 4) {
            int s_glob = m0 + r;
            if (s_glob < CPU_S) {
                float m0p = smem.attn_merge.m_part[0 * 16 + r];
                float m1p = smem.attn_merge.m_part[1 * 16 + r];
                float m2p = smem.attn_merge.m_part[2 * 16 + r];
                float m3p = smem.attn_merge.m_part[3 * 16 + r];
                float mf = fmaxf(fmaxf(m0p, m1p), fmaxf(m2p, m3p));
                float w0 = __expf(m0p - mf);
                float w1 = __expf(m1p - mf);
                float w2 = __expf(m2p - mf);
                float w3 = __expf(m3p - mf);
                float denom = w0 * smem.attn_merge.s_part[0 * 16 + r]
                            + w1 * smem.attn_merge.s_part[1 * 16 + r]
                            + w2 * smem.attn_merge.s_part[2 * 16 + r]
                            + w3 * smem.attn_merge.s_part[3 * 16 + r];
                float val = w0 * smem.attn_merge.o_part[(0 * 16 + r) * 32 + lane]
                          + w1 * smem.attn_merge.o_part[(1 * 16 + r) * 32 + lane]
                          + w2 * smem.attn_merge.o_part[(2 * 16 + r) * 32 + lane]
                          + w3 * smem.attn_merge.o_part[(3 * 16 + r) * 32 + lane];
                out_h_f16[s_glob * CPU_D + h_off + lane] = f2h(val / denom);
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void cpu_w4_persistent_exec(
    CpuWeights W,
    CpuScratch S,
    int total_blocks,
    CpuWindowInput inp,
    CpuWindowOut* out_host_mapped
) {
    unsigned long long local_gen;
    asm volatile("ld.acquire.gpu.u64 %0, [%1];" : "=l"(local_gen) : "l"(S.bar_gen));

    const int bid = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wid = bid * 4 + warp;
    const int n_warps = total_blocks * 4;
    const int gid = lane >> 2;
    const int tid_m = lane & 3;
    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 16;

    // 11 KB aligned Shared Memory union (shared across GEMMs and Tensor-Core FlashDecoding Attention)
    __shared__ __align__(16) CpuSharedMem smem;
    unsigned short* sA = smem.gemm.sA;
    unsigned short* sB0 = smem.gemm.sB0;
    unsigned short* sB1 = smem.gemm.sB1;

    // =========================================================================
    // Stage 0: Zero-GEMM Table Lookup Init
    // =========================================================================
    for (int j = wid; j < CPU_INST_S; j += n_warps) {
        int w_lane = j >> 5;
        int bit_p = j & 31;
        unsigned int bit_v = (inp.insts[w_lane] >> bit_p) & 1u;
        int tbl_row = (j << 1) + (int)bit_v;
        const uint4* src_k = reinterpret_cast<const uint4*>(W.ca_k_table + tbl_row * CPU_D);
        const uint4* src_v = reinterpret_cast<const uint4*>(W.ca_v_table + tbl_row * CPU_D);
        uint4* dst_k = reinterpret_cast<uint4*>(S.ca_k_f16 + j * CPU_D);
        uint4* dst_v = reinterpret_cast<uint4*>(S.ca_v_f16 + j * CPU_D);
        dst_k[lane] = src_k[lane];
        dst_v[lane] = src_v[lane];
    }

    for (int s = wid; s < CPU_S_PAD; s += n_warps) {
        if (s < 128) {
            int w_lane = s >> 5;
            int bit_p = s & 31;
            unsigned int pc_w = inp.pc_base + (unsigned int)(w_lane * 4);
            unsigned int bs = ((pc_w >> bit_p) & 1u)
                            | (((inp.rs1_vals[w_lane] >> bit_p) & 1u) << 1)
                            | (((inp.rs2_vals[w_lane] >> bit_p) & 1u) << 2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane * 8 + i;
                S.w_f32[s * CPU_D + d] = h2f(W.w_bit_state[bs * CPU_D + d])
                                       + h2f(W.w_pos_lane[s * CPU_D + d]);
                S.reinj_f16[s * CPU_D + d] = f2h(h2f(W.reinj_bit_state[bs * CPU_D + d])
                                               + h2f(W.reinj_pos_lane[s * CPU_D + d]));
            }
        } else if (s < 136) {
            int ci = s - 128;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane * 8 + i;
                S.w_f32[s * CPU_D + d] = h2f(W.w_ctrl_init[ci * CPU_D + d]);
                S.reinj_f16[s * CPU_D + d] = W.reinj_ctrl[ci * CPU_D + d];
            }
        } else if (s < 168) {
            int pb = s - 136;
            unsigned int bit_v = (inp.pc_base >> pb) & 1u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane * 8 + i;
                S.w_f32[s * CPU_D + d] = h2f(W.w_pc_bit[bit_v * CPU_D + d])
                                       + h2f(W.w_pc_pos[pb * CPU_D + d]);
                S.reinj_f16[s * CPU_D + d] = f2h(h2f(W.reinj_pc_bit[bit_v * CPU_D + d])
                                               + h2f(W.reinj_pc_pos[pb * CPU_D + d]));
            }
        } else if (s < CPU_S) {
            int gi = s - 168;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane * 8 + i;
                S.w_f32[s * CPU_D + d] = h2f(W.w_glob_init[gi * CPU_D + d]);
                S.reinj_f16[s * CPU_D + d] = W.reinj_glob[gi * CPU_D + d];
            }
        } else {
            uint4* hp = reinterpret_cast<uint4*>(S.h_f16 + s * CPU_D);
            hp[lane] = make_uint4(0u, 0u, 0u, 0u);
            unsigned int* ap = reinterpret_cast<unsigned int*>(S.act_f16 + s * CPU_FF);
            for (int i = lane; i < CPU_FF / 2; i += 32) ap[i] = 0u;
        }
    }
    grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

    // =========================================================================
    // Stage 1: T = 12 Recurrent Loops x 2 Sub-Layers = 24 Effective Layers
    // =========================================================================
    for (int t = 0; t < CPU_T; ++t) {
        // --- 1a. Reinjection (t > 0) + loop_step_emb[t] + Sub0 LayerNorm(norm_ca) ---
        for (int s = wid; s < CPU_S; s += n_warps) {
            float* xr = S.w_f32 + s * CPU_D;
            int k0 = lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = k0 + i;
                float v = xr[d] + h2f(W.loop_step_emb[t * CPU_D + d]);
                if (t > 0) v += h2f(S.reinj_f16[s * CPU_D + d]);
                xr[d] = v;
            }
            warp_layernorm_256_to_f16(xr, W.norm_ca_w, W.norm_ca_b, S.h_f16 + s * CPU_D, lane);
        }
        grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

        // --- 1b. Sub0 CA Q-Proj (48 block tiles of 32x32) -> q_f32 ---
        for (int tile = bid; tile < CPU_M32 * 8; tile += total_blocks) {
            int mb = tile >> 3;
            int nb = tile & 7;
            int m0 = mb * 32;
            int n0 = nb * 32;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
            #pragma unroll
            for (int k = 0; k < CPU_D; k += 32) {
                load_tile_32x32_f16(sA, S.h_f16, m0, k, CPU_D, tid);
                load_wtile_32x32(sB0, W.ca_q_w, n0, k, CPU_D, CPU_D, tid);
                __syncthreads();
                #pragma unroll
                for (int ks = 0; ks < 32; ks += 8) {
                    int kk = ks + tid_m * 2;
                    unsigned int a0 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid) * SMEM_STRIDE_32 + kk);
                    unsigned int a1 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid + 8) * SMEM_STRIDE_32 + kk);
                    unsigned int b0 = *reinterpret_cast<const unsigned int*>(sB0 + (wn + gid) * SMEM_STRIDE_32 + kk);
                    unsigned int b1 = *reinterpret_cast<const unsigned int*>(sB0 + (wn + gid + 8) * SMEM_STRIDE_32 + kk);
                    mma_m16n8k8_f32_f16(d0, d1, d2, d3, a0, a1, b0);
                    mma_m16n8k8_f32_f16(e0, e1, e2, e3, a0, a1, b1);
                }
                __syncthreads();
            }
            int r0 = m0 + wm + gid, r1 = r0 + 8;
            int c0 = n0 + wn + tid_m * 2, c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
#if QUANT_W8A16
            float sc0 = W.ca_q_s[c0], sc1 = W.ca_q_s[c1], sc2 = W.ca_q_s[c2], sc3 = W.ca_q_s[c3];
            d0 *= sc0; d2 *= sc0; d1 *= sc1; d3 *= sc1;
            e0 *= sc2; e2 *= sc2; e1 *= sc3; e3 *= sc3;
#endif
            float bc0 = W.ca_q_b[c0], bc1 = W.ca_q_b[c1], bc2 = W.ca_q_b[c2], bc3 = W.ca_q_b[c3];
            if (r0 < CPU_S) {
                S.q_f32[r0 * CPU_D + c0] = d0 + bc0; S.q_f32[r0 * CPU_D + c1] = d1 + bc1;
                S.q_f32[r0 * CPU_D + c2] = e0 + bc2; S.q_f32[r0 * CPU_D + c3] = e1 + bc3;
            }
            if (r1 < CPU_S) {
                S.q_f32[r1 * CPU_D + c0] = d2 + bc0; S.q_f32[r1 * CPU_D + c1] = d3 + bc1;
                S.q_f32[r1 * CPU_D + c2] = e2 + bc2; S.q_f32[r1 * CPU_D + c3] = e3 + bc3;
            }
        }
        grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

        // --- 1c. Fused CA Q-Norm + Tensor-Core FlashDecoding Cross-Attention (172x128) ---
        block_tc_flash_attn<CPU_INST_S, true>(
            smem, S.q_f32, W.ca_q_scale, S.ca_k_f16, S.ca_v_f16, S.h_f16, bid, total_blocks, tid, warp, lane, gid, tid_m
        );
        grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

        // --- 1d. Sub0 CA Out-Proj + Residual ---
        block_gemm_256x256_add_res(
            sA, sB0, S.h_f16, W.ca_o_w, W.ca_o_s, W.ca_o_b, S.w_f32, bid, total_blocks, tid, warp, gid, tid_m
        );
        grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

        // --- Sub-layers 0 & 1: Self-Attention (2D-RoPE) + SwiGLU FFN ---
        for (int l = 0; l < 2; ++l) {
            // LayerNorm(norm_sa) -> h_f16
            for (int s = wid; s < CPU_S; s += n_warps) {
                warp_layernorm_256_to_f16(
                    S.w_f32 + s * CPU_D, W.norm_sa_w[l], W.norm_sa_b[l], S.h_f16 + s * CPU_D, lane
                );
            }
            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

            // SA QKV-Proj + FUSED QK-Norm + 2D-RoPE!
            // Each 32x32 block tile covers 32 tokens x 1 COMPLETE head (BN=32 == CPU_HD=32)!
            // Eliminates the separate QK-Norm+RoPE pass, k_raw_f32 global traffic, and 24 grid_syncs!
            for (int tile = bid; tile < CPU_M32 * 24; tile += total_blocks) {
                int mb = tile / 24;
                int nb = tile - mb * 24;
                int m0 = mb * 32;
                int n0 = nb * 32;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                #pragma unroll
                for (int k = 0; k < CPU_D; k += 32) {
                    load_tile_32x32_f16(sA, S.h_f16, m0, k, CPU_D, tid);
                    load_wtile_32x32(sB0, W.sa_qkv_w[l], n0, k, CPU_D, 768, tid);
                    __syncthreads();
                    #pragma unroll
                    for (int ks = 0; ks < 32; ks += 8) {
                        int kk = ks + tid_m * 2;
                        unsigned int a0 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid) * SMEM_STRIDE_32 + kk);
                        unsigned int a1 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid + 8) * SMEM_STRIDE_32 + kk);
                        unsigned int b0 = *reinterpret_cast<const unsigned int*>(sB0 + (wn + gid) * SMEM_STRIDE_32 + kk);
                        unsigned int b1 = *reinterpret_cast<const unsigned int*>(sB0 + (wn + gid + 8) * SMEM_STRIDE_32 + kk);
                        mma_m16n8k8_f32_f16(d0, d1, d2, d3, a0, a1, b0);
                        mma_m16n8k8_f32_f16(e0, e1, e2, e3, a0, a1, b1);
                    }
                    __syncthreads();
                }
                int r0 = m0 + wm + gid, r1 = r0 + 8;
                int c0 = n0 + wn + tid_m * 2, c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
#if QUANT_W8A16
                float sc0 = W.sa_qkv_s[l][c0], sc1 = W.sa_qkv_s[l][c1];
                float sc2 = W.sa_qkv_s[l][c2], sc3 = W.sa_qkv_s[l][c3];
                d0 *= sc0; d2 *= sc0; d1 *= sc1; d3 *= sc1;
                e0 *= sc2; e2 *= sc2; e1 *= sc3; e3 *= sc3;
#endif
                float bc0 = W.sa_qkv_b[l][c0], bc1 = W.sa_qkv_b[l][c1];
                float bc2 = W.sa_qkv_b[l][c2], bc3 = W.sa_qkv_b[l][c3];
                d0 += bc0; d1 += bc1; d2 += bc0; d3 += bc1;
                e0 += bc2; e1 += bc3; e2 += bc2; e3 += bc3;

                if (n0 < 512) {
                    // Stage 32 tokens x 32 head_dim in smem.qk_stage, then apply RMSNorm + scale + 2D-RoPE!
                    int lr0 = wm + gid, lr1 = lr0 + 8;
                    int lc0 = wn + tid_m * 2;
                    smem.qk_stage[lr0 * 32 + lc0 + 0] = d0;
                    smem.qk_stage[lr0 * 32 + lc0 + 1] = d1;
                    smem.qk_stage[lr0 * 32 + lc0 + 8] = e0;
                    smem.qk_stage[lr0 * 32 + lc0 + 9] = e1;
                    smem.qk_stage[lr1 * 32 + lc0 + 0] = d2;
                    smem.qk_stage[lr1 * 32 + lc0 + 1] = d3;
                    smem.qk_stage[lr1 * 32 + lc0 + 8] = e2;
                    smem.qk_stage[lr1 * 32 + lc0 + 9] = e3;
                    __syncthreads();

                    bool is_q = (n0 < 256);
                    int h_off = is_q ? n0 : (n0 - 256);
                    float scale_w = is_q ? W.sa_q_scale[l][h_off + lane] : W.sa_k_norm_w[l][lane];
                    // 4 warps process 32 rows (8 rows per warp, 1 lane per head_dim 0..31!)
                    for (int rr = warp; rr < 32; rr += 4) {
                        int s_glob = m0 + rr;
                        if (s_glob < CPU_S) {
                            float v = smem.qk_stage[rr * 32 + lane];
                            float inv = rsqrtf(warp_sum(v * v) * (1.0f / 32.0f) + 1e-6f);
                            v = v * inv * scale_w;
                            float vp = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                            float r_cos = W.rope2d_cos[s_glob * 16 + (lane >> 1)];
                            float r_sin = W.rope2d_sin[s_glob * 16 + (lane >> 1)];
                            float rot = (lane & 1) ? (vp * r_sin + v * r_cos)
                                                   : (v * r_cos - vp * r_sin);
                            if (is_q) S.q_f32[s_glob * CPU_D + h_off + lane] = rot;
                            else      S.k_f16[s_glob * CPU_D + h_off + lane] = f2h(rot);
                        }
                    }
                    __syncthreads();
                } else {
                    unsigned int* v_u32 = reinterpret_cast<unsigned int*>(S.v_f16);
                    int lh0 = (c0 - 512) >> 1;
                    int lh2 = (c2 - 512) >> 1;
                    if (r0 < CPU_S) {
                        v_u32[r0 * (CPU_D >> 1) + lh0] = pack_f2_to_h2(d0, d1);
                        v_u32[r0 * (CPU_D >> 1) + lh2] = pack_f2_to_h2(e0, e1);
                    }
                    if (r1 < CPU_S) {
                        v_u32[r1 * (CPU_D >> 1) + lh0] = pack_f2_to_h2(d2, d3);
                        v_u32[r1 * (CPU_D >> 1) + lh2] = pack_f2_to_h2(e2, e3);
                    }
                }
            }
            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

            // SA Tensor-Core FlashDecoding Self-Attention (172x172)
            block_tc_flash_attn<CPU_S, false>(
                smem, S.q_f32, nullptr, S.k_f16, S.v_f16, S.h_f16, bid, total_blocks, tid, warp, lane, gid, tid_m
            );
            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

            // SA Out-Proj + Residual
            block_gemm_256x256_add_res(
                sA, sB0, S.h_f16, W.sa_o_w[l], W.sa_o_s[l], W.sa_o_b[l], S.w_f32, bid, total_blocks, tid, warp, gid, tid_m
            );
            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

            // LayerNorm(norm_ffn) -> h_f16
            for (int s = wid; s < CPU_S; s += n_warps) {
                warp_layernorm_256_to_f16(
                    S.w_f32 + s * CPU_D, W.norm_ffn_w[l], W.norm_ffn_b[l], S.h_f16 + s * CPU_D, lane
                );
            }
            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

            // Fused SwiGLU W12: 6 M-tiles x 22 N-pair-tiles = 132 block tiles (32x32 gate + 32x32 up sharing sA!)
            for (int tile = bid; tile < CPU_M32 * 22; tile += total_blocks) {
                int mb = tile / 22;
                int nb = tile - mb * 22;
                int m0 = mb * 32;
                int n0 = nb * 32;

                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

                #pragma unroll
                for (int k = 0; k < CPU_D; k += 32) {
                    load_tile_32x32_f16(sA, S.h_f16, m0, k, CPU_D, tid);
                    load_wtile_32x32(sB0, W.w12_w[l], n0, k, CPU_D, CPU_FF, tid);
                    load_wtile_32x32(sB1, W.w12_w[l], n0 + CPU_FF, k, CPU_D, 2 * CPU_FF, tid);
                    __syncthreads();
                    #pragma unroll
                    for (int ks = 0; ks < 32; ks += 8) {
                        int kk = ks + tid_m * 2;
                        unsigned int a0 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid) * SMEM_STRIDE_32 + kk);
                        unsigned int a1 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid + 8) * SMEM_STRIDE_32 + kk);
                        unsigned int bg0 = *reinterpret_cast<const unsigned int*>(sB0 + (wn + gid) * SMEM_STRIDE_32 + kk);
                        unsigned int bg1 = *reinterpret_cast<const unsigned int*>(sB0 + (wn + gid + 8) * SMEM_STRIDE_32 + kk);
                        unsigned int bu0 = *reinterpret_cast<const unsigned int*>(sB1 + (wn + gid) * SMEM_STRIDE_32 + kk);
                        unsigned int bu1 = *reinterpret_cast<const unsigned int*>(sB1 + (wn + gid + 8) * SMEM_STRIDE_32 + kk);
                        mma_m16n8k8_f32_f16(g0, g1, g2, g3, a0, a1, bg0);
                        mma_m16n8k8_f32_f16(g4, g5, g6, g7, a0, a1, bg1);
                        mma_m16n8k8_f32_f16(u0, u1, u2, u3, a0, a1, bu0);
                        mma_m16n8k8_f32_f16(u4, u5, u6, u7, a0, a1, bu1);
                    }
                    __syncthreads();
                }

                int r0 = m0 + wm + gid, r1 = r0 + 8;
                int c0 = n0 + wn + tid_m * 2;
                int c1 = c0 + 1;
                int c2 = c0 + 8;
                int c3 = c2 + 1;
                unsigned int* dst_act = reinterpret_cast<unsigned int*>(S.act_f16);

                if (c0 < CPU_FF) {
#if QUANT_W8A16
                    float sg0 = W.w12_s[l][c0], sg1 = W.w12_s[l][c1];
                    float su0 = W.w12_s[l][c0 + CPU_FF], su1 = W.w12_s[l][c1 + CPU_FF];
                    g0 *= sg0; g2 *= sg0; g1 *= sg1; g3 *= sg1;
                    u0 *= su0; u2 *= su0; u1 *= su1; u3 *= su1;
#endif
                    float bg0 = W.w12_b[l][c0], bg1 = W.w12_b[l][c1];
                    float bu0 = W.w12_b[l][c0 + CPU_FF], bu1 = W.w12_b[l][c1 + CPU_FF];
                    g0 += bg0; g1 += bg1; g2 += bg0; g3 += bg1;
                    u0 += bu0; u1 += bu1; u2 += bu0; u3 += bu1;
                    int ch = c0 >> 1;
                    if (r0 < CPU_S) dst_act[r0 * (CPU_FF >> 1) + ch] = pack_f2_to_h2(
                        (g0 / (1.0f + __expf(-g0))) * u0,
                        (g1 / (1.0f + __expf(-g1))) * u1
                    );
                    if (r1 < CPU_S) dst_act[r1 * (CPU_FF >> 1) + ch] = pack_f2_to_h2(
                        (g2 / (1.0f + __expf(-g2))) * u2,
                        (g3 / (1.0f + __expf(-g3))) * u3
                    );
                }
                if (c2 < CPU_FF) {
#if QUANT_W8A16
                    float sg2 = W.w12_s[l][c2], sg3 = W.w12_s[l][c3];
                    float su2 = W.w12_s[l][c2 + CPU_FF], su3 = W.w12_s[l][c3 + CPU_FF];
                    g4 *= sg2; g6 *= sg2; g5 *= sg3; g7 *= sg3;
                    u4 *= su2; u6 *= su2; u5 *= su3; u7 *= su3;
#endif
                    float bg2 = W.w12_b[l][c2], bg3 = W.w12_b[l][c3];
                    float bu2 = W.w12_b[l][c2 + CPU_FF], bu3 = W.w12_b[l][c3 + CPU_FF];
                    g4 += bg2; g5 += bg3; g6 += bg2; g7 += bg3;
                    u4 += bu2; u5 += bu3; u6 += bu2; u7 += bu3;
                    int ch2 = c2 >> 1;
                    if (r0 < CPU_S) dst_act[r0 * (CPU_FF >> 1) + ch2] = pack_f2_to_h2(
                        (g4 / (1.0f + __expf(-g4))) * u4,
                        (g5 / (1.0f + __expf(-g5))) * u5
                    );
                    if (r1 < CPU_S) dst_act[r1 * (CPU_FF >> 1) + ch2] = pack_f2_to_h2(
                        (g6 / (1.0f + __expf(-g6))) * u6,
                        (g7 / (1.0f + __expf(-g7))) * u7
                    );
                }
            }
            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

            // FFN W3 + Residual (K = 688)
            block_gemm_688x256_add_res(
                sA, sB0, S.act_f16, W.w3_w[l], W.w3_s[l], W.w3_b[l], S.w_f32, bid, total_blocks, tid, warp, gid, tid_m
            );
            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);
        }
    }

    // =========================================================================
    // Stage 2: Final LayerNorm + Exact FP32 Hardware Bus Readout
    // =========================================================================
    for (int s = wid; s < 169; s += n_warps) {
        if (s >= 128 && s < 136 && ((s - 128) & 1) == 1) continue;

        const float* xr = S.w_f32 + s * CPU_D;
        int k0 = lane * 8;
        float v[8];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = xr[k0 + i];
            sum += v[i];
        }
        float mean = warp_sum(sum) * (1.0f / 256.0f);
        float var_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float d = v[i] - mean;
            v[i] = d;
            var_sum += d * d;
        }
        float inv = rsqrtf(warp_sum(var_sum) * (1.0f / 256.0f) + 1e-5f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = v[i] * inv * W.final_norm_w[k0 + i] + W.final_norm_b[k0 + i];
        }

        if (s < 128) {
            float da = 0.0f, dm = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                da += v[i] * W.bit_head_w[k0 + i];
                dm += v[i] * W.bit_head_w[CPU_D + k0 + i];
            }
            float l_alu = warp_sum(da) + W.bit_head_b[0];
            float l_mw  = warp_sum(dm) + W.bit_head_b[1];
            if (lane == 0) {
                S.out_bit_flags[s] = ((l_alu > 0.0f) ? 1u : 0u) | ((l_mw > 0.0f) ? 2u : 0u);
            }
        } else if (s < 136) {
            int w_lane = (s - 128) >> 1;
            float dc = 0.0f, dw = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dc += v[i] * W.commit_head_w[k0 + i];
                dw += v[i] * W.rd_we_head_w[k0 + i];
            }
            float l_com = warp_sum(dc) + W.commit_head_b[0];
            float l_we  = warp_sum(dw) + W.rd_we_head_b[0];
            int best_mop = 0;
            float best_val = -1e30f;
            for (int m = 0; m < 9; ++m) {
                float dm = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dm += v[i] * W.mem_op_head_w[m * CPU_D + k0 + i];
                }
                float lm = warp_sum(dm) + W.mem_op_head_b[m];
                if (lm > best_val) {
                    best_val = lm;
                    best_mop = m;
                }
            }
            if (lane == 0) {
                S.out_ctrl[w_lane] = (l_com > 0.0f) ? 1u : 0u;
                S.out_ctrl[4 + w_lane] = (l_we > 0.0f) ? 1u : 0u;
                S.out_ctrl[8 + w_lane] = (unsigned int)best_mop;
            }
        } else if (s < 168) {
            int pb = s - 136;
            float dp = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dp += v[i] * W.next_pc_head_w[k0 + i];
            float l_pc = warp_sum(dp) + W.next_pc_head_b[0];
            if (lane == 0) {
                S.out_pc_bits[pb] = (l_pc > 0.0f) ? 1u : 0u;
            }
        } else {
            float dh = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dh += v[i] * W.halt_head_w[k0 + i];
            float l_halt = warp_sum(dh) + W.halt_head_b[0];
            if (lane == 0) {
                S.out_ctrl[12] = (l_halt > 0.0f) ? 1u : 0u;
            }
        }
    }
    grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

    if (bid == 0 && warp == 0) {
        #pragma unroll
        for (int w_lane = 0; w_lane < 4; ++w_lane) {
            unsigned int f = S.out_bit_flags[w_lane * 32 + lane];
            unsigned int alu = __ballot_sync(0xFFFFFFFFu, (f & 1u) != 0u);
            unsigned int mw  = __ballot_sync(0xFFFFFFFFu, (f & 2u) != 0u);
            if (lane == 0) {
                out_host_mapped->alu_out[w_lane] = alu;
                out_host_mapped->mem_wdata[w_lane] = mw;
                out_host_mapped->commit[w_lane] = S.out_ctrl[w_lane];
                out_host_mapped->rd_we[w_lane] = S.out_ctrl[4 + w_lane];
                out_host_mapped->mem_op[w_lane] = S.out_ctrl[8 + w_lane];
            }
        }
        unsigned int pc_b = S.out_pc_bits[lane];
        unsigned int npc = __ballot_sync(0xFFFFFFFFu, pc_b != 0u);
        if (lane == 0) {
            out_host_mapped->next_pc = npc;
            out_host_mapped->halt = S.out_ctrl[12];
        }
    }
}
