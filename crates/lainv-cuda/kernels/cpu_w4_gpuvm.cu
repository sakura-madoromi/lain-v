// Native CUDA C++ Optimized Cooperative Persistent Kernel + GPU-Resident VM
// for Lain-V W=4 Superscalar RV32I CPU (Turing sm_75).
//
// Preserves original `cpu_w4.cu` untouched; every optimization is independently
// switchable via compile-time macros for exact A/B benchmarking.
//
// Compile-time options:
//   QUANT_W8A16        (0=FP16, 1=Per-Channel INT8 W8A16)
//   OPT_FAST_I8_UNPACK (0=I2F+F2H, 1=PRMT + IEEE-754 magic-bias sub.f16x2)
//   OPT_W3_BK32        (0=BK=16 uint2, 1=BK=32 uint4 for 0..672 + BK=16 tail)
//   OPT_GEMM_DBLBUF    (0=single-buf 2 syncthreads/K, 1=double-buf 1 syncthreads/K)
//   OPT_Q_F16          (0=q_f32 buffer, 1=fused CA Q-norm + q_f16 buffer + uint4 Q load)
//   OPT_FUSED_LN       (0=separate LN stage + grid_sync, 1=fused LN_SA/LN_FFN inside GEMM consumers)
//   OPT_FAST_BARRIER   (0=threadfence+atomicAdd, 1=128B-padded acq_rel barrier)
//   OPT_SPLIT_SMALL    (0=BM32xBN32 48 tiles, 1=BM16xBN32 88 tiles, 2=BM32xBN16 96 tiles, 3=Split-K=2 96 tiles, 4=Split-K=3 144 tiles)
//   OPT_LAUNCH_BOUNDS  (0=none, 4=__launch_bounds__(128,4), 5=__launch_bounds__(128,5))
//   OPT_ATTN_V2        (0=baseline FlashAttn, 1=transposed uint4 Q load when OPT_Q_F16 + reduced barriers)
//   OPT_FAST_SILU      (0=fdiv, 1=rcp.approx.ftz)
//   OPT_FUSED_LN_CA    (0=separate LN_CA barrier, 1=fuse loop_emb+reinj into Stage0/W3 and LN_CA into ca_q!)
//   OPT_SKIP_S0_BAR    (reserved)

#ifndef QUANT_W8A16
#define QUANT_W8A16 0
#endif
#ifndef OPT_FAST_I8_UNPACK
#define OPT_FAST_I8_UNPACK 0
#endif
#ifndef OPT_W3_BK32
#define OPT_W3_BK32 0
#endif
#ifndef OPT_GEMM_DBLBUF
#define OPT_GEMM_DBLBUF 0
#endif
#ifndef OPT_Q_F16
#define OPT_Q_F16 0
#endif
#ifndef OPT_FUSED_LN
#define OPT_FUSED_LN 0
#endif
#ifndef OPT_FAST_BARRIER
#define OPT_FAST_BARRIER 0
#endif
#ifndef OPT_SPLIT_SMALL
#define OPT_SPLIT_SMALL 0
#endif
#ifndef OPT_LAUNCH_BOUNDS
#define OPT_LAUNCH_BOUNDS 0
#endif
#ifndef OPT_FAST_SILU
#define OPT_FAST_SILU 0
#endif
#ifndef OPT_FUSED_LN_CA
#define OPT_FUSED_LN_CA 0
#endif
#ifndef OPT_SKIP_S0_BAR
#define OPT_SKIP_S0_BAR 0
#endif
#ifndef OPT_SA_QKV_BAL136
#define OPT_SA_QKV_BAL136 0
#endif
#ifndef OPT_ATTN_LDM
#define OPT_ATTN_LDM 0
#endif

static constexpr int CPU_S = 172;
static constexpr int CPU_S_PAD = 192; // 6 * 32 = 12 * 16
static constexpr int CPU_M32 = 6;
static constexpr int CPU_M16 = 11;    // 11 * 16 = 176 >= 172
static constexpr int CPU_INST_S = 128;
static constexpr int CPU_D = 256;
static constexpr int CPU_H = 8;
static constexpr int CPU_HD = 32;
static constexpr int CPU_FF = 688;
static constexpr int CPU_T = 12;

static constexpr int SMEM_STRIDE_32 = 40; // 32 + 8 halves = 80B (16B aligned)
static constexpr int SMEM_STRIDE_16 = 24; // 16 + 8 halves = 48B (16B aligned)

// Stop reasons (must match Rust GpuStopReason)
static constexpr unsigned int STOP_BUDGET       = 0u;
static constexpr unsigned int STOP_HALT         = 1u;
static constexpr unsigned int STOP_MDU          = 2u;
static constexpr unsigned int STOP_MMIO_OR_OOB  = 3u;
static constexpr unsigned int STOP_MISALIGNED   = 4u;
static constexpr unsigned int STOP_INVALID      = 5u;
static constexpr unsigned int STOP_BAD_COMMIT   = 6u;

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

struct CpuScratchV2 {
    unsigned short* ca_k_f16;    // [128, 256]
    unsigned short* ca_v_f16;    // [128, 256]
    float* w_f32;                // [192, 256]
    unsigned short* reinj_f16;   // [172, 256]
    unsigned short* h_f16;       // [192, 256]
    void* q_buf;                 // [172, 256] f32 (OPT_Q_F16=0) or f16 (OPT_Q_F16=1)
    unsigned short* k_f16;       // [172, 256]
    unsigned short* v_f16;       // [172, 256]
    unsigned short* act_f16;     // [192, 688]
    unsigned int* out_bit_flags; // [128]
    unsigned int* out_pc_bits;   // [32]
    unsigned int* out_ctrl;      // [16]
    unsigned int* min_margin_u;  // [1] device atomicMin scratch
    int* bar_count;              // cache-line isolated (128B apart)
    unsigned long long* bar_gen; // cache-line isolated
    unsigned int* vm_stop_flag;  // [1] broadcast between blocks in burst loop
    unsigned int* vm_inp_buf;    // [16]: pc_base, insts[4], rs1[4], rs2[4], mdu_fence_lane, _pad[2]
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
    unsigned int min_margin_bits;
    unsigned int _pad;
};

struct GpuVmState {
    unsigned int regs[32];
    unsigned int pc;
    unsigned int halted;
    unsigned int stop_reason;
    unsigned int windows_in_burst;
    unsigned long long total_windows;
    unsigned long long retired_insts;
    unsigned int min_margin_bits;
    unsigned int bad_addr;
    unsigned int bad_inst;
    unsigned int mdu_fence_lane;
    unsigned int _pad[20];
};

// 112 bytes per window (16B aligned)
struct WindowTrace {
    unsigned int pc_base;         // 0
    unsigned int insts[4];        // 4
    unsigned int rs1_vals[4];     // 20
    unsigned int rs2_vals[4];     // 36
    unsigned int alu_out[4];      // 52
    unsigned int mem_wdata[4];    // 68
    unsigned int next_pc;         // 84
    unsigned int packed_ctrl;     // 88: [0..4]=commit,[4..8]=rd_we,[8..24]=mem_op,[24]=halt,[25..28]=mdu_fence,[28..31]=load_lane(4=none)
    unsigned int mem_rdata;       // 92
    unsigned int win_margin_bits; // 96
    unsigned int retired_in_win;  // 100
    unsigned int _pad0;           // 104
    unsigned int _pad1;           // 108
};

// =========================================================================
// Fast Primitive Helpers
// =========================================================================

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
#if __CUDA_ARCH__ >= 800
    unsigned int out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
#else
    return (unsigned int)f2h(a) | ((unsigned int)f2h(b) << 16);
#endif
}

__device__ __forceinline__ float fast_silu(float x) {
#if OPT_FAST_SILU
    float denom = 1.0f + __expf(-x);
    float inv;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(denom));
    return x * inv;
#else
    return x / (1.0f + __expf(-x));
#endif
}

__device__ __forceinline__ uint2 unpack_i8x4_to_h2x2(unsigned int raw) {
#if OPT_FAST_I8_UNPACK
    // Exact for all int8 in [-128, 127]:
    // u = raw ^ 0x80808080 maps [-128..127] -> [0..255]
    // 0x6400 | u = 1024.0 + u = 1152.0 + x in FP16 (exact integer spacing = 1.0)
    // sub.f16x2 with 0x64806480 (1152.0) yields exact x in FP16.
    unsigned int u = raw ^ 0x80808080u;
    unsigned int p01, p23, h01, h23;
    const unsigned int magic_bytes = 0x64646464u;
    const unsigned int bias_h2 = 0x64806480u;
    asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(p01) : "r"(u), "r"(magic_bytes));
    asm("prmt.b32 %0, %1, %2, 0x4342;" : "=r"(p23) : "r"(u), "r"(magic_bytes));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(h01) : "r"(p01), "r"(bias_h2));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(h23) : "r"(p23), "r"(bias_h2));
    return make_uint2(h01, h23);
#else
    uint2 out;
    out.x = pack_f2_to_h2((float)(signed char)(raw & 0xFFu),         (float)(signed char)((raw >> 8) & 0xFFu));
    out.y = pack_f2_to_h2((float)(signed char)((raw >> 16) & 0xFFu), (float)(signed char)((raw >> 24) & 0xFFu));
    return out;
#endif
}

__device__ __forceinline__ uint4 unpack_i8x8_to_h2x4(uint2 raw) {
    uint2 lo = unpack_i8x4_to_h2x2(raw.x);
    uint2 hi = unpack_i8x4_to_h2x2(raw.y);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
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
    if (total_blocks <= 1) {
        __syncthreads();
        return;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long next_gen = *local_gen + 1ULL;
#if OPT_FAST_BARRIER
        int old;
        asm volatile("atom.global.acq_rel.gpu.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(bar_count));
        if (old == total_blocks - 1) {
            asm volatile("st.relaxed.gpu.s32 [%0], 0;" :: "l"(bar_count));
            asm volatile("st.release.gpu.u64 [%0], %1;" :: "l"(bar_gen), "l"(next_gen));
        } else {
            unsigned long long g;
            do {
                asm volatile("ld.acquire.gpu.u64 %0, [%1];" : "=l"(g) : "l"(bar_gen));
            } while (g < next_gen);
        }
#else
        __threadfence();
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
#endif
        *local_gen = next_gen;
    }
    __syncthreads();
}

// =========================================================================
// Tile Load Helpers
// =========================================================================

__device__ __forceinline__ void load_tile_32x32_f16(
    unsigned short* __restrict__ smem,
    const unsigned short* __restrict__ src,
    int row0, int col0, int K, int tid
) {
    int lr = tid >> 2;
    int lc = (tid & 3) * 8;
    uint4 v = *reinterpret_cast<const uint4*>(src + (row0 + lr) * K + col0 + lc);
    *reinterpret_cast<uint4*>(smem + lr * SMEM_STRIDE_32 + lc) = v;
}

__device__ __forceinline__ uint4 fetch_wtile_32x32(
    const void* __restrict__ w_base,
    int row0, int col0, int K, int max_rows, int tid
) {
    int lr = tid >> 2;
    int lc = (tid & 3) * 8;
    int r = row0 + lr;
    if (r < max_rows) {
#if QUANT_W8A16
        const unsigned char* wb = reinterpret_cast<const unsigned char*>(w_base);
        uint2 raw = *reinterpret_cast<const uint2*>(wb + r * K + col0 + lc);
        return unpack_i8x8_to_h2x4(raw);
#else
        const unsigned short* wh = reinterpret_cast<const unsigned short*>(w_base);
        return *reinterpret_cast<const uint4*>(wh + r * K + col0 + lc);
#endif
    }
    return make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ void load_wtile_32x32(
    unsigned short* __restrict__ smem,
    const void* __restrict__ w_base,
    int row0, int col0, int K, int max_rows, int tid
) {
    int lr = tid >> 2;
    int lc = (tid & 3) * 8;
    *reinterpret_cast<uint4*>(smem + lr * SMEM_STRIDE_32 + lc) =
        fetch_wtile_32x32(w_base, row0, col0, K, max_rows, tid);
}

__device__ __forceinline__ uint4 fetch_tile_32x32_f16(
    const unsigned short* __restrict__ src,
    int row0, int col0, int K, int tid
) {
    int lr = tid >> 2;
    int lc = (tid & 3) * 8;
    return *reinterpret_cast<const uint4*>(src + (row0 + lr) * K + col0 + lc);
}

// Load 32x32 from FP32 w_f32 with inline LayerNorm(mean, inv, ln_w, ln_b) -> FP16 smem
__device__ __forceinline__ void load_tile_32x32_ln_f16(
    unsigned short* __restrict__ smem,
    const float* __restrict__ w_f32,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    const float* __restrict__ s_mean,
    const float* __restrict__ s_inv,
    int row0, int col0, int tid
) {
    int lr = tid >> 2;
    int lc = (tid & 3) * 8;
    int r = row0 + lr;
    if (r >= CPU_S) {
        *reinterpret_cast<uint4*>(smem + lr * SMEM_STRIDE_32 + lc) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    float mean = s_mean[lr];
    float inv = s_inv[lr];
    const float4* xr4 = reinterpret_cast<const float4*>(w_f32 + r * CPU_D + col0 + lc);
    const float4* lw4 = reinterpret_cast<const float4*>(ln_w + col0 + lc);
    const float4* lb4 = reinterpret_cast<const float4*>(ln_b + col0 + lc);
    float4 x0 = xr4[0], x1 = xr4[1];
    float4 g0 = lw4[0], g1 = lw4[1];
    float4 b0 = lb4[0], b1 = lb4[1];
    uint4 v;
    v.x = pack_f2_to_h2((x0.x - mean) * inv * g0.x + b0.x, (x0.y - mean) * inv * g0.y + b0.y);
    v.y = pack_f2_to_h2((x0.z - mean) * inv * g0.z + b0.z, (x0.w - mean) * inv * g0.w + b0.w);
    v.z = pack_f2_to_h2((x1.x - mean) * inv * g1.x + b1.x, (x1.y - mean) * inv * g1.y + b1.y);
    v.w = pack_f2_to_h2((x1.z - mean) * inv * g1.z + b1.z, (x1.w - mean) * inv * g1.w + b1.w);
    *reinterpret_cast<uint4*>(smem + lr * SMEM_STRIDE_32 + lc) = v;
}

__device__ __forceinline__ void compute_ln_stats_32(
    const float* __restrict__ w_f32,
    int m0,
    float* __restrict__ s_mean,
    float* __restrict__ s_inv,
    int warp, int lane
) {
    int k0 = lane * 8;
    #pragma unroll
    for (int lr = warp; lr < 32; lr += 4) {
        int r = m0 + lr;
        if (r < CPU_S) {
            const float4* xr4 = reinterpret_cast<const float4*>(w_f32 + r * CPU_D + k0);
            float4 a = xr4[0];
            float4 b = xr4[1];
            float sum = a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
            float mean = warp_sum(sum) * (1.0f / 256.0f);
            float dx0 = a.x - mean, dx1 = a.y - mean, dx2 = a.z - mean, dx3 = a.w - mean;
            float dx4 = b.x - mean, dx5 = b.y - mean, dx6 = b.z - mean, dx7 = b.w - mean;
            float vs = dx0 * dx0 + dx1 * dx1 + dx2 * dx2 + dx3 * dx3
                     + dx4 * dx4 + dx5 * dx5 + dx6 * dx6 + dx7 * dx7;
            float inv = rsqrtf(warp_sum(vs) * (1.0f / 256.0f) + 1e-5f);
            if (lane == 0) {
                s_mean[lr] = mean;
                s_inv[lr] = inv;
            }
        }
    }
}

__device__ __forceinline__ void compute_ln_stats_16(
    const float* __restrict__ w_f32,
    int m0,
    float* __restrict__ s_mean,
    float* __restrict__ s_inv,
    int warp, int lane
) {
    int k0 = lane * 8;
    #pragma unroll
    for (int lr = warp; lr < 16; lr += 4) {
        int r = m0 + lr;
        if (r < CPU_S) {
            const float4* xr4 = reinterpret_cast<const float4*>(w_f32 + r * CPU_D + k0);
            float4 a = xr4[0];
            float4 b = xr4[1];
            float sum = a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
            float mean = warp_sum(sum) * (1.0f / 256.0f);
            float dx0 = a.x - mean, dx1 = a.y - mean, dx2 = a.z - mean, dx3 = a.w - mean;
            float dx4 = b.x - mean, dx5 = b.y - mean, dx6 = b.z - mean, dx7 = b.w - mean;
            float vs = dx0 * dx0 + dx1 * dx1 + dx2 * dx2 + dx3 * dx3
                     + dx4 * dx4 + dx5 * dx5 + dx6 * dx6 + dx7 * dx7;
            float inv = rsqrtf(warp_sum(vs) * (1.0f / 256.0f) + 1e-5f);
            if (lane == 0) {
                s_mean[lr] = mean;
                s_inv[lr] = inv;
            }
        }
    }
}

__device__ __forceinline__ void load_tile_16x32_f16(
    unsigned short* __restrict__ smem,
    const unsigned short* __restrict__ src,
    int row0, int col0, int K, int tid
) {
    // 16 rows x 4 uint4/row = 64 uint4 -> first 64 threads load
    if (tid < 64) {
        int lr = tid >> 2;
        int lc = (tid & 3) * 8;
        int r = row0 + lr;
        uint4 v = (r < CPU_S_PAD)
            ? *reinterpret_cast<const uint4*>(src + r * K + col0 + lc)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(smem + lr * SMEM_STRIDE_32 + lc) = v;
    }
}

__device__ __forceinline__ void load_tile_16x32_ln_f16(
    unsigned short* __restrict__ smem,
    const float* __restrict__ w_f32,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    const float* __restrict__ s_mean,
    const float* __restrict__ s_inv,
    int row0, int col0, int tid
) {
    if (tid < 64) {
        int lr = tid >> 2;
        int lc = (tid & 3) * 8;
        int r = row0 + lr;
        if (r >= CPU_S) {
            *reinterpret_cast<uint4*>(smem + lr * SMEM_STRIDE_32 + lc) = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        float mean = s_mean[lr];
        float inv = s_inv[lr];
        const float4* xr4 = reinterpret_cast<const float4*>(w_f32 + r * CPU_D + col0 + lc);
        const float4* lw4 = reinterpret_cast<const float4*>(ln_w + col0 + lc);
        const float4* lb4 = reinterpret_cast<const float4*>(ln_b + col0 + lc);
        float4 x0 = xr4[0], x1 = xr4[1];
        float4 g0 = lw4[0], g1 = lw4[1];
        float4 b0 = lb4[0], b1 = lb4[1];
        uint4 v;
        v.x = pack_f2_to_h2((x0.x - mean) * inv * g0.x + b0.x, (x0.y - mean) * inv * g0.y + b0.y);
        v.y = pack_f2_to_h2((x0.z - mean) * inv * g0.z + b0.z, (x0.w - mean) * inv * g0.w + b0.w);
        v.z = pack_f2_to_h2((x1.x - mean) * inv * g1.x + b1.x, (x1.y - mean) * inv * g1.y + b1.y);
        v.w = pack_f2_to_h2((x1.z - mean) * inv * g1.z + b1.z, (x1.w - mean) * inv * g1.w + b1.w);
        *reinterpret_cast<uint4*>(smem + lr * SMEM_STRIDE_32 + lc) = v;
    }
}

__device__ __forceinline__ void load_wtile_16x32(
    unsigned short* __restrict__ smem,
    const void* __restrict__ w_base,
    int row0, int col0, int K, int tid
) {
    if (tid < 64) {
        int lr = tid >> 2;
        int lc = (tid & 3) * 8;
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
}

__device__ __forceinline__ void load_tile_32x16_f16(
    unsigned short* __restrict__ smem,
    const unsigned short* __restrict__ src,
    int row0, int col0, int K, int tid
) {
    int lr = tid >> 2;
    int lc = (tid & 3) * 4;
    uint2 v = *reinterpret_cast<const uint2*>(src + (row0 + lr) * K + col0 + lc);
    *reinterpret_cast<uint2*>(smem + lr * SMEM_STRIDE_16 + lc) = v;
}

__device__ __forceinline__ void load_wtile_32x16(
    unsigned short* __restrict__ smem,
    const void* __restrict__ w_base,
    int row0, int col0, int K, int tid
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

__device__ __forceinline__ void load_tile_16x16_f16(
    unsigned short* __restrict__ smem,
    const unsigned short* __restrict__ src,
    int row0, int col0, int K, int tid
) {
    if (tid < 64) {
        int lr = tid >> 2;
        int lc = (tid & 3) * 4;
        int r = row0 + lr;
        uint2 v = (r < CPU_S_PAD)
            ? *reinterpret_cast<const uint2*>(src + r * K + col0 + lc)
            : make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(smem + lr * SMEM_STRIDE_16 + lc) = v;
    }
}

__device__ __forceinline__ void warp_layernorm_256_to_f16(
    const float* __restrict__ x_row,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    unsigned short* __restrict__ out_row,
    int lane
) {
    int k0 = lane * 8;
    const float4* xr4 = reinterpret_cast<const float4*>(x_row + k0);
    float4 a = xr4[0], b = xr4[1];
    float sum = a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
    float mean = warp_sum(sum) * (1.0f / 256.0f);
    float v0 = a.x - mean, v1 = a.y - mean, v2 = a.z - mean, v3 = a.w - mean;
    float v4 = b.x - mean, v5 = b.y - mean, v6 = b.z - mean, v7 = b.w - mean;
    float vs = v0*v0 + v1*v1 + v2*v2 + v3*v3 + v4*v4 + v5*v5 + v6*v6 + v7*v7;
    float inv = rsqrtf(warp_sum(vs) * (1.0f / 256.0f) + 1e-5f);
    const float4* g4 = reinterpret_cast<const float4*>(ln_w + k0);
    const float4* b4 = reinterpret_cast<const float4*>(ln_b + k0);
    float4 g0 = g4[0], g1 = g4[1], bb0 = b4[0], bb1 = b4[1];
    uint4 out_v;
    out_v.x = pack_f2_to_h2(v0 * inv * g0.x + bb0.x, v1 * inv * g0.y + bb0.y);
    out_v.y = pack_f2_to_h2(v2 * inv * g0.z + bb0.z, v3 * inv * g0.w + bb0.w);
    out_v.z = pack_f2_to_h2(v4 * inv * g1.x + bb1.x, v5 * inv * g1.y + bb1.y);
    out_v.w = pack_f2_to_h2(v6 * inv * g1.z + bb1.z, v7 * inv * g1.w + bb1.w);
    *reinterpret_cast<uint4*>(out_row + k0) = out_v;
}

// Shared-Memory layout (sized for double-buffer GEMM when enabled, or FlashAttn)
struct CpuSharedMemV2 {
    union {
        struct {
#if OPT_GEMM_DBLBUF
            unsigned short sA[2][32 * SMEM_STRIDE_32];
            unsigned short sB0[2][32 * SMEM_STRIDE_32];
            unsigned short sB1[2][32 * SMEM_STRIDE_32];
#else
            unsigned short sA[1][32 * SMEM_STRIDE_32];
            unsigned short sB0[1][32 * SMEM_STRIDE_32];
            unsigned short sB1[1][32 * SMEM_STRIDE_32];
#endif
        } gemm;
        struct {
            unsigned short sK[4 * 16 * SMEM_STRIDE_32];
#if OPT_ATTN_LDM
            unsigned short sV[4 * 16 * SMEM_STRIDE_32];
#else
            unsigned short sVt[4 * 32 * SMEM_STRIDE_16];
#endif
        } attn_kv;
        struct {
            float o_part[4 * 16 * 32];
            float m_part[4 * 16];
            float s_part[4 * 16];
        } attn_merge;
        float qk_stage[32 * 32];
    };
    float ln_mean[32];
    float ln_inv[32];
};

// =========================================================================
// Optimized 256x256 Residual GEMM (supports Split-Small / Double-Buffer)
// =========================================================================

__device__ __forceinline__ void block_gemm_256x256_add_res_v2(
    CpuSharedMemV2& smem,
    const unsigned short* __restrict__ a_f16,
    const void* __restrict__ w_base,
    const float* __restrict__ s_base,
    const float* __restrict__ b_base,
    float* __restrict__ w_f32,
    int bid, int total_blocks, int tid, int warp, int gid, int tid_m
) {
#if OPT_SPLIT_SMALL == 1
    // BM=16 x BN=32 -> 11 * 8 = 88 block tiles (1 wave on >=88 blocks!)
    unsigned short* sA = smem.gemm.sA[0];
    unsigned short* sB = smem.gemm.sB0[0];
    // 4 warps cover 16 x 32: each warp handles 16 x 8 (1 m16n8k8 output tile!)
    const int wn = warp * 8;
    for (int tile = bid; tile < CPU_M16 * 8; tile += total_blocks) {
        int mb = tile >> 3;
        int nb = tile & 7;
        int m0 = mb * 16;
        int n0 = nb * 32;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int k = 0; k < CPU_D; k += 32) {
            load_tile_16x32_f16(sA, a_f16, m0, k, CPU_D, tid);
            load_wtile_32x32(sB, w_base, n0, k, CPU_D, CPU_D, tid);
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
        if (r0 < CPU_S) {
            w_f32[r0 * CPU_D + c0] += d0 + bc0;
            w_f32[r0 * CPU_D + c1] += d1 + bc1;
        }
        if (r1 < CPU_S) {
            w_f32[r1 * CPU_D + c0] += d2 + bc0;
            w_f32[r1 * CPU_D + c1] += d3 + bc1;
        }
    }
#elif OPT_SPLIT_SMALL == 2
    // BM=32 x BN=16 -> 6 * 16 = 96 block tiles (1 wave on >=96 blocks!)
    unsigned short* sA = smem.gemm.sA[0];
    unsigned short* sB = smem.gemm.sB0[0];
    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 8;
    for (int tile = bid; tile < CPU_M32 * 16; tile += total_blocks) {
        int mb = tile >> 4;
        int nb = tile & 15;
        int m0 = mb * 32;
        int n0 = nb * 16;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int k = 0; k < CPU_D; k += 32) {
            load_tile_32x32_f16(sA, a_f16, m0, k, CPU_D, tid);
            load_wtile_16x32(sB, w_base, n0, k, CPU_D, tid);
            __syncthreads();
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 8) {
                int kk = ks + tid_m * 2;
                unsigned int a0 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid) * SMEM_STRIDE_32 + kk);
                unsigned int a1 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid + 8) * SMEM_STRIDE_32 + kk);
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(sB + (wn + gid) * SMEM_STRIDE_32 + kk);
                mma_m16n8k8_f32_f16(d0, d1, d2, d3, a0, a1, b0);
            }
            __syncthreads();
        }
        int r0 = m0 + wm + gid, r1 = r0 + 8;
        int c0 = n0 + wn + tid_m * 2, c1 = c0 + 1;
#if QUANT_W8A16
        float sc0 = s_base[c0], sc1 = s_base[c1];
        d0 *= sc0; d2 *= sc0; d1 *= sc1; d3 *= sc1;
#endif
        float bc0 = b_base[c0], bc1 = b_base[c1];
        if (r0 < CPU_S) {
            w_f32[r0 * CPU_D + c0] += d0 + bc0;
            w_f32[r0 * CPU_D + c1] += d1 + bc1;
        }
        if (r1 < CPU_S) {
            w_f32[r1 * CPU_D + c0] += d2 + bc0;
            w_f32[r1 * CPU_D + c1] += d3 + bc1;
        }
    }
#elif OPT_SPLIT_SMALL == 3
    // BM=32 x BN=32 Split-K=2 -> 48 * 2 = 96 block tasks (atomicAdd into w_f32, ks=0 adds bias!)
    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 16;
    for (int task = bid; task < CPU_M32 * 8 * 2; task += total_blocks) {
        int kp = task & 1;
        int tile = task >> 1;
        int mb = tile >> 3;
        int nb = tile & 7;
        int m0 = mb * 32;
        int n0 = nb * 32;
        int k_beg = kp * 128;
        int k_end = k_beg + 128;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

#if OPT_GEMM_DBLBUF
        int buf = 0;
        load_tile_32x32_f16(smem.gemm.sA[0], a_f16, m0, k_beg, CPU_D, tid);
        load_wtile_32x32(smem.gemm.sB0[0], w_base, n0, k_beg, CPU_D, CPU_D, tid);
        __syncthreads();
        for (int k = k_beg; k < k_end; k += 32) {
            int next_k = k + 32;
            int nbuf = buf ^ 1;
            if (next_k < k_end) {
                load_tile_32x32_f16(smem.gemm.sA[nbuf], a_f16, m0, next_k, CPU_D, tid);
                load_wtile_32x32(smem.gemm.sB0[nbuf], w_base, n0, next_k, CPU_D, CPU_D, tid);
            }
            unsigned short* sA = smem.gemm.sA[buf];
            unsigned short* sB = smem.gemm.sB0[buf];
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
            if (next_k < k_end) __syncthreads();
            buf = nbuf;
        }
#else
        unsigned short* sA = smem.gemm.sA[0];
        unsigned short* sB = smem.gemm.sB0[0];
        #pragma unroll
        for (int k = k_beg; k < k_end; k += 32) {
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
#endif
        int r0 = m0 + wm + gid, r1 = r0 + 8;
        int c0 = n0 + wn + tid_m * 2, c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
#if QUANT_W8A16
        float sc0 = s_base[c0], sc1 = s_base[c1], sc2 = s_base[c2], sc3 = s_base[c3];
        d0 *= sc0; d2 *= sc0; d1 *= sc1; d3 *= sc1;
        e0 *= sc2; e2 *= sc2; e1 *= sc3; e3 *= sc3;
#endif
        if (kp == 0) {
            d0 += b_base[c0]; d2 += b_base[c0];
            d1 += b_base[c1]; d3 += b_base[c1];
            e0 += b_base[c2]; e2 += b_base[c2];
            e1 += b_base[c3]; e3 += b_base[c3];
        }
        if (r0 < CPU_S) {
            atomicAdd(&w_f32[r0 * CPU_D + c0], d0);
            atomicAdd(&w_f32[r0 * CPU_D + c1], d1);
            atomicAdd(&w_f32[r0 * CPU_D + c2], e0);
            atomicAdd(&w_f32[r0 * CPU_D + c3], e1);
        }
        if (r1 < CPU_S) {
            atomicAdd(&w_f32[r1 * CPU_D + c0], d2);
            atomicAdd(&w_f32[r1 * CPU_D + c1], d3);
            atomicAdd(&w_f32[r1 * CPU_D + c2], e2);
            atomicAdd(&w_f32[r1 * CPU_D + c3], e3);
        }
    }
#elif OPT_SPLIT_SMALL == 4
    // BM=32 x BN=32 Split-K=3 (or 2+1? K=256 has 8 chunks of 32 -> [3,3,2]) -> 48 * 3 = 144 tasks!
    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 16;
    for (int task = bid; task < CPU_M32 * 8 * 3; task += total_blocks) {
        int kp = task % 3;
        int tile = task / 3;
        int mb = tile >> 3;
        int nb = tile & 7;
        int m0 = mb * 32;
        int n0 = nb * 32;
        int k_beg = (kp == 0) ? 0 : ((kp == 1) ? 96 : 192);
        int k_end = (kp == 0) ? 96 : ((kp == 1) ? 192 : 256);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

#if OPT_GEMM_DBLBUF
        int buf = 0;
        load_tile_32x32_f16(smem.gemm.sA[0], a_f16, m0, k_beg, CPU_D, tid);
        load_wtile_32x32(smem.gemm.sB0[0], w_base, n0, k_beg, CPU_D, CPU_D, tid);
        __syncthreads();
        for (int k = k_beg; k < k_end; k += 32) {
            int next_k = k + 32;
            int nbuf = buf ^ 1;
            if (next_k < k_end) {
                load_tile_32x32_f16(smem.gemm.sA[nbuf], a_f16, m0, next_k, CPU_D, tid);
                load_wtile_32x32(smem.gemm.sB0[nbuf], w_base, n0, next_k, CPU_D, CPU_D, tid);
            }
            unsigned short* sA = smem.gemm.sA[buf];
            unsigned short* sB = smem.gemm.sB0[buf];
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
            if (next_k < k_end) __syncthreads();
            buf = nbuf;
        }
#else
        unsigned short* sA = smem.gemm.sA[0];
        unsigned short* sB = smem.gemm.sB0[0];
        for (int k = k_beg; k < k_end; k += 32) {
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
#endif
        int r0 = m0 + wm + gid, r1 = r0 + 8;
        int c0 = n0 + wn + tid_m * 2, c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
#if QUANT_W8A16
        float sc0 = s_base[c0], sc1 = s_base[c1], sc2 = s_base[c2], sc3 = s_base[c3];
        d0 *= sc0; d2 *= sc0; d1 *= sc1; d3 *= sc1;
        e0 *= sc2; e2 *= sc2; e1 *= sc3; e3 *= sc3;
#endif
        if (kp == 0) {
            d0 += b_base[c0]; d2 += b_base[c0];
            d1 += b_base[c1]; d3 += b_base[c1];
            e0 += b_base[c2]; e2 += b_base[c2];
            e1 += b_base[c3]; e3 += b_base[c3];
        }
        if (r0 < CPU_S) {
            atomicAdd(&w_f32[r0 * CPU_D + c0], d0);
            atomicAdd(&w_f32[r0 * CPU_D + c1], d1);
            atomicAdd(&w_f32[r0 * CPU_D + c2], e0);
            atomicAdd(&w_f32[r0 * CPU_D + c3], e1);
        }
        if (r1 < CPU_S) {
            atomicAdd(&w_f32[r1 * CPU_D + c0], d2);
            atomicAdd(&w_f32[r1 * CPU_D + c1], d3);
            atomicAdd(&w_f32[r1 * CPU_D + c2], e2);
            atomicAdd(&w_f32[r1 * CPU_D + c3], e3);
        }
    }
#else
    // Baseline BM=32 x BN=32 (48 tiles) with optional double-buffer
    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 16;
    for (int tile = bid; tile < CPU_M32 * 8; tile += total_blocks) {
        int mb = tile >> 3;
        int nb = tile & 7;
        int m0 = mb * 32;
        int n0 = nb * 32;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

#if OPT_GEMM_DBLBUF
        int buf = 0;
        load_tile_32x32_f16(smem.gemm.sA[0], a_f16, m0, 0, CPU_D, tid);
        load_wtile_32x32(smem.gemm.sB0[0], w_base, n0, 0, CPU_D, CPU_D, tid);
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < CPU_D; k += 32) {
            int next_k = k + 32;
            int nbuf = buf ^ 1;
            if (next_k < CPU_D) {
                load_tile_32x32_f16(smem.gemm.sA[nbuf], a_f16, m0, next_k, CPU_D, tid);
                load_wtile_32x32(smem.gemm.sB0[nbuf], w_base, n0, next_k, CPU_D, CPU_D, tid);
            }
            unsigned short* sA = smem.gemm.sA[buf];
            unsigned short* sB = smem.gemm.sB0[buf];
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
            if (next_k < CPU_D) __syncthreads();
            buf = nbuf;
        }
#else
        unsigned short* sA = smem.gemm.sA[0];
        unsigned short* sB = smem.gemm.sB0[0];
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
#endif
        int r0 = m0 + wm + gid, r1 = r0 + 8;
        int c0 = n0 + wn + tid_m * 2, c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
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
#endif
}

// =========================================================================
// Optimized W3 (K=688 -> N=256) Residual GEMM
// =========================================================================

__device__ __forceinline__ void block_gemm_688x256_add_res_v2(
    CpuSharedMemV2& smem,
    const unsigned short* __restrict__ act_f16,
    const void* __restrict__ w_base,
    const float* __restrict__ s_base,
    const float* __restrict__ b_base,
    float* __restrict__ w_f32,
    const unsigned short* __restrict__ loop_emb_next, // non-null only when l==1 && t+1<CPU_T && OPT_FUSED_LN_CA
    const unsigned short* __restrict__ reinj_f16,
    int bid, int total_blocks, int tid, int warp, int gid, int tid_m
) {
#if OPT_SPLIT_SMALL == 1
    // BM=16 x BN=32 -> 88 tiles
    unsigned short* sA = smem.gemm.sA[0];
    unsigned short* sB = smem.gemm.sB0[0];
    const int wn = warp * 8;
    for (int tile = bid; tile < CPU_M16 * 8; tile += total_blocks) {
        int mb = tile >> 3;
        int nb = tile & 7;
        int m0 = mb * 16;
        int n0 = nb * 32;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if OPT_W3_BK32
        #pragma unroll 4
        for (int k = 0; k < 672; k += 32) {
            load_tile_16x32_f16(sA, act_f16, m0, k, CPU_FF, tid);
            load_wtile_32x32(sB, w_base, n0, k, CPU_FF, CPU_D, tid);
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
        load_tile_16x16_f16(sA, act_f16, m0, 672, CPU_FF, tid);
        load_wtile_32x16(sB, w_base, n0, 672, CPU_FF, tid);
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            int kk = ks + tid_m * 2;
            unsigned int a0 = *reinterpret_cast<const unsigned int*>(sA + gid * SMEM_STRIDE_16 + kk);
            unsigned int a1 = *reinterpret_cast<const unsigned int*>(sA + (gid + 8) * SMEM_STRIDE_16 + kk);
            unsigned int b0 = *reinterpret_cast<const unsigned int*>(sB + (wn + gid) * SMEM_STRIDE_16 + kk);
            mma_m16n8k8_f32_f16(d0, d1, d2, d3, a0, a1, b0);
        }
        __syncthreads();
#else
        #pragma unroll 4
        for (int k = 0; k < CPU_FF; k += 16) {
            load_tile_16x16_f16(sA, act_f16, m0, k, CPU_FF, tid);
            load_wtile_32x16(sB, w_base, n0, k, CPU_FF, tid);
            __syncthreads();
            #pragma unroll
            for (int ks = 0; ks < 16; ks += 8) {
                int kk = ks + tid_m * 2;
                unsigned int a0 = *reinterpret_cast<const unsigned int*>(sA + gid * SMEM_STRIDE_16 + kk);
                unsigned int a1 = *reinterpret_cast<const unsigned int*>(sA + (gid + 8) * SMEM_STRIDE_16 + kk);
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(sB + (wn + gid) * SMEM_STRIDE_16 + kk);
                mma_m16n8k8_f32_f16(d0, d1, d2, d3, a0, a1, b0);
            }
            __syncthreads();
        }
#endif
        int r0 = m0 + gid, r1 = r0 + 8;
        int c0 = n0 + wn + tid_m * 2, c1 = c0 + 1;
#if QUANT_W8A16
        float sc0 = s_base[c0], sc1 = s_base[c1];
        d0 *= sc0; d2 *= sc0; d1 *= sc1; d3 *= sc1;
#endif
        float bc0 = b_base[c0], bc1 = b_base[c1];
        if (loop_emb_next) {
            bc0 += h2f(loop_emb_next[c0]);
            bc1 += h2f(loop_emb_next[c1]);
            if (r0 < CPU_S) {
                w_f32[r0 * CPU_D + c0] += d0 + bc0 + h2f(reinj_f16[r0 * CPU_D + c0]);
                w_f32[r0 * CPU_D + c1] += d1 + bc1 + h2f(reinj_f16[r0 * CPU_D + c1]);
            }
            if (r1 < CPU_S) {
                w_f32[r1 * CPU_D + c0] += d2 + bc0 + h2f(reinj_f16[r1 * CPU_D + c0]);
                w_f32[r1 * CPU_D + c1] += d3 + bc1 + h2f(reinj_f16[r1 * CPU_D + c1]);
            }
        } else {
            if (r0 < CPU_S) {
                w_f32[r0 * CPU_D + c0] += d0 + bc0;
                w_f32[r0 * CPU_D + c1] += d1 + bc1;
            }
            if (r1 < CPU_S) {
                w_f32[r1 * CPU_D + c0] += d2 + bc0;
                w_f32[r1 * CPU_D + c1] += d3 + bc1;
            }
        }
    }
#elif OPT_SPLIT_SMALL == 2
    // BM=32 x BN=16 -> 96 tiles
    unsigned short* sA = smem.gemm.sA[0];
    unsigned short* sB = smem.gemm.sB0[0];
    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 8;
    for (int tile = bid; tile < CPU_M32 * 16; tile += total_blocks) {
        int mb = tile >> 4;
        int nb = tile & 15;
        int m0 = mb * 32;
        int n0 = nb * 16;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if OPT_W3_BK32
        #pragma unroll 4
        for (int k = 0; k < 672; k += 32) {
            load_tile_32x32_f16(sA, act_f16, m0, k, CPU_FF, tid);
            load_wtile_16x32(sB, w_base, n0, k, CPU_FF, tid);
            __syncthreads();
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 8) {
                int kk = ks + tid_m * 2;
                unsigned int a0 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid) * SMEM_STRIDE_32 + kk);
                unsigned int a1 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid + 8) * SMEM_STRIDE_32 + kk);
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(sB + (wn + gid) * SMEM_STRIDE_32 + kk);
                mma_m16n8k8_f32_f16(d0, d1, d2, d3, a0, a1, b0);
            }
            __syncthreads();
        }
        load_tile_32x16_f16(sA, act_f16, m0, 672, CPU_FF, tid);
        if (tid < 64) {
            int lr = tid >> 2, lc = (tid & 3) * 4;
            int r = n0 + lr;
#if QUANT_W8A16
            unsigned int raw = *reinterpret_cast<const unsigned int*>(reinterpret_cast<const unsigned char*>(w_base) + r * CPU_FF + 672 + lc);
            *reinterpret_cast<uint2*>(sB + lr * SMEM_STRIDE_16 + lc) = unpack_i8x4_to_h2x2(raw);
#else
            *reinterpret_cast<uint2*>(sB + lr * SMEM_STRIDE_16 + lc) = *reinterpret_cast<const uint2*>(reinterpret_cast<const unsigned short*>(w_base) + r * CPU_FF + 672 + lc);
#endif
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 16; ks += 8) {
            int kk = ks + tid_m * 2;
            unsigned int a0 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid) * SMEM_STRIDE_16 + kk);
            unsigned int a1 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid + 8) * SMEM_STRIDE_16 + kk);
            unsigned int b0 = *reinterpret_cast<const unsigned int*>(sB + (wn + gid) * SMEM_STRIDE_16 + kk);
            mma_m16n8k8_f32_f16(d0, d1, d2, d3, a0, a1, b0);
        }
        __syncthreads();
#else
        #pragma unroll 4
        for (int k = 0; k < CPU_FF; k += 16) {
            load_tile_32x16_f16(sA, act_f16, m0, k, CPU_FF, tid);
            if (tid < 64) {
                int lr = tid >> 2, lc = (tid & 3) * 4;
                int r = n0 + lr;
#if QUANT_W8A16
                unsigned int raw = *reinterpret_cast<const unsigned int*>(reinterpret_cast<const unsigned char*>(w_base) + r * CPU_FF + k + lc);
                *reinterpret_cast<uint2*>(sB + lr * SMEM_STRIDE_16 + lc) = unpack_i8x4_to_h2x2(raw);
#else
                *reinterpret_cast<uint2*>(sB + lr * SMEM_STRIDE_16 + lc) = *reinterpret_cast<const uint2*>(reinterpret_cast<const unsigned short*>(w_base) + r * CPU_FF + k + lc);
#endif
            }
            __syncthreads();
            #pragma unroll
            for (int ks = 0; ks < 16; ks += 8) {
                int kk = ks + tid_m * 2;
                unsigned int a0 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid) * SMEM_STRIDE_16 + kk);
                unsigned int a1 = *reinterpret_cast<const unsigned int*>(sA + (wm + gid + 8) * SMEM_STRIDE_16 + kk);
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(sB + (wn + gid) * SMEM_STRIDE_16 + kk);
                mma_m16n8k8_f32_f16(d0, d1, d2, d3, a0, a1, b0);
            }
            __syncthreads();
        }
#endif
        int r0 = m0 + wm + gid, r1 = r0 + 8;
        int c0 = n0 + wn + tid_m * 2, c1 = c0 + 1;
#if QUANT_W8A16
        float sc0 = s_base[c0], sc1 = s_base[c1];
        d0 *= sc0; d2 *= sc0; d1 *= sc1; d3 *= sc1;
#endif
        float bc0 = b_base[c0], bc1 = b_base[c1];
        if (loop_emb_next) {
            bc0 += h2f(loop_emb_next[c0]);
            bc1 += h2f(loop_emb_next[c1]);
            if (r0 < CPU_S) {
                w_f32[r0 * CPU_D + c0] += d0 + bc0 + h2f(reinj_f16[r0 * CPU_D + c0]);
                w_f32[r0 * CPU_D + c1] += d1 + bc1 + h2f(reinj_f16[r0 * CPU_D + c1]);
            }
            if (r1 < CPU_S) {
                w_f32[r1 * CPU_D + c0] += d2 + bc0 + h2f(reinj_f16[r1 * CPU_D + c0]);
                w_f32[r1 * CPU_D + c1] += d3 + bc1 + h2f(reinj_f16[r1 * CPU_D + c1]);
            }
        } else {
            if (r0 < CPU_S) {
                w_f32[r0 * CPU_D + c0] += d0 + bc0;
                w_f32[r0 * CPU_D + c1] += d1 + bc1;
            }
            if (r1 < CPU_S) {
                w_f32[r1 * CPU_D + c0] += d2 + bc0;
                w_f32[r1 * CPU_D + c1] += d3 + bc1;
            }
        }
    }
#elif OPT_SPLIT_SMALL == 3 || OPT_SPLIT_SMALL == 4
    constexpr int SK = (OPT_SPLIT_SMALL == 3) ? 2 : 3;
    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 16;
    for (int task = bid; task < CPU_M32 * 8 * SK; task += total_blocks) {
        int kp = task % SK;
        int tile = task / SK;
        int mb = tile >> 3;
        int nb = tile & 7;
        int m0 = mb * 32;
        int n0 = nb * 32;
        // Partition 672 (21 x 32) across SK, plus final 16 (672..688) in last split
        int k_beg, k_end;
        if (SK == 2) {
            k_beg = (kp == 0) ? 0 : 352;
            k_end = (kp == 0) ? 352 : 672;
        } else {
            k_beg = (kp == 0) ? 0 : ((kp == 1) ? 224 : 448);
            k_end = (kp == 0) ? 224 : ((kp == 1) ? 448 : 672);
        }
        bool do_tail = (kp == SK - 1);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

#if OPT_GEMM_DBLBUF && OPT_W3_BK32
        int buf = 0;
        load_tile_32x32_f16(smem.gemm.sA[0], act_f16, m0, k_beg, CPU_FF, tid);
        load_wtile_32x32(smem.gemm.sB0[0], w_base, n0, k_beg, CPU_FF, CPU_D, tid);
        __syncthreads();
        for (int k = k_beg; k < k_end; k += 32) {
            int next_k = k + 32;
            int nbuf = buf ^ 1;
            if (next_k < k_end) {
                load_tile_32x32_f16(smem.gemm.sA[nbuf], act_f16, m0, next_k, CPU_FF, tid);
                load_wtile_32x32(smem.gemm.sB0[nbuf], w_base, n0, next_k, CPU_FF, CPU_D, tid);
            } else if (do_tail) {
                load_tile_32x16_f16(smem.gemm.sA[nbuf], act_f16, m0, 672, CPU_FF, tid);
                load_wtile_32x16(smem.gemm.sB0[nbuf], w_base, n0, 672, CPU_FF, tid);
            }
            unsigned short* sA = smem.gemm.sA[buf];
            unsigned short* sB = smem.gemm.sB0[buf];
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
            if (next_k < k_end || do_tail) __syncthreads();
            buf = nbuf;
        }
        if (do_tail) {
            unsigned short* sA = smem.gemm.sA[buf];
            unsigned short* sB = smem.gemm.sB0[buf];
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
        }
#elif OPT_W3_BK32
        unsigned short* sA = smem.gemm.sA[0];
        unsigned short* sB = smem.gemm.sB0[0];
        #pragma unroll 4
        for (int k = k_beg; k < k_end; k += 32) {
            load_tile_32x32_f16(sA, act_f16, m0, k, CPU_FF, tid);
            load_wtile_32x32(sB, w_base, n0, k, CPU_FF, CPU_D, tid);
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
        if (do_tail) {
            load_tile_32x16_f16(sA, act_f16, m0, 672, CPU_FF, tid);
            load_wtile_32x16(sB, w_base, n0, 672, CPU_FF, tid);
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
#else
        unsigned short* sA = smem.gemm.sA[0];
        unsigned short* sB = smem.gemm.sB0[0];
        int k_end_full = do_tail ? CPU_FF : k_end;
        #pragma unroll 4
        for (int k = k_beg; k < k_end_full; k += 16) {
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
#endif
        int r0 = m0 + wm + gid, r1 = r0 + 8;
        int c0 = n0 + wn + tid_m * 2, c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
#if QUANT_W8A16
        float sc0 = s_base[c0], sc1 = s_base[c1], sc2 = s_base[c2], sc3 = s_base[c3];
        d0 *= sc0; d2 *= sc0; d1 *= sc1; d3 *= sc1;
        e0 *= sc2; e2 *= sc2; e1 *= sc3; e3 *= sc3;
#endif
        if (kp == 0) {
            d0 += b_base[c0]; d2 += b_base[c0];
            d1 += b_base[c1]; d3 += b_base[c1];
            e0 += b_base[c2]; e2 += b_base[c2];
            e1 += b_base[c3]; e3 += b_base[c3];
            if (loop_emb_next) {
                float l0 = h2f(loop_emb_next[c0]), l1 = h2f(loop_emb_next[c1]);
                float l2 = h2f(loop_emb_next[c2]), l3 = h2f(loop_emb_next[c3]);
                d0 += l0; d2 += l0; d1 += l1; d3 += l1;
                e0 += l2; e2 += l2; e1 += l3; e3 += l3;
                if (r0 < CPU_S) {
                    d0 += h2f(reinj_f16[r0 * CPU_D + c0]);
                    d1 += h2f(reinj_f16[r0 * CPU_D + c1]);
                    e0 += h2f(reinj_f16[r0 * CPU_D + c2]);
                    e1 += h2f(reinj_f16[r0 * CPU_D + c3]);
                }
                if (r1 < CPU_S) {
                    d2 += h2f(reinj_f16[r1 * CPU_D + c0]);
                    d3 += h2f(reinj_f16[r1 * CPU_D + c1]);
                    e2 += h2f(reinj_f16[r1 * CPU_D + c2]);
                    e3 += h2f(reinj_f16[r1 * CPU_D + c3]);
                }
            }
        }
        if (r0 < CPU_S) {
            atomicAdd(&w_f32[r0 * CPU_D + c0], d0);
            atomicAdd(&w_f32[r0 * CPU_D + c1], d1);
            atomicAdd(&w_f32[r0 * CPU_D + c2], e0);
            atomicAdd(&w_f32[r0 * CPU_D + c3], e1);
        }
        if (r1 < CPU_S) {
            atomicAdd(&w_f32[r1 * CPU_D + c0], d2);
            atomicAdd(&w_f32[r1 * CPU_D + c1], d3);
            atomicAdd(&w_f32[r1 * CPU_D + c2], e2);
            atomicAdd(&w_f32[r1 * CPU_D + c3], e3);
        }
    }
#else
    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 16;
    for (int tile = bid; tile < CPU_M32 * 8; tile += total_blocks) {
        int mb = tile >> 3;
        int nb = tile & 7;
        int m0 = mb * 32;
        int n0 = nb * 32;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

#if OPT_W3_BK32 && OPT_GEMM_DBLBUF
        int buf = 0;
        load_tile_32x32_f16(smem.gemm.sA[0], act_f16, m0, 0, CPU_FF, tid);
        load_wtile_32x32(smem.gemm.sB0[0], w_base, n0, 0, CPU_FF, CPU_D, tid);
        __syncthreads();
        #pragma unroll 4
        for (int k = 0; k < 672; k += 32) {
            int next_k = k + 32;
            int nbuf = buf ^ 1;
            if (next_k < 672) {
                load_tile_32x32_f16(smem.gemm.sA[nbuf], act_f16, m0, next_k, CPU_FF, tid);
                load_wtile_32x32(smem.gemm.sB0[nbuf], w_base, n0, next_k, CPU_FF, CPU_D, tid);
            } else {
                load_tile_32x16_f16(smem.gemm.sA[nbuf], act_f16, m0, 672, CPU_FF, tid);
                load_wtile_32x16(smem.gemm.sB0[nbuf], w_base, n0, 672, CPU_FF, tid);
            }
            unsigned short* sA = smem.gemm.sA[buf];
            unsigned short* sB = smem.gemm.sB0[buf];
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
            buf = nbuf;
        }
        {
            unsigned short* sA = smem.gemm.sA[buf];
            unsigned short* sB = smem.gemm.sB0[buf];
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
        }
#elif OPT_W3_BK32
        unsigned short* sA = smem.gemm.sA[0];
        unsigned short* sB = smem.gemm.sB0[0];
        #pragma unroll 4
        for (int k = 0; k < 672; k += 32) {
            load_tile_32x32_f16(sA, act_f16, m0, k, CPU_FF, tid);
            load_wtile_32x32(sB, w_base, n0, k, CPU_FF, CPU_D, tid);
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
        load_tile_32x16_f16(sA, act_f16, m0, 672, CPU_FF, tid);
        load_wtile_32x16(sB, w_base, n0, 672, CPU_FF, tid);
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
#elif OPT_GEMM_DBLBUF
        int buf = 0;
        load_tile_32x16_f16(smem.gemm.sA[0], act_f16, m0, 0, CPU_FF, tid);
        load_wtile_32x16(smem.gemm.sB0[0], w_base, n0, 0, CPU_FF, tid);
        __syncthreads();
        #pragma unroll 4
        for (int k = 0; k < CPU_FF; k += 16) {
            int next_k = k + 16;
            int nbuf = buf ^ 1;
            if (next_k < CPU_FF) {
                load_tile_32x16_f16(smem.gemm.sA[nbuf], act_f16, m0, next_k, CPU_FF, tid);
                load_wtile_32x16(smem.gemm.sB0[nbuf], w_base, n0, next_k, CPU_FF, tid);
            }
            unsigned short* sA = smem.gemm.sA[buf];
            unsigned short* sB = smem.gemm.sB0[buf];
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
            if (next_k < CPU_FF) __syncthreads();
            buf = nbuf;
        }
#else
        unsigned short* sA = smem.gemm.sA[0];
        unsigned short* sB = smem.gemm.sB0[0];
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
#endif
        int r0 = m0 + wm + gid, r1 = r0 + 8;
        int c0 = n0 + wn + tid_m * 2, c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
#if QUANT_W8A16
        float sc0 = s_base[c0], sc1 = s_base[c1], sc2 = s_base[c2], sc3 = s_base[c3];
        d0 *= sc0; d2 *= sc0; d1 *= sc1; d3 *= sc1;
        e0 *= sc2; e2 *= sc2; e1 *= sc3; e3 *= sc3;
#endif
        float bc0 = b_base[c0], bc1 = b_base[c1], bc2 = b_base[c2], bc3 = b_base[c3];
        if (loop_emb_next) {
            bc0 += h2f(loop_emb_next[c0]); bc1 += h2f(loop_emb_next[c1]);
            bc2 += h2f(loop_emb_next[c2]); bc3 += h2f(loop_emb_next[c3]);
            if (r0 < CPU_S) {
                w_f32[r0 * CPU_D + c0] += d0 + bc0 + h2f(reinj_f16[r0 * CPU_D + c0]);
                w_f32[r0 * CPU_D + c1] += d1 + bc1 + h2f(reinj_f16[r0 * CPU_D + c1]);
                w_f32[r0 * CPU_D + c2] += e0 + bc2 + h2f(reinj_f16[r0 * CPU_D + c2]);
                w_f32[r0 * CPU_D + c3] += e1 + bc3 + h2f(reinj_f16[r0 * CPU_D + c3]);
            }
            if (r1 < CPU_S) {
                w_f32[r1 * CPU_D + c0] += d2 + bc0 + h2f(reinj_f16[r1 * CPU_D + c0]);
                w_f32[r1 * CPU_D + c1] += d3 + bc1 + h2f(reinj_f16[r1 * CPU_D + c1]);
                w_f32[r1 * CPU_D + c2] += e2 + bc2 + h2f(reinj_f16[r1 * CPU_D + c2]);
                w_f32[r1 * CPU_D + c3] += e3 + bc3 + h2f(reinj_f16[r1 * CPU_D + c3]);
            }
        } else {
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
#endif
}

// =========================================================================
// Tensor-Core FlashDecoding Attention
// =========================================================================

template <int LEN_KV, bool FUSE_CA_QNORM>
__device__ __forceinline__ void block_tc_flash_attn_v2(
    CpuSharedMemV2& smem,
    const void* __restrict__ q_buf,
    const float* __restrict__ ca_q_scale,
    const unsigned short* __restrict__ k_f16,
    const unsigned short* __restrict__ v_f16,
    unsigned short* __restrict__ out_h_f16,
    int bid, int total_blocks, int tid, int warp, int lane, int gid, int tid_m
) {
    const int n_m16 = 11;
    unsigned short* my_sK = smem.attn_kv.sK + warp * (16 * SMEM_STRIDE_32);
#if OPT_ATTN_LDM
    unsigned short* my_sV = smem.attn_kv.sV + warp * (16 * SMEM_STRIDE_32);
#else
    unsigned short* my_sVt = smem.attn_kv.sVt + warp * (32 * SMEM_STRIDE_16);
#endif

    for (int task = bid; task < n_m16 * CPU_H; task += total_blocks) {
        int mb = task >> 3;
        int h = task & 7;
        int m0 = mb * 16;
        int h_off = h * CPU_HD;

#if OPT_Q_F16
        const unsigned short* q_h = reinterpret_cast<const unsigned short*>(q_buf);
        // Fused Q-norm already done in ca_q and sa_qkv -> 128-bit coalesced load of Q[16, 32]!
        if (tid < 64) {
            int lr = tid >> 2;
            int lc = (tid & 3) * 8;
            int sg = m0 + lr;
            uint4 qv = (sg < CPU_S)
                ? *reinterpret_cast<const uint4*>(q_h + sg * CPU_D + h_off + lc)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(smem.attn_kv.sK + lr * SMEM_STRIDE_32 + lc) = qv;
        }
#else
        const float* q_f32 = reinterpret_cast<const float*>(q_buf);
        for (int r = warp; r < 16; r += 4) {
            int s_glob = m0 + r;
            float qv = (s_glob < CPU_S) ? q_f32[s_glob * CPU_D + h_off + lane] : 0.0f;
            if (FUSE_CA_QNORM && s_glob < CPU_S) {
                float inv = rsqrtf(warp_sum(qv * qv) * (1.0f / 32.0f) + 1e-6f);
                qv = qv * inv * ca_q_scale[h_off + lane];
            }
            smem.attn_kv.sK[r * SMEM_STRIDE_32 + lane] = f2h(qv);
        }
#endif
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

        for (int j0 = warp * 16; j0 < LEN_KV; j0 += 64) {
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                int idx = iter * 32 + lane;
                int jr = idx >> 2;
                int jc = (idx & 3) * 8;
                int jg = j0 + jr;
                uint4 kv = (jg < LEN_KV)
                    ? *reinterpret_cast<const uint4*>(k_f16 + jg * CPU_D + h_off + jc)
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(my_sK + jr * SMEM_STRIDE_32 + jc) = kv;

                uint4 vv = (jg < LEN_KV)
                    ? *reinterpret_cast<const uint4*>(v_f16 + jg * CPU_D + h_off + jc)
                    : make_uint4(0u, 0u, 0u, 0u);
#if OPT_ATTN_LDM
                *reinterpret_cast<uint4*>(my_sV + jr * SMEM_STRIDE_32 + jc) = vv;
#else
                my_sVt[(jc + 0) * SMEM_STRIDE_16 + jr] = (unsigned short)(vv.x & 0xFFFFu);
                my_sVt[(jc + 1) * SMEM_STRIDE_16 + jr] = (unsigned short)(vv.x >> 16);
                my_sVt[(jc + 2) * SMEM_STRIDE_16 + jr] = (unsigned short)(vv.y & 0xFFFFu);
                my_sVt[(jc + 3) * SMEM_STRIDE_16 + jr] = (unsigned short)(vv.y >> 16);
                my_sVt[(jc + 4) * SMEM_STRIDE_16 + jr] = (unsigned short)(vv.z & 0xFFFFu);
                my_sVt[(jc + 5) * SMEM_STRIDE_16 + jr] = (unsigned short)(vv.z >> 16);
                my_sVt[(jc + 6) * SMEM_STRIDE_16 + jr] = (unsigned short)(vv.w & 0xFFFFu);
                my_sVt[(jc + 7) * SMEM_STRIDE_16 + jr] = (unsigned short)(vv.w >> 16);
#endif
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

            if (LEN_KV != 128 && (j0 + 16 > LEN_KV)) {
                int c0 = j0 + tid_m * 2;
                int c1 = c0 + 1;
                int c2 = c0 + 8;
                int c3 = c2 + 1;
                if (c0 >= LEN_KV) { s0 = -1e30f; s2 = -1e30f; }
                if (c1 >= LEN_KV) { s1 = -1e30f; s3 = -1e30f; }
                if (c2 >= LEN_KV) { s4 = -1e30f; s6 = -1e30f; }
                if (c3 >= LEN_KV) { s5 = -1e30f; s7 = -1e30f; }
            }

            float bm0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 2));
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xFFFFFFFFu, bm0, 1));
            float new_m0 = fmaxf(m_r0, bm0);

            float bm1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 2));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xFFFFFFFFu, bm1, 1));
            float new_m1 = fmaxf(m_r1, bm1);

            float al0 = __expf(m_r0 - new_m0);
            float al1 = __expf(m_r1 - new_m1);
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                o0[d] *= al0; o1[d] *= al0;
                o2[d] *= al1; o3[d] *= al1;
            }
            sum_r0 *= al0; m_r0 = new_m0;
            sum_r1 *= al1; m_r1 = new_m1;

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

            unsigned int pa0_0 = pack_f2_to_h2(p0, p1);
            unsigned int pa1_0 = pack_f2_to_h2(p2, p3);
            unsigned int pa0_1 = pack_f2_to_h2(p4, p5);
            unsigned int pa1_1 = pack_f2_to_h2(p6, p7);

            #pragma unroll
            for (int dn = 0; dn < 4; ++dn) {
#if OPT_ATTN_LDM
                int v_lr = lane & 15; // threads 0..7 load k=0..7, threads 8..15 load k=8..15
                unsigned int v_smem_addr = (unsigned int)__cvta_generic_to_shared(
                    my_sV + v_lr * SMEM_STRIDE_32 + dn * 8
                );
                unsigned int bv0, bv1;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                    : "=r"(bv0), "=r"(bv1)
                    : "r"(v_smem_addr)
                );
#else
                int v_row = dn * 8 + gid;
                unsigned int bv0 = *reinterpret_cast<const unsigned int*>(my_sVt + v_row * SMEM_STRIDE_16 + tid_m * 2);
                unsigned int bv1 = *reinterpret_cast<const unsigned int*>(my_sVt + v_row * SMEM_STRIDE_16 + 8 + tid_m * 2);
#endif
                mma_m16n8k8_f32_f16(o0[dn], o1[dn], o2[dn], o3[dn], pa0_0, pa1_0, bv0);
                mma_m16n8k8_f32_f16(o0[dn], o1[dn], o2[dn], o3[dn], pa0_1, pa1_1, bv1);
            }
            __syncwarp();
        }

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

// =========================================================================
// Single Window Forward Pass (device function shared by single-shot & GPU-VM burst)
// =========================================================================

__device__ void run_one_window(
    const CpuWeights& W,
    CpuScratchV2& S,
    CpuSharedMemV2& smem,
    unsigned long long& local_gen,
    int total_blocks,
    int bid, int tid, int warp, int lane, int wid, int n_warps,
    int gid, int tid_m, int wm, int wn,
    unsigned int pc_base,
    const unsigned int insts[4],
    const unsigned int rs1_vals[4],
    const unsigned int rs2_vals[4],
    bool track_margin
) {
    // --- Stage 0: Zero-GEMM Table Lookup Init ---
    if (bid == 0 && tid == 0 && track_margin) {
        *S.min_margin_u = 0x7F7FFFFFu; // +FLT_MAX
    }
    for (int j = wid; j < CPU_INST_S; j += n_warps) {
        int w_lane = j >> 5;
        int bit_p = j & 31;
        unsigned int bit_v = (insts[w_lane] >> bit_p) & 1u;
        int tbl_row = (j << 1) + (int)bit_v;
        const uint4* src_k = reinterpret_cast<const uint4*>(W.ca_k_table + tbl_row * CPU_D);
        const uint4* src_v = reinterpret_cast<const uint4*>(W.ca_v_table + tbl_row * CPU_D);
        reinterpret_cast<uint4*>(S.ca_k_f16 + j * CPU_D)[lane] = src_k[lane];
        reinterpret_cast<uint4*>(S.ca_v_f16 + j * CPU_D)[lane] = src_v[lane];
    }

    for (int s = wid; s < CPU_S_PAD; s += n_warps) {
        int k0 = lane * 8;
        if (s < 128) {
            int w_lane = s >> 5;
            int bit_p = s & 31;
            unsigned int pc_w = pc_base + (unsigned int)(w_lane * 4);
            unsigned int bs = ((pc_w >> bit_p) & 1u)
                            | (((rs1_vals[w_lane] >> bit_p) & 1u) << 1)
                            | (((rs2_vals[w_lane] >> bit_p) & 1u) << 2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = k0 + i;
                float wv = h2f(W.w_bit_state[bs * CPU_D + d]) + h2f(W.w_pos_lane[s * CPU_D + d]);
#if OPT_FUSED_LN_CA
                wv += h2f(W.loop_step_emb[d]);
#endif
                S.w_f32[s * CPU_D + d] = wv;
                S.reinj_f16[s * CPU_D + d] = f2h(h2f(W.reinj_bit_state[bs * CPU_D + d])
                                               + h2f(W.reinj_pos_lane[s * CPU_D + d]));
            }
        } else if (s < 136) {
            int ci = s - 128;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = k0 + i;
                float wv = h2f(W.w_ctrl_init[ci * CPU_D + d]);
#if OPT_FUSED_LN_CA
                wv += h2f(W.loop_step_emb[d]);
#endif
                S.w_f32[s * CPU_D + d] = wv;
                S.reinj_f16[s * CPU_D + d] = W.reinj_ctrl[ci * CPU_D + d];
            }
        } else if (s < 168) {
            int pb = s - 136;
            unsigned int bit_v = (pc_base >> pb) & 1u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = k0 + i;
                float wv = h2f(W.w_pc_bit[bit_v * CPU_D + d]) + h2f(W.w_pc_pos[pb * CPU_D + d]);
#if OPT_FUSED_LN_CA
                wv += h2f(W.loop_step_emb[d]);
#endif
                S.w_f32[s * CPU_D + d] = wv;
                S.reinj_f16[s * CPU_D + d] = f2h(h2f(W.reinj_pc_bit[bit_v * CPU_D + d])
                                               + h2f(W.reinj_pc_pos[pb * CPU_D + d]));
            }
        } else if (s < CPU_S) {
            int gi = s - 168;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = k0 + i;
                float wv = h2f(W.w_glob_init[gi * CPU_D + d]);
#if OPT_FUSED_LN_CA
                wv += h2f(W.loop_step_emb[d]);
#endif
                S.w_f32[s * CPU_D + d] = wv;
                S.reinj_f16[s * CPU_D + d] = W.reinj_glob[gi * CPU_D + d];
            }
        } else {
            reinterpret_cast<uint4*>(S.h_f16 + s * CPU_D)[lane] = make_uint4(0u, 0u, 0u, 0u);
            unsigned int* ap = reinterpret_cast<unsigned int*>(S.act_f16 + s * CPU_FF);
            for (int i = lane; i < CPU_FF / 2; i += 32) ap[i] = 0u;
        }
    }
    grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

    // --- Stage 1: T = 12 Recurrent Loops x 2 Sub-Layers ---
    for (int t = 0; t < CPU_T; ++t) {
        // 1a. Reinjection (t > 0) + loop_step_emb[t] + Sub0 LayerNorm(norm_ca)
#if !OPT_FUSED_LN_CA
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
#endif

        // 1b. Sub0 CA Q-Proj (+ optional fused CA Q-Norm into q_f16!)
#if OPT_SPLIT_SMALL == 1
        // BM=16 x BN=32 -> 88 tiles
        {
            unsigned short* sA = smem.gemm.sA[0];
            unsigned short* sB = smem.gemm.sB0[0];
            const int wn16 = warp * 8;
            for (int tile = bid; tile < CPU_M16 * 8; tile += total_blocks) {
                int mb = tile >> 3;
                int nb = tile & 7;
                int m0 = mb * 16;
                int n0 = nb * 32;
#if OPT_FUSED_LN_CA
                compute_ln_stats_16(S.w_f32, m0, smem.ln_mean, smem.ln_inv, warp, lane);
                __syncthreads();
#endif
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int k = 0; k < CPU_D; k += 32) {
#if OPT_FUSED_LN_CA
                    load_tile_16x32_ln_f16(sA, S.w_f32, W.norm_ca_w, W.norm_ca_b, smem.ln_mean, smem.ln_inv, m0, k, tid);
#else
                    load_tile_16x32_f16(sA, S.h_f16, m0, k, CPU_D, tid);
#endif
                    load_wtile_32x32(sB, W.ca_q_w, n0, k, CPU_D, CPU_D, tid);
                    __syncthreads();
                    #pragma unroll
                    for (int ks = 0; ks < 32; ks += 8) {
                        int kk = ks + tid_m * 2;
                        unsigned int a0 = *reinterpret_cast<const unsigned int*>(sA + gid * SMEM_STRIDE_32 + kk);
                        unsigned int a1 = *reinterpret_cast<const unsigned int*>(sA + (gid + 8) * SMEM_STRIDE_32 + kk);
                        unsigned int b0 = *reinterpret_cast<const unsigned int*>(sB + (wn16 + gid) * SMEM_STRIDE_32 + kk);
                        mma_m16n8k8_f32_f16(d0, d1, d2, d3, a0, a1, b0);
                    }
                    __syncthreads();
                }
                int r0 = m0 + gid, r1 = r0 + 8;
                int c0 = n0 + wn16 + tid_m * 2, c1 = c0 + 1;
#if QUANT_W8A16
                float sc0 = W.ca_q_s[c0], sc1 = W.ca_q_s[c1];
                d0 *= sc0; d2 *= sc0; d1 *= sc1; d3 *= sc1;
#endif
                d0 += W.ca_q_b[c0]; d2 += W.ca_q_b[c0];
                d1 += W.ca_q_b[c1]; d3 += W.ca_q_b[c1];
#if OPT_Q_F16
                int lc0 = wn16 + tid_m * 2;
                smem.qk_stage[gid * 32 + lc0 + 0] = d0;
                smem.qk_stage[gid * 32 + lc0 + 1] = d1;
                smem.qk_stage[(gid + 8) * 32 + lc0 + 0] = d2;
                smem.qk_stage[(gid + 8) * 32 + lc0 + 1] = d3;
                __syncthreads();
                unsigned short* q_h = reinterpret_cast<unsigned short*>(S.q_buf);
                float scale_w = W.ca_q_scale[n0 + lane];
                for (int rr = warp; rr < 16; rr += 4) {
                    int s_glob = m0 + rr;
                    if (s_glob < CPU_S) {
                        float v = smem.qk_stage[rr * 32 + lane];
                        float inv = rsqrtf(warp_sum(v * v) * (1.0f / 32.0f) + 1e-6f);
                        q_h[s_glob * CPU_D + n0 + lane] = f2h(v * inv * scale_w);
                    }
                }
                __syncthreads();
#else
                float* q_f32 = reinterpret_cast<float*>(S.q_buf);
                if (r0 < CPU_S) { q_f32[r0 * CPU_D + c0] = d0; q_f32[r0 * CPU_D + c1] = d1; }
                if (r1 < CPU_S) { q_f32[r1 * CPU_D + c0] = d2; q_f32[r1 * CPU_D + c1] = d3; }
#endif
            }
        }
#else
        for (int tile = bid; tile < CPU_M32 * 8; tile += total_blocks) {
            int mb = tile >> 3;
            int nb = tile & 7;
            int m0 = mb * 32;
            int n0 = nb * 32;
#if OPT_FUSED_LN_CA
            compute_ln_stats_32(S.w_f32, m0, smem.ln_mean, smem.ln_inv, warp, lane);
            __syncthreads();
#endif
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#if OPT_GEMM_DBLBUF
            int buf = 0;
#if OPT_FUSED_LN_CA
            load_tile_32x32_ln_f16(smem.gemm.sA[0], S.w_f32, W.norm_ca_w, W.norm_ca_b, smem.ln_mean, smem.ln_inv, m0, 0, tid);
#else
            load_tile_32x32_f16(smem.gemm.sA[0], S.h_f16, m0, 0, CPU_D, tid);
#endif
            load_wtile_32x32(smem.gemm.sB0[0], W.ca_q_w, n0, 0, CPU_D, CPU_D, tid);
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < CPU_D; k += 32) {
                int next_k = k + 32;
                int nbuf = buf ^ 1;
                if (next_k < CPU_D) {
#if OPT_FUSED_LN_CA
                    load_tile_32x32_ln_f16(smem.gemm.sA[nbuf], S.w_f32, W.norm_ca_w, W.norm_ca_b, smem.ln_mean, smem.ln_inv, m0, next_k, tid);
#else
                    load_tile_32x32_f16(smem.gemm.sA[nbuf], S.h_f16, m0, next_k, CPU_D, tid);
#endif
                    load_wtile_32x32(smem.gemm.sB0[nbuf], W.ca_q_w, n0, next_k, CPU_D, CPU_D, tid);
                }
                unsigned short* sA = smem.gemm.sA[buf];
                unsigned short* sB0 = smem.gemm.sB0[buf];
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
                if (next_k < CPU_D) __syncthreads();
                buf = nbuf;
            }
#else
            unsigned short* sA = smem.gemm.sA[0];
            unsigned short* sB0 = smem.gemm.sB0[0];
            #pragma unroll
            for (int k = 0; k < CPU_D; k += 32) {
#if OPT_FUSED_LN_CA
                load_tile_32x32_ln_f16(sA, S.w_f32, W.norm_ca_w, W.norm_ca_b, smem.ln_mean, smem.ln_inv, m0, k, tid);
#else
                load_tile_32x32_f16(sA, S.h_f16, m0, k, CPU_D, tid);
#endif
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
#endif
            int r0 = m0 + wm + gid, r1 = r0 + 8;
            int c0 = n0 + wn + tid_m * 2, c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
#if QUANT_W8A16
            float sc0 = W.ca_q_s[c0], sc1 = W.ca_q_s[c1], sc2 = W.ca_q_s[c2], sc3 = W.ca_q_s[c3];
            d0 *= sc0; d2 *= sc0; d1 *= sc1; d3 *= sc1;
            e0 *= sc2; e2 *= sc2; e1 *= sc3; e3 *= sc3;
#endif
            float bc0 = W.ca_q_b[c0], bc1 = W.ca_q_b[c1], bc2 = W.ca_q_b[c2], bc3 = W.ca_q_b[c3];
            d0 += bc0; d1 += bc1; d2 += bc0; d3 += bc1;
            e0 += bc2; e1 += bc3; e2 += bc2; e3 += bc3;
#if OPT_Q_F16
            __syncthreads();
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
            unsigned short* q_h = reinterpret_cast<unsigned short*>(S.q_buf);
            float scale_w = W.ca_q_scale[n0 + lane];
            for (int rr = warp; rr < 32; rr += 4) {
                int s_glob = m0 + rr;
                if (s_glob < CPU_S) {
                    float v = smem.qk_stage[rr * 32 + lane];
                    float inv = rsqrtf(warp_sum(v * v) * (1.0f / 32.0f) + 1e-6f);
                    q_h[s_glob * CPU_D + n0 + lane] = f2h(v * inv * scale_w);
                }
            }
            __syncthreads();
#else
            float* q_f32 = reinterpret_cast<float*>(S.q_buf);
            if (r0 < CPU_S) {
                q_f32[r0 * CPU_D + c0] = d0; q_f32[r0 * CPU_D + c1] = d1;
                q_f32[r0 * CPU_D + c2] = e0; q_f32[r0 * CPU_D + c3] = e1;
            }
            if (r1 < CPU_S) {
                q_f32[r1 * CPU_D + c0] = d2; q_f32[r1 * CPU_D + c1] = d3;
                q_f32[r1 * CPU_D + c2] = e2; q_f32[r1 * CPU_D + c3] = e3;
            }
#endif
        }
#endif
        grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

        // 1c. CA FlashDecoding Attention (172x128)
        block_tc_flash_attn_v2<CPU_INST_S, (OPT_Q_F16 == 0)>(
            smem, S.q_buf, W.ca_q_scale, S.ca_k_f16, S.ca_v_f16, S.h_f16, bid, total_blocks, tid, warp, lane, gid, tid_m
        );
        grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

        // 1d. Sub0 CA Out-Proj + Residual
        block_gemm_256x256_add_res_v2(
            smem, S.h_f16, W.ca_o_w, W.ca_o_s, W.ca_o_b, S.w_f32, bid, total_blocks, tid, warp, gid, tid_m
        );
        grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

        // --- Sub-layers 0 & 1: Self-Attention + SwiGLU FFN ---
        for (int l = 0; l < 2; ++l) {
#if !OPT_FUSED_LN
            for (int s = wid; s < CPU_S; s += n_warps) {
                warp_layernorm_256_to_f16(
                    S.w_f32 + s * CPU_D, W.norm_sa_w[l], W.norm_sa_b[l], S.h_f16 + s * CPU_D, lane
                );
            }
            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);
#endif

            // SA QKV-Proj + Fused QK-Norm + 2D-RoPE
#if OPT_SA_QKV_BAL136
            // Perfectly load-balanced 136 tasks (matches 34 SMs * 4 blocks/SM EXACTLY!):
            //   tasks 0..87  : Q[h]+K[h] paired sharing sA & rope2d, BM=16 x BN=32 (11*8=88, 262 KFLOPs/block!)
            //   tasks 88..135: V[h] standalone, BM=32 x BN=32 (6*8=48, 262 KFLOPs/block!)
            // Zero wave-2 tail on grid=136 and only 8 accumulator regs/thread!
            for (int task = bid; task < (CPU_M16 * 8 + CPU_M32 * 8); task += total_blocks) {
                if (task < CPU_M16 * 8) {
                    int mb = task >> 3;
                    int h = task & 7;
                    int m0 = mb * 16;
                    int h_off = h * 32;
                    int nq = h_off;
                    int nk = 256 + h_off;
                    int wn16 = warp * 8;
#if OPT_FUSED_LN
                    compute_ln_stats_16(S.w_f32, m0, smem.ln_mean, smem.ln_inv, warp, lane);
                    __syncthreads();
#endif
                    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                    float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
#if OPT_GEMM_DBLBUF
                    int buf = 0;
#if OPT_FUSED_LN
                    load_tile_16x32_ln_f16(smem.gemm.sA[0], S.w_f32, W.norm_sa_w[l], W.norm_sa_b[l], smem.ln_mean, smem.ln_inv, m0, 0, tid);
#else
                    load_tile_16x32_f16(smem.gemm.sA[0], S.h_f16, m0, 0, CPU_D, tid);
#endif
                    load_wtile_32x32(smem.gemm.sB0[0], W.sa_qkv_w[l], nq, 0, CPU_D, 768, tid);
                    load_wtile_32x32(smem.gemm.sB1[0], W.sa_qkv_w[l], nk, 0, CPU_D, 768, tid);
                    __syncthreads();
                    #pragma unroll
                    for (int k = 0; k < CPU_D; k += 32) {
                        int next_k = k + 32;
                        int nbuf = buf ^ 1;
                        if (next_k < CPU_D) {
#if OPT_FUSED_LN
                            load_tile_16x32_ln_f16(smem.gemm.sA[nbuf], S.w_f32, W.norm_sa_w[l], W.norm_sa_b[l], smem.ln_mean, smem.ln_inv, m0, next_k, tid);
#else
                            load_tile_16x32_f16(smem.gemm.sA[nbuf], S.h_f16, m0, next_k, CPU_D, tid);
#endif
                            load_wtile_32x32(smem.gemm.sB0[nbuf], W.sa_qkv_w[l], nq, next_k, CPU_D, 768, tid);
                            load_wtile_32x32(smem.gemm.sB1[nbuf], W.sa_qkv_w[l], nk, next_k, CPU_D, 768, tid);
                        }
                        unsigned short* sA = smem.gemm.sA[buf];
                        unsigned short* sB0 = smem.gemm.sB0[buf];
                        unsigned short* sB1 = smem.gemm.sB1[buf];
                        #pragma unroll
                        for (int ks = 0; ks < 32; ks += 8) {
                            int kk = ks + tid_m * 2;
                            unsigned int a0 = *reinterpret_cast<const unsigned int*>(sA + gid * SMEM_STRIDE_32 + kk);
                            unsigned int a1 = *reinterpret_cast<const unsigned int*>(sA + (gid + 8) * SMEM_STRIDE_32 + kk);
                            unsigned int bq = *reinterpret_cast<const unsigned int*>(sB0 + (wn16 + gid) * SMEM_STRIDE_32 + kk);
                            unsigned int bk = *reinterpret_cast<const unsigned int*>(sB1 + (wn16 + gid) * SMEM_STRIDE_32 + kk);
                            mma_m16n8k8_f32_f16(q0, q1, q2, q3, a0, a1, bq);
                            mma_m16n8k8_f32_f16(k0, k1, k2, k3, a0, a1, bk);
                        }
                        if (next_k < CPU_D) __syncthreads();
                        buf = nbuf;
                    }
                    __syncthreads();
#else
                    unsigned short* sA = smem.gemm.sA[0];
                    unsigned short* sB0 = smem.gemm.sB0[0];
                    unsigned short* sB1 = smem.gemm.sB1[0];
                    #pragma unroll
                    for (int k = 0; k < CPU_D; k += 32) {
#if OPT_FUSED_LN
                        load_tile_16x32_ln_f16(sA, S.w_f32, W.norm_sa_w[l], W.norm_sa_b[l], smem.ln_mean, smem.ln_inv, m0, k, tid);
#else
                        load_tile_16x32_f16(sA, S.h_f16, m0, k, CPU_D, tid);
#endif
                        load_wtile_32x32(sB0, W.sa_qkv_w[l], nq, k, CPU_D, 768, tid);
                        load_wtile_32x32(sB1, W.sa_qkv_w[l], nk, k, CPU_D, 768, tid);
                        __syncthreads();
                        #pragma unroll
                        for (int ks = 0; ks < 32; ks += 8) {
                            int kk = ks + tid_m * 2;
                            unsigned int a0 = *reinterpret_cast<const unsigned int*>(sA + gid * SMEM_STRIDE_32 + kk);
                            unsigned int a1 = *reinterpret_cast<const unsigned int*>(sA + (gid + 8) * SMEM_STRIDE_32 + kk);
                            unsigned int bq = *reinterpret_cast<const unsigned int*>(sB0 + (wn16 + gid) * SMEM_STRIDE_32 + kk);
                            unsigned int bk = *reinterpret_cast<const unsigned int*>(sB1 + (wn16 + gid) * SMEM_STRIDE_32 + kk);
                            mma_m16n8k8_f32_f16(q0, q1, q2, q3, a0, a1, bq);
                            mma_m16n8k8_f32_f16(k0, k1, k2, k3, a0, a1, bk);
                        }
                        __syncthreads();
                    }
#endif
                    int cq0 = nq + wn16 + tid_m * 2, cq1 = cq0 + 1;
                    int ck0 = nk + wn16 + tid_m * 2, ck1 = ck0 + 1;
#if QUANT_W8A16
                    float sq0 = W.sa_qkv_s[l][cq0], sq1 = W.sa_qkv_s[l][cq1];
                    float sk0 = W.sa_qkv_s[l][ck0], sk1 = W.sa_qkv_s[l][ck1];
                    q0 *= sq0; q2 *= sq0; q1 *= sq1; q3 *= sq1;
                    k0 *= sk0; k2 *= sk0; k1 *= sk1; k3 *= sk1;
#endif
                    q0 += W.sa_qkv_b[l][cq0]; q2 += W.sa_qkv_b[l][cq0];
                    q1 += W.sa_qkv_b[l][cq1]; q3 += W.sa_qkv_b[l][cq1];
                    k0 += W.sa_qkv_b[l][ck0]; k2 += W.sa_qkv_b[l][ck0];
                    k1 += W.sa_qkv_b[l][ck1]; k3 += W.sa_qkv_b[l][ck1];

                    int lc0 = wn16 + tid_m * 2;
                    smem.qk_stage[gid * 32 + lc0 + 0] = q0;
                    smem.qk_stage[gid * 32 + lc0 + 1] = q1;
                    smem.qk_stage[(gid + 8) * 32 + lc0 + 0] = q2;
                    smem.qk_stage[(gid + 8) * 32 + lc0 + 1] = q3;
                    smem.qk_stage[512 + gid * 32 + lc0 + 0] = k0;
                    smem.qk_stage[512 + gid * 32 + lc0 + 1] = k1;
                    smem.qk_stage[512 + (gid + 8) * 32 + lc0 + 0] = k2;
                    smem.qk_stage[512 + (gid + 8) * 32 + lc0 + 1] = k3;
                    __syncthreads();

                    float q_sc = W.sa_q_scale[l][h_off + lane];
                    float k_sc = W.sa_k_norm_w[l][lane];
                    for (int rr = warp; rr < 16; rr += 4) {
                        int s_glob = m0 + rr;
                        if (s_glob < CPU_S) {
                            float r_cos = W.rope2d_cos[s_glob * 16 + (lane >> 1)];
                            float r_sin = W.rope2d_sin[s_glob * 16 + (lane >> 1)];

                            float qv = smem.qk_stage[rr * 32 + lane];
                            float qinv = rsqrtf(warp_sum(qv * qv) * (1.0f / 32.0f) + 1e-6f);
                            qv = qv * qinv * q_sc;
                            float qvp = __shfl_xor_sync(0xFFFFFFFFu, qv, 1);
                            float qrot = (lane & 1) ? (qvp * r_sin + qv * r_cos) : (qv * r_cos - qvp * r_sin);
#if OPT_Q_F16
                            reinterpret_cast<unsigned short*>(S.q_buf)[s_glob * CPU_D + h_off + lane] = f2h(qrot);
#else
                            reinterpret_cast<float*>(S.q_buf)[s_glob * CPU_D + h_off + lane] = qrot;
#endif
                            float kv = smem.qk_stage[512 + rr * 32 + lane];
                            float kinv = rsqrtf(warp_sum(kv * kv) * (1.0f / 32.0f) + 1e-6f);
                            kv = kv * kinv * k_sc;
                            float kvp = __shfl_xor_sync(0xFFFFFFFFu, kv, 1);
                            float krot = (lane & 1) ? (kvp * r_sin + kv * r_cos) : (kv * r_cos - kvp * r_sin);
                            S.k_f16[s_glob * CPU_D + h_off + lane] = f2h(krot);
                        }
                    }
                    __syncthreads();
                } else {
                    int vt = task - CPU_M16 * 8;
                    int mb = vt >> 3;
                    int h = vt & 7;
                    int m0 = mb * 32;
                    int n0 = 512 + h * 32;
#if OPT_FUSED_LN
                    compute_ln_stats_32(S.w_f32, m0, smem.ln_mean, smem.ln_inv, warp, lane);
                    __syncthreads();
#endif
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#if OPT_GEMM_DBLBUF
                    int buf = 0;
#if OPT_FUSED_LN
                    load_tile_32x32_ln_f16(smem.gemm.sA[0], S.w_f32, W.norm_sa_w[l], W.norm_sa_b[l], smem.ln_mean, smem.ln_inv, m0, 0, tid);
#else
                    load_tile_32x32_f16(smem.gemm.sA[0], S.h_f16, m0, 0, CPU_D, tid);
#endif
                    load_wtile_32x32(smem.gemm.sB0[0], W.sa_qkv_w[l], n0, 0, CPU_D, 768, tid);
                    __syncthreads();
                    #pragma unroll
                    for (int k = 0; k < CPU_D; k += 32) {
                        int next_k = k + 32;
                        int nbuf = buf ^ 1;
                        if (next_k < CPU_D) {
#if OPT_FUSED_LN
                            load_tile_32x32_ln_f16(smem.gemm.sA[nbuf], S.w_f32, W.norm_sa_w[l], W.norm_sa_b[l], smem.ln_mean, smem.ln_inv, m0, next_k, tid);
#else
                            load_tile_32x32_f16(smem.gemm.sA[nbuf], S.h_f16, m0, next_k, CPU_D, tid);
#endif
                            load_wtile_32x32(smem.gemm.sB0[nbuf], W.sa_qkv_w[l], n0, next_k, CPU_D, 768, tid);
                        }
                        unsigned short* sA = smem.gemm.sA[buf];
                        unsigned short* sB0 = smem.gemm.sB0[buf];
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
                        if (next_k < CPU_D) __syncthreads();
                        buf = nbuf;
                    }
#else
                    unsigned short* sA = smem.gemm.sA[0];
                    unsigned short* sB0 = smem.gemm.sB0[0];
                    #pragma unroll
                    for (int k = 0; k < CPU_D; k += 32) {
#if OPT_FUSED_LN
                        load_tile_32x32_ln_f16(sA, S.w_f32, W.norm_sa_w[l], W.norm_sa_b[l], smem.ln_mean, smem.ln_inv, m0, k, tid);
#else
                        load_tile_32x32_f16(sA, S.h_f16, m0, k, CPU_D, tid);
#endif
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
#endif
                    int r0 = m0 + wm + gid, r1 = r0 + 8;
                    int c0 = n0 + wn + tid_m * 2, c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
#if QUANT_W8A16
                    float sc0 = W.sa_qkv_s[l][c0], sc1 = W.sa_qkv_s[l][c1];
                    float sc2 = W.sa_qkv_s[l][c2], sc3 = W.sa_qkv_s[l][c3];
                    d0 *= sc0; d2 *= sc0; d1 *= sc1; d3 *= sc1;
                    e0 *= sc2; e2 *= sc2; e1 *= sc3; e3 *= sc3;
#endif
                    d0 += W.sa_qkv_b[l][c0]; d2 += W.sa_qkv_b[l][c0];
                    d1 += W.sa_qkv_b[l][c1]; d3 += W.sa_qkv_b[l][c1];
                    e0 += W.sa_qkv_b[l][c2]; e2 += W.sa_qkv_b[l][c2];
                    e1 += W.sa_qkv_b[l][c3]; e3 += W.sa_qkv_b[l][c3];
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
#else
            for (int tile = bid; tile < CPU_M32 * 24; tile += total_blocks) {
                int mb = tile / 24;
                int nb = tile - mb * 24;
                int m0 = mb * 32;
                int n0 = nb * 32;
#if OPT_FUSED_LN
                compute_ln_stats_32(S.w_f32, m0, smem.ln_mean, smem.ln_inv, warp, lane);
                __syncthreads();
#endif
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
#if OPT_GEMM_DBLBUF
                int buf = 0;
#if OPT_FUSED_LN
                load_tile_32x32_ln_f16(smem.gemm.sA[0], S.w_f32, W.norm_sa_w[l], W.norm_sa_b[l], smem.ln_mean, smem.ln_inv, m0, 0, tid);
#else
                load_tile_32x32_f16(smem.gemm.sA[0], S.h_f16, m0, 0, CPU_D, tid);
#endif
                load_wtile_32x32(smem.gemm.sB0[0], W.sa_qkv_w[l], n0, 0, CPU_D, 768, tid);
                __syncthreads();
                #pragma unroll
                for (int k = 0; k < CPU_D; k += 32) {
                    int next_k = k + 32;
                    int nbuf = buf ^ 1;
                    if (next_k < CPU_D) {
#if OPT_FUSED_LN
                        load_tile_32x32_ln_f16(smem.gemm.sA[nbuf], S.w_f32, W.norm_sa_w[l], W.norm_sa_b[l], smem.ln_mean, smem.ln_inv, m0, next_k, tid);
#else
                        load_tile_32x32_f16(smem.gemm.sA[nbuf], S.h_f16, m0, next_k, CPU_D, tid);
#endif
                        load_wtile_32x32(smem.gemm.sB0[nbuf], W.sa_qkv_w[l], n0, next_k, CPU_D, 768, tid);
                    }
                    unsigned short* sA = smem.gemm.sA[buf];
                    unsigned short* sB0 = smem.gemm.sB0[buf];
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
                    if (next_k < CPU_D) __syncthreads();
                    buf = nbuf;
                }
#else
                unsigned short* sA = smem.gemm.sA[0];
                unsigned short* sB0 = smem.gemm.sB0[0];
                #pragma unroll
                for (int k = 0; k < CPU_D; k += 32) {
#if OPT_FUSED_LN
                    load_tile_32x32_ln_f16(sA, S.w_f32, W.norm_sa_w[l], W.norm_sa_b[l], smem.ln_mean, smem.ln_inv, m0, k, tid);
#else
                    load_tile_32x32_f16(sA, S.h_f16, m0, k, CPU_D, tid);
#endif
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
#endif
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
#if OPT_GEMM_DBLBUF
                    __syncthreads();
#endif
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
#if OPT_Q_F16
                            if (is_q) reinterpret_cast<unsigned short*>(S.q_buf)[s_glob * CPU_D + h_off + lane] = f2h(rot);
                            else      S.k_f16[s_glob * CPU_D + h_off + lane] = f2h(rot);
#else
                            if (is_q) reinterpret_cast<float*>(S.q_buf)[s_glob * CPU_D + h_off + lane] = rot;
                            else      S.k_f16[s_glob * CPU_D + h_off + lane] = f2h(rot);
#endif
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
#endif
            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

            // SA FlashDecoding Self-Attention (172x172)
            block_tc_flash_attn_v2<CPU_S, false>(
                smem, S.q_buf, nullptr, S.k_f16, S.v_f16, S.h_f16, bid, total_blocks, tid, warp, lane, gid, tid_m
            );
            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

            // SA Out-Proj + Residual
            block_gemm_256x256_add_res_v2(
                smem, S.h_f16, W.sa_o_w[l], W.sa_o_s[l], W.sa_o_b[l], S.w_f32, bid, total_blocks, tid, warp, gid, tid_m
            );
            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

#if !OPT_FUSED_LN
            for (int s = wid; s < CPU_S; s += n_warps) {
                warp_layernorm_256_to_f16(
                    S.w_f32 + s * CPU_D, W.norm_ffn_w[l], W.norm_ffn_b[l], S.h_f16 + s * CPU_D, lane
                );
            }
            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);
#endif

            // Fused SwiGLU W12: 6 M-tiles x 22 N-pair-tiles = 132 block tiles
            for (int tile = bid; tile < CPU_M32 * 22; tile += total_blocks) {
                int mb = tile / 22;
                int nb = tile - mb * 22;
                int m0 = mb * 32;
                int n0 = nb * 32;
#if OPT_FUSED_LN
                compute_ln_stats_32(S.w_f32, m0, smem.ln_mean, smem.ln_inv, warp, lane);
                __syncthreads();
#endif
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

#if OPT_GEMM_DBLBUF
                int buf = 0;
#if OPT_FUSED_LN
                load_tile_32x32_ln_f16(smem.gemm.sA[0], S.w_f32, W.norm_ffn_w[l], W.norm_ffn_b[l], smem.ln_mean, smem.ln_inv, m0, 0, tid);
#else
                load_tile_32x32_f16(smem.gemm.sA[0], S.h_f16, m0, 0, CPU_D, tid);
#endif
                load_wtile_32x32(smem.gemm.sB0[0], W.w12_w[l], n0, 0, CPU_D, CPU_FF, tid);
                load_wtile_32x32(smem.gemm.sB1[0], W.w12_w[l], n0 + CPU_FF, 0, CPU_D, 2 * CPU_FF, tid);
                __syncthreads();
                #pragma unroll
                for (int k = 0; k < CPU_D; k += 32) {
                    int next_k = k + 32;
                    int nbuf = buf ^ 1;
                    if (next_k < CPU_D) {
#if OPT_FUSED_LN
                        load_tile_32x32_ln_f16(smem.gemm.sA[nbuf], S.w_f32, W.norm_ffn_w[l], W.norm_ffn_b[l], smem.ln_mean, smem.ln_inv, m0, next_k, tid);
#else
                        load_tile_32x32_f16(smem.gemm.sA[nbuf], S.h_f16, m0, next_k, CPU_D, tid);
#endif
                        load_wtile_32x32(smem.gemm.sB0[nbuf], W.w12_w[l], n0, next_k, CPU_D, CPU_FF, tid);
                        load_wtile_32x32(smem.gemm.sB1[nbuf], W.w12_w[l], n0 + CPU_FF, next_k, CPU_D, 2 * CPU_FF, tid);
                    }
                    unsigned short* sA = smem.gemm.sA[buf];
                    unsigned short* sB0 = smem.gemm.sB0[buf];
                    unsigned short* sB1 = smem.gemm.sB1[buf];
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
                    if (next_k < CPU_D) __syncthreads();
                    buf = nbuf;
                }
#else
                unsigned short* sA = smem.gemm.sA[0];
                unsigned short* sB0 = smem.gemm.sB0[0];
                unsigned short* sB1 = smem.gemm.sB1[0];
                #pragma unroll
                for (int k = 0; k < CPU_D; k += 32) {
#if OPT_FUSED_LN
                    load_tile_32x32_ln_f16(sA, S.w_f32, W.norm_ffn_w[l], W.norm_ffn_b[l], smem.ln_mean, smem.ln_inv, m0, k, tid);
#else
                    load_tile_32x32_f16(sA, S.h_f16, m0, k, CPU_D, tid);
#endif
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
#endif
                int r0 = m0 + wm + gid, r1 = r0 + 8;
                int c0 = n0 + wn + tid_m * 2, c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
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
                    if (r0 < CPU_S) dst_act[r0 * (CPU_FF >> 1) + ch] = pack_f2_to_h2(fast_silu(g0) * u0, fast_silu(g1) * u1);
                    if (r1 < CPU_S) dst_act[r1 * (CPU_FF >> 1) + ch] = pack_f2_to_h2(fast_silu(g2) * u2, fast_silu(g3) * u3);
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
                    if (r0 < CPU_S) dst_act[r0 * (CPU_FF >> 1) + ch2] = pack_f2_to_h2(fast_silu(g4) * u4, fast_silu(g5) * u5);
                    if (r1 < CPU_S) dst_act[r1 * (CPU_FF >> 1) + ch2] = pack_f2_to_h2(fast_silu(g6) * u6, fast_silu(g7) * u7);
                }
            }
            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

            // FFN W3 + Residual (K = 688)
            const unsigned short* next_le =
#if OPT_FUSED_LN_CA
                (l == 1 && (t + 1) < CPU_T) ? (W.loop_step_emb + (t + 1) * CPU_D) : nullptr;
#else
                nullptr;
#endif
            block_gemm_688x256_add_res_v2(
                smem, S.act_f16, W.w3_w[l], W.w3_s[l], W.w3_b[l], S.w_f32,
                next_le, S.reinj_f16, bid, total_blocks, tid, warp, gid, tid_m
            );
            grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);
        }
    }

    // --- Stage 2: Final LayerNorm + Exact FP32 Heads Readout (+ optional margin tracking) ---
    for (int s = wid; s < 169; s += n_warps) {
        if (s >= 128 && s < 136 && ((s - 128) & 1) == 1) continue;

        const float* xr = S.w_f32 + s * CPU_D;
        int k0 = lane * 8;
        const float4* xr4 = reinterpret_cast<const float4*>(xr + k0);
        float4 a = xr4[0], b = xr4[1];
        float sum = a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
        float mean = warp_sum(sum) * (1.0f / 256.0f);
        float v[8] = {
            a.x - mean, a.y - mean, a.z - mean, a.w - mean,
            b.x - mean, b.y - mean, b.z - mean, b.w - mean
        };
        float vs = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) vs += v[i] * v[i];
        float inv = rsqrtf(warp_sum(vs) * (1.0f / 256.0f) + 1e-5f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = v[i] * inv * W.final_norm_w[k0 + i] + W.final_norm_b[k0 + i];
        }

        float local_min_m = 1e30f;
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
                if (track_margin) local_min_m = fminf(fabsf(l_alu), fabsf(l_mw));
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
            float second_val = -1e30f;
            for (int m = 0; m < 9; ++m) {
                float dm = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dm += v[i] * W.mem_op_head_w[m * CPU_D + k0 + i];
                }
                float lm = warp_sum(dm) + W.mem_op_head_b[m];
                if (lm > best_val) {
                    second_val = best_val;
                    best_val = lm;
                    best_mop = m;
                } else if (lm > second_val) {
                    second_val = lm;
                }
            }
            if (lane == 0) {
                S.out_ctrl[w_lane] = (l_com > 0.0f) ? 1u : 0u;
                S.out_ctrl[4 + w_lane] = (l_we > 0.0f) ? 1u : 0u;
                S.out_ctrl[8 + w_lane] = (unsigned int)best_mop;
                if (track_margin) {
                    local_min_m = fminf(fminf(fabsf(l_com), fabsf(l_we)), best_val - second_val);
                }
            }
        } else if (s < 168) {
            int pb = s - 136;
            float dp = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dp += v[i] * W.next_pc_head_w[k0 + i];
            float l_pc = warp_sum(dp) + W.next_pc_head_b[0];
            if (lane == 0) {
                S.out_pc_bits[pb] = (l_pc > 0.0f) ? 1u : 0u;
                if (track_margin) local_min_m = fabsf(l_pc);
            }
        } else {
            float dh = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dh += v[i] * W.halt_head_w[k0 + i];
            float l_halt = warp_sum(dh) + W.halt_head_b[0];
            if (lane == 0) {
                S.out_ctrl[12] = (l_halt > 0.0f) ? 1u : 0u;
                if (track_margin) local_min_m = fabsf(l_halt);
            }
        }
        if (track_margin && lane == 0) {
            // Non-negative finite IEEE-754 floats preserve order as unsigned int
            atomicMin(S.min_margin_u, __float_as_uint(local_min_m));
        }
    }
    grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);
}

// =========================================================================
// GPU-Side RV32I Pre-Decoder & Little-Endian RAM Helpers (for Burst VM)
// =========================================================================

// Returns: 0 = valid RV32I (or ecall/ebreak), 1 = RV32M (MDU), 2 = invalid/unsupported
__device__ __forceinline__ int gpu_classify_inst(unsigned int inst) {
    unsigned int op = inst & 0x7Fu;
    unsigned int f3 = (inst >> 12) & 0x07u;
    unsigned int f7 = (inst >> 25) & 0x7Fu;
    switch (op) {
        case 0x37u: // LUI
        case 0x17u: // AUIPC
        case 0x6Fu: // JAL
            return 0;
        case 0x67u: // JALR
            return (f3 == 0u) ? 0 : 2;
        case 0x63u: // BRANCH
            return (f3 == 2u || f3 == 3u) ? 2 : 0;
        case 0x03u: // LOAD
            return (f3 <= 2u || f3 == 4u || f3 == 5u) ? 0 : 2;
        case 0x23u: // STORE
            return (f3 <= 2u) ? 0 : 2;
        case 0x13u: // OP-IMM
            if (f3 == 1u) return (f7 == 0x00u) ? 0 : 2;
            if (f3 == 5u) return (f7 == 0x00u || f7 == 0x20u) ? 0 : 2;
            return 0;
        case 0x33u: // OP / RV32M
            if (f7 == 0x01u) return 1;
            if (f3 == 0u || f3 == 5u) return (f7 == 0x00u || f7 == 0x20u) ? 0 : 2;
            return (f7 == 0x00u) ? 0 : 2;
        case 0x0Fu: // FENCE / FENCE.I
            return (f3 == 0u || f3 == 1u) ? 0 : 2;
        case 0x73u: // SYSTEM (ECALL / EBREAK only)
            return (inst == 0x00000073u || inst == 0x00100073u) ? 0 : 2;
        default:
            return 2;
    }
}

__device__ __forceinline__ unsigned int ram_read_u32_le(const unsigned char* ram, unsigned int addr) {
    return (unsigned int)ram[addr]
         | ((unsigned int)ram[addr + 1] << 8)
         | ((unsigned int)ram[addr + 2] << 16)
         | ((unsigned int)ram[addr + 3] << 24);
}

__device__ __forceinline__ unsigned int ram_read_u16_le(const unsigned char* ram, unsigned int addr) {
    return (unsigned int)ram[addr] | ((unsigned int)ram[addr + 1] << 8);
}

__device__ __forceinline__ void ram_write_u32_le(unsigned char* ram, unsigned int addr, unsigned int val) {
    ram[addr]     = (unsigned char)(val & 0xFFu);
    ram[addr + 1] = (unsigned char)((val >> 8) & 0xFFu);
    ram[addr + 2] = (unsigned char)((val >> 16) & 0xFFu);
    ram[addr + 3] = (unsigned char)((val >> 24) & 0xFFu);
}

__device__ __forceinline__ void ram_write_u16_le(unsigned char* ram, unsigned int addr, unsigned int val) {
    ram[addr]     = (unsigned char)(val & 0xFFu);
    ram[addr + 1] = (unsigned char)((val >> 8) & 0xFFu);
}

__device__ __forceinline__ void ballot_readout(
    CpuScratchV2& S,
    int lane,
    unsigned int alu_out[4],
    unsigned int mem_wdata[4],
    unsigned int commit[4],
    unsigned int rd_we[4],
    unsigned int mem_op[4],
    unsigned int& next_pc,
    unsigned int& halt
) {
    #pragma unroll
    for (int w_lane = 0; w_lane < 4; ++w_lane) {
        unsigned int f = S.out_bit_flags[w_lane * 32 + lane];
        unsigned int alu = __ballot_sync(0xFFFFFFFFu, (f & 1u) != 0u);
        unsigned int mw  = __ballot_sync(0xFFFFFFFFu, (f & 2u) != 0u);
        alu_out[w_lane] = alu;
        mem_wdata[w_lane] = mw;
        commit[w_lane] = S.out_ctrl[w_lane];
        rd_we[w_lane] = S.out_ctrl[4 + w_lane];
        mem_op[w_lane] = S.out_ctrl[8 + w_lane];
    }
    unsigned int pc_b = S.out_pc_bits[lane];
    next_pc = __ballot_sync(0xFFFFFFFFu, pc_b != 0u);
    halt = S.out_ctrl[12];
}

// =========================================================================
// Kernel Entry 1: Single-Window Persistent Kernel (drop-in A/B vs cpu_w4.cu)
// =========================================================================

#if OPT_LAUNCH_BOUNDS == 5
#define LB_ATTR __launch_bounds__(128, 5)
#elif OPT_LAUNCH_BOUNDS == 4
#define LB_ATTR __launch_bounds__(128, 4)
#else
#define LB_ATTR
#endif

extern "C" __global__ LB_ATTR void cpu_w4_v2_single_exec(
    CpuWeights W,
    CpuScratchV2 S,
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

    __shared__ __align__(16) CpuSharedMemV2 smem;

    run_one_window(
        W, S, smem, local_gen, total_blocks,
        bid, tid, warp, lane, wid, n_warps, gid, tid_m, wm, wn,
        inp.pc_base, inp.insts, inp.rs1_vals, inp.rs2_vals, false
    );

    if (bid == 0 && warp == 0) {
        unsigned int alu_out[4], mem_wdata[4], commit[4], rd_we[4], mem_op[4], next_pc, halt;
        ballot_readout(S, lane, alu_out, mem_wdata, commit, rd_we, mem_op, next_pc, halt);
        if (lane == 0) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                out_host_mapped->alu_out[i] = alu_out[i];
                out_host_mapped->mem_wdata[i] = mem_wdata[i];
                out_host_mapped->commit[i] = commit[i];
                out_host_mapped->rd_we[i] = rd_we[i];
                out_host_mapped->mem_op[i] = mem_op[i];
            }
            out_host_mapped->next_pc = next_pc;
            out_host_mapped->halt = halt;
            out_host_mapped->min_margin_bits = 0x7F7FFFFFu;
        }
    }
}

// Entry 1b: Mapped-host-input single-window kernel (for zero-recapture CUDA Graph replay)
extern "C" __global__ LB_ATTR void cpu_w4_v2_single_buf_exec(
    CpuWeights W,
    CpuScratchV2 S,
    int total_blocks,
    const CpuWindowInput* inp_mapped,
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

    __shared__ __align__(16) CpuSharedMemV2 smem;

    unsigned int pc_base = inp_mapped->pc_base;
    unsigned int insts[4], rs1_vals[4], rs2_vals[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        insts[i] = inp_mapped->insts[i];
        rs1_vals[i] = inp_mapped->rs1_vals[i];
        rs2_vals[i] = inp_mapped->rs2_vals[i];
    }

    run_one_window(
        W, S, smem, local_gen, total_blocks,
        bid, tid, warp, lane, wid, n_warps, gid, tid_m, wm, wn,
        pc_base, insts, rs1_vals, rs2_vals, false
    );

    if (bid == 0 && warp == 0) {
        unsigned int alu_out[4], mem_wdata[4], commit[4], rd_we[4], mem_op[4], next_pc, halt;
        ballot_readout(S, lane, alu_out, mem_wdata, commit, rd_we, mem_op, next_pc, halt);
        if (lane == 0) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                out_host_mapped->alu_out[i] = alu_out[i];
                out_host_mapped->mem_wdata[i] = mem_wdata[i];
                out_host_mapped->commit[i] = commit[i];
                out_host_mapped->rd_we[i] = rd_we[i];
                out_host_mapped->mem_op[i] = mem_op[i];
            }
            out_host_mapped->next_pc = next_pc;
            out_host_mapped->halt = halt;
            out_host_mapped->min_margin_bits = 0x7F7FFFFFu;
        }
    }
}

// =========================================================================
// Kernel Entry 2: GPU-Resident Multi-Window Chained Burst Kernel!
// =========================================================================

extern "C" __global__ LB_ATTR void cpu_w4_gpuvm_burst_exec(
    CpuWeights W,
    CpuScratchV2 S,
    int total_blocks,
    GpuVmState* vm_state,
    unsigned char* ram,
    unsigned int ram_size,
    int max_windows,
    int record_trace,
    int track_margin,
    WindowTrace* trace_buf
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

    __shared__ __align__(16) CpuSharedMemV2 smem;

    if (bid == 0 && warp == 0 && lane == 0) {
        vm_state->stop_reason = STOP_BUDGET;
        vm_state->windows_in_burst = 0u;
        vm_state->bad_addr = 0u;
        vm_state->bad_inst = 0u;
        vm_state->mdu_fence_lane = 4u;
    }

    for (int w = 0; w < max_windows; ++w) {
        // --- Pre-window fetch & trap/MDU decode on (bid=0, warp=0, lane=0) ---
        if (bid == 0 && warp == 0 && lane == 0) {
            unsigned int stop = 0u;
            unsigned int pc_base = vm_state->pc;
            unsigned int insts[4] = {0x00000013u, 0x00000013u, 0x00000013u, 0x00000013u};
            unsigned int rs1_vals[4] = {0u, 0u, 0u, 0u};
            unsigned int rs2_vals[4] = {0u, 0u, 0u, 0u};
            unsigned int fence_lane = 4u;

            if (vm_state->halted) {
                vm_state->stop_reason = STOP_HALT;
                stop = 1u;
            } else if ((pc_base & 3u) != 0u) {
                vm_state->stop_reason = STOP_MISALIGNED;
                vm_state->bad_addr = pc_base;
                stop = 1u;
            } else if (pc_base > ram_size - 4u) {
                vm_state->stop_reason = STOP_MMIO_OR_OOB;
                vm_state->bad_addr = pc_base;
                stop = 1u;
            } else {
                insts[0] = ram_read_u32_le(ram, pc_base);
                for (int j = 1; j < 4; ++j) {
                    unsigned int pc_j = pc_base + (unsigned int)(j * 4);
                    if (pc_j >= pc_base && pc_j <= ram_size - 4u) {
                        insts[j] = ram_read_u32_le(ram, pc_j);
                    }
                }
                int cls0 = gpu_classify_inst(insts[0]);
                if (cls0 == 1) {
                    vm_state->stop_reason = STOP_MDU;
                    vm_state->bad_inst = insts[0];
                    stop = 1u;
                } else if (cls0 == 2) {
                    vm_state->stop_reason = STOP_INVALID;
                    vm_state->bad_inst = insts[0];
                    stop = 1u;
                } else {
                    for (int j = 1; j < 4; ++j) {
                        int cls = gpu_classify_inst(insts[j]);
                        if (cls == 1) {
                            fence_lane = (unsigned int)j;
                            break;
                        }
                        if (cls == 2) {
                            vm_state->stop_reason = STOP_INVALID;
                            vm_state->bad_inst = insts[j];
                            stop = 1u;
                            break;
                        }
                    }
                }
                if (!stop) {
                    for (int j = 0; j < 4; ++j) {
                        if ((unsigned int)j >= fence_lane) {
                            insts[j] = 0x00000013u; // NOP mask matching Soc::run_window_loop_with_mdu
                            rs1_vals[j] = 0u;
                            rs2_vals[j] = 0u;
                        } else {
                            unsigned int r1 = (insts[j] >> 15) & 0x1Fu;
                            unsigned int r2 = (insts[j] >> 20) & 0x1Fu;
                            rs1_vals[j] = (r1 == 0u) ? 0u : vm_state->regs[r1];
                            rs2_vals[j] = (r2 == 0u) ? 0u : vm_state->regs[r2];
                        }
                    }
                }
            }
            *S.vm_stop_flag = stop;
            if (!stop) {
                S.vm_inp_buf[0] = pc_base;
                for (int j = 0; j < 4; ++j) {
                    S.vm_inp_buf[1 + j] = insts[j];
                    S.vm_inp_buf[5 + j] = rs1_vals[j];
                    S.vm_inp_buf[9 + j] = rs2_vals[j];
                }
                S.vm_inp_buf[13] = fence_lane;
            }
        }
        grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

        if (*S.vm_stop_flag != 0u) {
            break;
        }

        // All blocks read the fetched window input from L2-resident S.vm_inp_buf
        unsigned int pc_base = S.vm_inp_buf[0];
        unsigned int insts[4], rs1_vals[4], rs2_vals[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            insts[j] = S.vm_inp_buf[1 + j];
            rs1_vals[j] = S.vm_inp_buf[5 + j];
            rs2_vals[j] = S.vm_inp_buf[9 + j];
        }
        unsigned int fence_lane = S.vm_inp_buf[13];

        // --- Execute neural W=4 superscalar window ---
        run_one_window(
            W, S, smem, local_gen, total_blocks,
            bid, tid, warp, lane, wid, n_warps, gid, tid_m, wm, wn,
            pc_base, insts, rs1_vals, rs2_vals, (track_margin != 0)
        );

        // --- Post-window atomic validation + commit on (bid=0, warp=0) ---
        if (bid == 0 && warp == 0) {
            unsigned int alu_out[4], mem_wdata[4], commit[4], rd_we[4], mem_op[4], next_pc, halt;
            ballot_readout(S, lane, alu_out, mem_wdata, commit, rd_we, mem_op, next_pc, halt);

            if (lane == 0) {
                unsigned int win_margin = track_margin ? *S.min_margin_u : 0x7F7FFFFFu;
                unsigned int stop = 0u;
                unsigned int stop_code = STOP_BUDGET;

                // 1. Validate commit contiguity
                bool seen_false = false;
                for (int j = 0; j < 4; ++j) {
                    if (!commit[j]) seen_false = true;
                    else if (seen_false) { stop = 1u; stop_code = STOP_BAD_COMMIT; }
                }
                if (!stop && !commit[0] && !halt) {
                    stop = 1u;
                    stop_code = STOP_BAD_COMMIT;
                }

                // Effective retirement prefix (truncate before fence_lane just like SoC)
                unsigned int eff_commit[4] = {commit[0], commit[1], commit[2], commit[3]};
                unsigned int eff_rd_we[4]  = {rd_we[0], rd_we[1], rd_we[2], rd_we[3]};
                unsigned int eff_mem_op[4] = {mem_op[0], mem_op[1], mem_op[2], mem_op[3]};
                unsigned int eff_next_pc   = next_pc;
                unsigned int eff_halt      = halt;
                if (fence_lane < 4u && eff_commit[fence_lane]) {
                    for (unsigned int j = fence_lane; j < 4u; ++j) {
                        eff_commit[j] = 0u;
                        eff_rd_we[j] = 0u;
                        eff_mem_op[j] = 0u;
                    }
                    eff_halt = 0u;
                    eff_next_pc = pc_base + fence_lane * 4u;
                }

                // 2. Pre-validate ALL committed lane PCs and memory accesses BEFORE mutating state!
                if (!stop) {
                    for (int j = 0; j < 4; ++j) {
                        if (!eff_commit[j]) break;
                        unsigned int pc_j = pc_base + (unsigned int)(j * 4);
                        if (pc_j < pc_base || pc_j > ram_size - 4u) {
                            stop = 1u; stop_code = STOP_MMIO_OR_OOB; vm_state->bad_addr = pc_j; break;
                        }
                        unsigned int mop = eff_mem_op[j];
                        if (mop != 0u) {
                            unsigned int addr = alu_out[j];
                            unsigned int width = (mop == 1u || mop == 4u || mop == 6u) ? 1u
                                               : (mop == 2u || mop == 5u || mop == 7u) ? 2u : 4u;
                            if (addr >= ram_size || addr > ram_size - width) {
                                stop = 1u; stop_code = STOP_MMIO_OR_OOB; vm_state->bad_addr = addr; break;
                            }
                            if ((width == 2u && (addr & 1u) != 0u) || (width == 4u && (addr & 3u) != 0u)) {
                                stop = 1u; stop_code = STOP_MISALIGNED; vm_state->bad_addr = addr; break;
                            }
                        }
                        if (eff_halt && (insts[j] == 0x00000073u || insts[j] == 0x00100073u)) {
                            break;
                        }
                    }
                }

                if (stop) {
                    vm_state->stop_reason = stop_code;
                    *S.vm_stop_flag = 1u;
                } else {
                    // 3. Atomic in-order commit into GPU-resident regs + RAM
                    unsigned int retired = 0u;
                    unsigned int last_pc = pc_base;
                    unsigned int mem_rdata = 0u;
                    unsigned int load_lane = 4u;

                    for (int j = 0; j < 4; ++j) {
                        if (!eff_commit[j]) break;
                        unsigned int pc_j = pc_base + (unsigned int)(j * 4);
                        retired += 1u;
                        last_pc = pc_j;
                        unsigned int val = alu_out[j];
                        unsigned int mop = eff_mem_op[j];
                        unsigned int addr = alu_out[j];

                        if (mop == 1u) { // Lb
                            val = (unsigned int)(int)(signed char)ram[addr];
                            mem_rdata = val; load_lane = (unsigned int)j;
                        } else if (mop == 4u) { // Lbu
                            val = (unsigned int)ram[addr];
                            mem_rdata = val; load_lane = (unsigned int)j;
                        } else if (mop == 2u) { // Lh
                            val = (unsigned int)(int)(short)ram_read_u16_le(ram, addr);
                            mem_rdata = val; load_lane = (unsigned int)j;
                        } else if (mop == 5u) { // Lhu
                            val = ram_read_u16_le(ram, addr);
                            mem_rdata = val; load_lane = (unsigned int)j;
                        } else if (mop == 3u) { // Lw
                            val = ram_read_u32_le(ram, addr);
                            mem_rdata = val; load_lane = (unsigned int)j;
                        } else if (mop == 6u) { // Sb
                            ram[addr] = (unsigned char)(mem_wdata[j] & 0xFFu);
                        } else if (mop == 7u) { // Sh
                            ram_write_u16_le(ram, addr, mem_wdata[j]);
                        } else if (mop == 8u) { // Sw
                            ram_write_u32_le(ram, addr, mem_wdata[j]);
                        }

                        unsigned int rd = (insts[j] >> 7) & 0x1Fu;
                        if (eff_rd_we[j] && rd != 0u) {
                            vm_state->regs[rd] = val;
                        }
                        vm_state->regs[0] = 0u;

                        if (eff_halt && (insts[j] == 0x00000073u || insts[j] == 0x00100073u)) {
                            break;
                        }
                    }

                    if (eff_halt) {
                        vm_state->halted = 1u;
                        vm_state->pc = last_pc;
                        vm_state->stop_reason = STOP_HALT;
                        *S.vm_stop_flag = 1u;
                    } else {
                        vm_state->pc = eff_next_pc;
                        *S.vm_stop_flag = 0u;
                    }

                    vm_state->retired_insts += (unsigned long long)retired;
                    vm_state->total_windows += 1ULL;
                    vm_state->windows_in_burst += 1u;
                    if (track_margin && win_margin < vm_state->min_margin_bits) {
                        vm_state->min_margin_bits = win_margin;
                    }

                    // 4. Optional full Shadow trace record (raw neural predictions before fence truncation!)
                    if (record_trace) {
                        WindowTrace tr;
                        tr.pc_base = pc_base;
                        unsigned int cm = 0u, rw = 0u, mo = 0u;
                        for (int j = 0; j < 4; ++j) {
                            tr.insts[j] = insts[j];
                            tr.rs1_vals[j] = rs1_vals[j];
                            tr.rs2_vals[j] = rs2_vals[j];
                            tr.alu_out[j] = alu_out[j];
                            tr.mem_wdata[j] = mem_wdata[j];
                            if (commit[j]) cm |= (1u << j);
                            if (rd_we[j])  rw |= (1u << j);
                            mo |= (mem_op[j] & 0xFu) << (j * 4);
                        }
                        tr.next_pc = next_pc;
                        tr.packed_ctrl = cm
                                       | (rw << 4)
                                       | (mo << 8)
                                       | ((halt ? 1u : 0u) << 24)
                                       | ((fence_lane & 0x7u) << 25)
                                       | ((load_lane & 0x7u) << 28);
                        tr.mem_rdata = mem_rdata;
                        tr.win_margin_bits = win_margin;
                        tr.retired_in_win = retired;
                        tr._pad0 = 0u;
                        tr._pad1 = 0u;
                        trace_buf[w] = tr;
                    }
                }
            }
        }
        grid_sync(S.bar_count, S.bar_gen, &local_gen, total_blocks);

        if (*S.vm_stop_flag != 0u) {
            break;
        }
    }
}
