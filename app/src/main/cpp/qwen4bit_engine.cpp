#include <jni.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <atomic>
#include <vector>
#include <string>
#include <sstream>
#include <algorithm>
#include <functional>
#include <android/log.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
#ifndef HWCAP_FPHP
#define HWCAP_FPHP (1 << 9)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1 << 13)
#endif
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

namespace {

static constexpr int QK = 32;

// Portable software FP16 -> FP32 fallback
static inline float fp16_to_fp32_sw(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static inline uint16_t fp32_to_fp16_sw(float val) {
    uint32_t x;
    memcpy(&x, &val, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

#if defined(__aarch64__)
__attribute__((target("fp16")))
static inline float fp16_to_fp32_hw(uint16_t h) {
    __fp16 f16;
    memcpy(&f16, &h, sizeof(f16));
    return (float)f16;
}
#endif

#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[QK / 2]; // 16 bytes = 32 packed 4-bit weights
};

struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[QK];      // 32 int8 weights/activations
};
#pragma pack(pop)

static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

struct HardwareCaps {
    bool hasNeon = false;
    bool hasDotProd = false;
    bool hasI8mm = false;
    bool hasFp16 = false;
    bool hasAvx2 = false;
    bool hasFma = false;
    std::string arch = "unknown";
    std::string activeKernel = "Portable C++17";
};

static HardwareCaps detectCaps() {
    HardwareCaps c;
#if defined(__aarch64__)
    c.arch = "arm64-v8a";
    c.hasNeon = true;
    unsigned long hwcap = getauxval(AT_HWCAP);
    unsigned long hwcap2 = getauxval(AT_HWCAP2);
    c.hasDotProd = (hwcap & HWCAP_ASIMDDP) != 0;
    c.hasFp16 = (hwcap & HWCAP_FPHP) != 0;
    c.hasI8mm = (hwcap2 & HWCAP2_I8MM) != 0;
    if (c.hasI8mm && c.hasDotProd) {
        c.activeKernel = "ARM64 I8MM (SMMLA) + SDOT + 4x8 Tile + Pool";
    } else if (c.hasDotProd) {
        c.activeKernel = "ARM64 SDOT (4-Row) + FP16 + 4x8 Tile + Pool";
    } else {
        c.activeKernel = "ARM64 NEON (4-Row) + Persistent Pool";
    }
#elif defined(__arm__)
    c.arch = "armeabi-v7a";
    c.activeKernel = "ARM32 Persistent Pool";
#elif defined(__x86_64__)
    c.arch = "x86_64";
    __builtin_cpu_init();
    c.hasAvx2 = __builtin_cpu_supports("avx2");
    c.hasFma = __builtin_cpu_supports("fma");
    if (c.hasAvx2 && c.hasFma) {
        c.activeKernel = "x86-64 AVX2 + FMA (4-Row + 4x8 Tile + Pool)";
    } else {
        c.activeKernel = "x86-64 SSE2 + Persistent Pool";
    }
#elif defined(__i386__)
    c.arch = "x86";
    c.activeKernel = "x86 Persistent Pool";
#endif
    return c;
}

static inline double nowMs() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

// ============================================================================
// Big-Core Discovery & Pinning (Pin worker 0..N-1 to highest-clock cores first)
// ============================================================================
static std::vector<int> getSortedCpuIdsByFreq() {
    struct CoreInfo { int id; int freq; };
    std::vector<CoreInfo> cores;
    for (int i = 0; i < 16; ++i) {
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        FILE* f = fopen(path, "r");
        if (!f) continue;
        int freq = 0;
        if (fscanf(f, "%d", &freq) == 1 && freq > 0) {
            cores.push_back({i, freq});
        }
        fclose(f);
    }
    std::sort(cores.begin(), cores.end(), [](const CoreInfo& a, const CoreInfo& b) {
        return a.freq > b.freq;
    });
    std::vector<int> ids;
    for (const auto& c : cores) ids.push_back(c.id);
    return ids;
}

static void pinCurrentThreadToCpu(int cpuId) {
#if defined(__linux__) || defined(__ANDROID__)
    if (cpuId < 0 || cpuId >= CPU_SETSIZE) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpuId, &set);
    sched_setaffinity(0, sizeof(set), &set);
#endif
}

// ============================================================================
// Persistent Lock-Free Spin-Wait Worker Pool (ZERO pthread_create per token!)
// ============================================================================
class PersistentWorkerPool {
public:
    using TaskFn = void (*)(int tid, int numThreads, void* ctx);

    void dispatch(int numThreads, TaskFn fn, void* ctx) {
        int safeN = std::max(1, std::min(16, numThreads));
        if (safeN == 1) {
            fn(0, 1, ctx);
            return;
        }
        ensureWorkers(safeN - 1);

        currentFn = fn;
        currentCtx = ctx;
        activeThreads = safeN;
        pendingWorkers.store(safeN - 1, std::memory_order_release);
        generation.fetch_add(1, std::memory_order_release);

        // Main calling thread runs tid=0 pinned to fastest big core
        if (!sortedCpus.empty()) {
            pinCurrentThreadToCpu(sortedCpus[0]);
        }
        fn(0, safeN, ctx);

        // Spin-wait with polite yield for workers 1..safeN-1
        int spin = 0;
        while (pendingWorkers.load(std::memory_order_acquire) > 0) {
            if (++spin < 2048) {
#if defined(__aarch64__)
                asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
                _mm_pause();
#endif
            } else {
                sched_yield();
            }
        }
    }

private:
    struct WorkerSlot {
        PersistentWorkerPool* pool;
        int tid;
        int targetCpu;
    };

    std::vector<pthread_t> threads;
    std::vector<WorkerSlot> slots;
    std::vector<int> sortedCpus;
    std::atomic<uint64_t> generation{0};
    std::atomic<int> pendingWorkers{0};
    std::atomic<bool> stopFlag{false};
    TaskFn currentFn = nullptr;
    void* currentCtx = nullptr;
    int activeThreads = 1;

    void ensureWorkers(int neededWorkers) {
        if ((int)threads.size() >= neededWorkers) return;
        if (sortedCpus.empty()) {
            sortedCpus = getSortedCpuIdsByFreq();
        }
        int cur = (int)threads.size();
        slots.reserve(16);
        for (int i = cur; i < neededWorkers; ++i) {
            int tid = i + 1;
            int cpu = (tid < (int)sortedCpus.size()) ? sortedCpus[tid] : -1;
            slots.push_back({this, tid, cpu});
            pthread_t pt;
            pthread_create(&pt, nullptr, workerLoop, &slots.back());
            threads.push_back(pt);
        }
    }

    static void* workerLoop(void* arg) {
        auto* slot = static_cast<WorkerSlot*>(arg);
        auto* pool = slot->pool;
        if (slot->targetCpu >= 0) {
            pinCurrentThreadToCpu(slot->targetCpu);
        }
        uint64_t seenGen = pool->generation.load(std::memory_order_acquire);
        while (!pool->stopFlag.load(std::memory_order_relaxed)) {
            uint64_t g = pool->generation.load(std::memory_order_acquire);
            if (g != seenGen) {
                seenGen = g;
                if (slot->tid < pool->activeThreads) {
                    pool->currentFn(slot->tid, pool->activeThreads, pool->currentCtx);
                    pool->pendingWorkers.fetch_sub(1, std::memory_order_release);
                }
            } else {
                struct timespec ts = {0, 25000}; // 25us sleep when completely idle between benchmarks
                nanosleep(&ts, nullptr);
            }
        }
        return nullptr;
    }
};

static PersistentWorkerPool gPool;

// ============================================================================
// Single 64-byte Aligned Contiguous Weight Arena
// ============================================================================
struct AlignedArena {
    uint8_t* ptr = nullptr;
    size_t sizeBytes = 0;

    bool ensure(size_t requestedBytes) {
        if (ptr != nullptr && sizeBytes == requestedBytes) return true;
        release();
        void* mem = nullptr;
        if (posix_memalign(&mem, 64, requestedBytes) != 0 || mem == nullptr) return false;
        ptr = static_cast<uint8_t*>(mem);
        sizeBytes = requestedBytes;

        uint32_t state = 0x51A7BEEFu;
        uint32_t* words = reinterpret_cast<uint32_t*>(ptr);
        size_t numWords = requestedBytes / 4;
        for (size_t i = 0; i < numWords; ++i) {
            state ^= state << 13; state ^= state >> 17; state ^= state << 5;
            words[i] = state;
        }
        size_t numQ4Blocks = requestedBytes / sizeof(BlockQ4_0);
        BlockQ4_0* q4 = reinterpret_cast<BlockQ4_0*>(ptr);
        for (size_t b = 0; b < numQ4Blocks; ++b) {
            q4[b].d = 0x2E66u;
        }
        return true;
    }

    void release() {
        if (ptr != nullptr) {
            free(ptr);
            ptr = nullptr;
            sizeBytes = 0;
        }
    }
};

static AlignedArena gArena;

// ============================================================================
// ULTRA-ACCELERATED ARM64 I8MM (SMMLA) + SDOT + 4-ROW / 4x8 KERNELS
// ============================================================================

#if defined(__aarch64__)

// 4-Row Unrolled ARM64 SDOT + Hardware FP16 Decode GEMV:
// Loads Q8_0 activations ONCE and computes 4 output rows simultaneously!
__attribute__((target("dotprod,fp16")))
static void dot4rows_q4_0_q8_0_sdot_fp16(
    const BlockQ4_0* __restrict w0,
    const BlockQ4_0* __restrict w1,
    const BlockQ4_0* __restrict w2,
    const BlockQ4_0* __restrict w3,
    const BlockQ8_0* __restrict x,
    int nb,
    float* __restrict out4,
    bool usePrefetch) {

    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t s8b = vdupq_n_s8(8);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);

    for (int i = 0; i < nb; ++i) {
        if (usePrefetch && i + 6 < nb) {
            __builtin_prefetch(&w0[i + 6], 0, 0);
            __builtin_prefetch(&w1[i + 6], 0, 0);
            __builtin_prefetch(&w2[i + 6], 0, 0);
            __builtin_prefetch(&w3[i + 6], 0, 0);
        }
        // Single load of activation block reused across 4 rows!
        int8x16_t x_lo = vld1q_s8(x[i].qs);
        int8x16_t x_hi = vld1q_s8(x[i].qs + 16);
        float xd = fp16_to_fp32_hw(x[i].d);

        // Row 0
        uint8x16_t q0 = vld1q_u8(w0[i].qs);
        int32x4_t d0 = vdotq_s32(
            vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4b)), s8b), x_lo),
            vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), s8b), x_hi);
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(d0), fp16_to_fp32_hw(w0[i].d) * xd);

        // Row 1
        uint8x16_t q1 = vld1q_u8(w1[i].qs);
        int32x4_t d1 = vdotq_s32(
            vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m4b)), s8b), x_lo),
            vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), s8b), x_hi);
        acc1 = vmlaq_n_f32(acc1, vcvtq_f32_s32(d1), fp16_to_fp32_hw(w1[i].d) * xd);

        // Row 2
        uint8x16_t q2 = vld1q_u8(w2[i].qs);
        int32x4_t d2 = vdotq_s32(
            vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q2, m4b)), s8b), x_lo),
            vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), s8b), x_hi);
        acc2 = vmlaq_n_f32(acc2, vcvtq_f32_s32(d2), fp16_to_fp32_hw(w2[i].d) * xd);

        // Row 3
        uint8x16_t q3 = vld1q_u8(w3[i].qs);
        int32x4_t d3 = vdotq_s32(
            vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3, m4b)), s8b), x_lo),
            vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), s8b), x_hi);
        acc3 = vmlaq_n_f32(acc3, vcvtq_f32_s32(d3), fp16_to_fp32_hw(w3[i].d) * xd);
    }

    out4[0] = vaddvq_f32(acc0);
    out4[1] = vaddvq_f32(acc1);
    out4[2] = vaddvq_f32(acc2);
    out4[3] = vaddvq_f32(acc3);
}

// TRUE ARM64 I8MM (SMMLA: 2x8x2 matrix-multiply instruction!) 4x8 Prefill Micro-Kernel:
// Computes 4 weight rows x 8 prompt tokens simultaneously using vmmlaq_s32 (64 OPS/instruction!)
__attribute__((target("i8mm,dotprod,fp16")))
static void prefill_4x8_q4_0_i8mm(
    const BlockQ4_0* __restrict w0,
    const BlockQ4_0* __restrict w1,
    const BlockQ4_0* __restrict w2,
    const BlockQ4_0* __restrict w3,
    const BlockQ8_0* __restrict xBase,
    int nb,
    int xStrideBlocks,
    float* __restrict out32,
    bool usePrefetch) {

    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t s8b = vdupq_n_s8(8);

    // 4 rows x 8 tokens = 32 FP32 accumulators in registers
    float32x4_t accR01[4]; // pair (row0, row1) x 4 token-pairs (01, 23, 45, 67)
    float32x4_t accR23[4]; // pair (row2, row3) x 4 token-pairs (01, 23, 45, 67)
    for (int tp = 0; tp < 4; ++tp) {
        accR01[tp] = vdupq_n_f32(0.0f);
        accR23[tp] = vdupq_n_f32(0.0f);
    }

    for (int i = 0; i < nb; ++i) {
        if (usePrefetch && i + 4 < nb) {
            __builtin_prefetch(&w0[i + 4], 0, 0);
            __builtin_prefetch(&w1[i + 4], 0, 0);
            __builtin_prefetch(&w2[i + 4], 0, 0);
            __builtin_prefetch(&w3[i + 4], 0, 0);
        }

        // Unpack 4 rows of 32 weights ONCE
        uint8x16_t q0 = vld1q_u8(w0[i].qs);
        uint8x16_t q1 = vld1q_u8(w1[i].qs);
        uint8x16_t q2 = vld1q_u8(w2[i].qs);
        uint8x16_t q3 = vld1q_u8(w3[i].qs);

        int8x16_t w0_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4b)), s8b);
        int8x16_t w0_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), s8b);
        int8x16_t w1_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m4b)), s8b);
        int8x16_t w1_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), s8b);
        int8x16_t w2_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q2, m4b)), s8b);
        int8x16_t w2_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), s8b);
        int8x16_t w3_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3, m4b)), s8b);
        int8x16_t w3_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), s8b);

        // Pack 2x8 tiles for SMMLA: 4 chunks of 8 elements cover all 32 weights
        int8x16_t a01_0 = vcombine_s8(vget_low_s8(w0_lo), vget_low_s8(w1_lo));
        int8x16_t a01_1 = vcombine_s8(vget_high_s8(w0_lo), vget_high_s8(w1_lo));
        int8x16_t a01_2 = vcombine_s8(vget_low_s8(w0_hi), vget_low_s8(w1_hi));
        int8x16_t a01_3 = vcombine_s8(vget_high_s8(w0_hi), vget_high_s8(w1_hi));

        int8x16_t a23_0 = vcombine_s8(vget_low_s8(w2_lo), vget_low_s8(w3_lo));
        int8x16_t a23_1 = vcombine_s8(vget_high_s8(w2_lo), vget_high_s8(w3_lo));
        int8x16_t a23_2 = vcombine_s8(vget_low_s8(w2_hi), vget_low_s8(w3_hi));
        int8x16_t a23_3 = vcombine_s8(vget_high_s8(w2_hi), vget_high_s8(w3_hi));

        float wd0 = fp16_to_fp32_hw(w0[i].d);
        float wd1 = fp16_to_fp32_hw(w1[i].d);
        float wd2 = fp16_to_fp32_hw(w2[i].d);
        float wd3 = fp16_to_fp32_hw(w3[i].d);

        for (int tp = 0; tp < 4; ++tp) {
            const BlockQ8_0& xa = xBase[(tp * 2) * xStrideBlocks + i];
            const BlockQ8_0& xb = xBase[(tp * 2 + 1) * xStrideBlocks + i];
            int8x16_t xa_lo = vld1q_s8(xa.qs);
            int8x16_t xa_hi = vld1q_s8(xa.qs + 16);
            int8x16_t xb_lo = vld1q_s8(xb.qs);
            int8x16_t xb_hi = vld1q_s8(xb.qs + 16);

            int8x16_t b0 = vcombine_s8(vget_low_s8(xa_lo), vget_low_s8(xb_lo));
            int8x16_t b1 = vcombine_s8(vget_high_s8(xa_lo), vget_high_s8(xb_lo));
            int8x16_t b2 = vcombine_s8(vget_low_s8(xa_hi), vget_low_s8(xb_hi));
            int8x16_t b3 = vcombine_s8(vget_high_s8(xa_hi), vget_high_s8(xb_hi));

            int32x4_t m01 = vdupq_n_s32(0);
            m01 = vmmlaq_s32(m01, a01_0, b0);
            m01 = vmmlaq_s32(m01, a01_1, b1);
            m01 = vmmlaq_s32(m01, a01_2, b2);
            m01 = vmmlaq_s32(m01, a01_3, b3);

            int32x4_t m23 = vdupq_n_s32(0);
            m23 = vmmlaq_s32(m23, a23_0, b0);
            m23 = vmmlaq_s32(m23, a23_1, b1);
            m23 = vmmlaq_s32(m23, a23_2, b2);
            m23 = vmmlaq_s32(m23, a23_3, b3);

            float xdA = fp16_to_fp32_hw(xa.d);
            float xdB = fp16_to_fp32_hw(xb.d);
            float s01Arr[4] = { wd0 * xdA, wd0 * xdB, wd1 * xdA, wd1 * xdB };
            float s23Arr[4] = { wd2 * xdA, wd2 * xdB, wd3 * xdA, wd3 * xdB };

            accR01[tp] = vfmaq_f32(accR01[tp], vcvtq_f32_s32(m01), vld1q_f32(s01Arr));
            accR23[tp] = vfmaq_f32(accR23[tp], vcvtq_f32_s32(m23), vld1q_f32(s23Arr));
        }
    }

    for (int tp = 0; tp < 4; ++tp) {
        vst1q_f32(out32 + tp * 4, accR01[tp]);
        vst1q_f32(out32 + 16 + tp * 4, accR23[tp]);
    }
}

// 4-Row x 8-Token ARM64 SDOT + FP16 Prefill GEMM (32x register reuse!)
__attribute__((target("dotprod,fp16")))
static void prefill_4x8_q4_0_sdot_fp16(
    const BlockQ4_0* __restrict w0,
    const BlockQ4_0* __restrict w1,
    const BlockQ4_0* __restrict w2,
    const BlockQ4_0* __restrict w3,
    const BlockQ8_0* __restrict xBase,
    int nb,
    int xStrideBlocks,
    float* __restrict out32,
    bool usePrefetch) {

    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t s8b = vdupq_n_s8(8);
    float acc[4][8] = {};

    for (int i = 0; i < nb; ++i) {
        if (usePrefetch && i + 4 < nb) {
            __builtin_prefetch(&w0[i + 4], 0, 0);
            __builtin_prefetch(&w1[i + 4], 0, 0);
            __builtin_prefetch(&w2[i + 4], 0, 0);
            __builtin_prefetch(&w3[i + 4], 0, 0);
        }
        uint8x16_t q0 = vld1q_u8(w0[i].qs);
        uint8x16_t q1 = vld1q_u8(w1[i].qs);
        uint8x16_t q2 = vld1q_u8(w2[i].qs);
        uint8x16_t q3 = vld1q_u8(w3[i].qs);

        int8x16_t wlo[4] = {
            vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4b)), s8b),
            vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m4b)), s8b),
            vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q2, m4b)), s8b),
            vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3, m4b)), s8b)
        };
        int8x16_t whi[4] = {
            vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), s8b),
            vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), s8b),
            vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), s8b),
            vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), s8b)
        };
        float wd[4] = {
            fp16_to_fp32_hw(w0[i].d), fp16_to_fp32_hw(w1[i].d),
            fp16_to_fp32_hw(w2[i].d), fp16_to_fp32_hw(w3[i].d)
        };

        for (int t = 0; t < 8; ++t) {
            const BlockQ8_0& xb = xBase[t * xStrideBlocks + i];
            int8x16_t x_lo = vld1q_s8(xb.qs);
            int8x16_t x_hi = vld1q_s8(xb.qs + 16);
            float xd = fp16_to_fp32_hw(xb.d);

            int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo[0], x_lo), whi[0], x_hi);
            int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo[1], x_lo), whi[1], x_hi);
            int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo[2], x_lo), whi[2], x_hi);
            int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo[3], x_lo), whi[3], x_hi);

            acc[0][t] += (float)vaddvq_s32(d0) * (wd[0] * xd);
            acc[1][t] += (float)vaddvq_s32(d1) * (wd[1] * xd);
            acc[2][t] += (float)vaddvq_s32(d2) * (wd[2] * xd);
            acc[3][t] += (float)vaddvq_s32(d3) * (wd[3] * xd);
        }
    }
    memcpy(out32, acc, sizeof(acc));
}

__attribute__((target("dotprod")))
static float dot_q4_0_q8_0_sdot(const BlockQ4_0* __restrict w, const BlockQ8_0* __restrict x, int nb, bool usePrefetch) {
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t s8b = vdupq_n_s8(8);
    float sum = 0.0f;
    for (int i = 0; i < nb; ++i) {
        if (usePrefetch && i + 6 < nb) __builtin_prefetch(&w[i + 6], 0, 0);
        uint8x16_t qw = vld1q_u8(w[i].qs);
        int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qw, m4b)), s8b);
        int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qw, 4)), s8b);
        int32x4_t acc = vdotq_s32(
            vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x[i].qs)),
            w_hi, vld1q_s8(x[i].qs + 16));
        sum += (float)vaddvq_s32(acc) * fp16_to_fp32_sw(w[i].d) * fp16_to_fp32_sw(x[i].d);
    }
    return sum;
}

static float dot_q4_0_q8_0_neon(const BlockQ4_0* __restrict w, const BlockQ8_0* __restrict x, int nb, bool usePrefetch) {
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const int8x16_t s8b = vdupq_n_s8(8);
    float sum = 0.0f;
    for (int i = 0; i < nb; ++i) {
        if (usePrefetch && i + 6 < nb) __builtin_prefetch(&w[i + 6], 0, 0);
        uint8x16_t qw = vld1q_u8(w[i].qs);
        int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qw, m4b)), s8b);
        int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qw, 4)), s8b);
        int8x16_t x_lo = vld1q_s8(x[i].qs);
        int8x16_t x_hi = vld1q_s8(x[i].qs + 16);
        int16x8_t p0 = vmull_s8(vget_low_s8(w_lo), vget_low_s8(x_lo));
        int16x8_t p1 = vmull_s8(vget_high_s8(w_lo), vget_high_s8(x_lo));
        int16x8_t p2 = vmull_s8(vget_low_s8(w_hi), vget_low_s8(x_hi));
        int16x8_t p3 = vmull_s8(vget_high_s8(w_hi), vget_high_s8(x_hi));
        int32x4_t s = vaddq_s32(vpaddlq_s16(vaddq_s16(p0, p1)), vpaddlq_s16(vaddq_s16(p2, p3)));
        sum += (float)vaddvq_s32(s) * fp16_to_fp32_sw(w[i].d) * fp16_to_fp32_sw(x[i].d);
    }
    return sum;
}

__attribute__((target("dotprod")))
static float dot_q8_0_q8_0_sdot(const BlockQ8_0* __restrict w, const BlockQ8_0* __restrict x, int nb, bool usePrefetch) {
    float sum = 0.0f;
    for (int i = 0; i < nb; ++i) {
        if (usePrefetch && i + 6 < nb) __builtin_prefetch(&w[i + 6], 0, 0);
        int32x4_t acc = vdotq_s32(
            vdotq_s32(vdupq_n_s32(0), vld1q_s8(w[i].qs), vld1q_s8(x[i].qs)),
            vld1q_s8(w[i].qs + 16), vld1q_s8(x[i].qs + 16));
        sum += (float)vaddvq_s32(acc) * fp16_to_fp32_sw(w[i].d) * fp16_to_fp32_sw(x[i].d);
    }
    return sum;
}
#endif // __aarch64__

#if defined(__x86_64__)
__attribute__((target("avx2,fma")))
static void dot4rows_q4_0_q8_0_avx2(
    const BlockQ4_0* __restrict w0,
    const BlockQ4_0* __restrict w1,
    const BlockQ4_0* __restrict w2,
    const BlockQ4_0* __restrict w3,
    const BlockQ8_0* __restrict x,
    int nb,
    float* __restrict out4,
    bool usePrefetch) {

    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i s8b = _mm256_set1_epi8(8);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
    const BlockQ4_0* rows[4] = { w0, w1, w2, w3 };

    for (int i = 0; i < nb; ++i) {
        if (usePrefetch && i + 6 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(&w0[i + 6]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(&w1[i + 6]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(&w2[i + 6]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(&w3[i + 6]), _MM_HINT_T0);
        }
        __m256i x_s8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        float xd = fp16_to_fp32_sw(x[i].d);

        for (int r = 0; r < 4; ++r) {
            __m128i qw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[r][i].qs));
            __m256i qlo = _mm256_castsi128_si256(qw);
            __m256i qhi = _mm256_srli_epi16(qlo, 4);
            __m256i q32 = _mm256_inserti128_si256(qlo, _mm256_castsi256_si128(qhi), 1);
            __m256i w_s8 = _mm256_sub_epi8(_mm256_and_si256(q32, m4b), s8b);
            __m256i aw = _mm256_sign_epi8(w_s8, w_s8);
            __m256i sx = _mm256_sign_epi8(x_s8, w_s8);
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
            acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(fp16_to_fp32_sw(rows[r][i].d) * xd), acc[r]);
        }
    }
    alignas(32) float tmp[8];
    for (int r = 0; r < 4; ++r) {
        _mm256_store_ps(tmp, acc[r]);
        out4[r] = (tmp[0] + tmp[1] + tmp[2] + tmp[3]) + (tmp[4] + tmp[5] + tmp[6] + tmp[7]);
    }
}

__attribute__((target("avx2,fma")))
static void prefill_4x8_q4_0_avx2(
    const BlockQ4_0* __restrict w0,
    const BlockQ4_0* __restrict w1,
    const BlockQ4_0* __restrict w2,
    const BlockQ4_0* __restrict w3,
    const BlockQ8_0* __restrict xBase,
    int nb,
    int xStrideBlocks,
    float* __restrict out32,
    bool usePrefetch) {

    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i s8b = _mm256_set1_epi8(8);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const BlockQ4_0* rows[4] = { w0, w1, w2, w3 };
    __m256 acc[4][8];
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < 8; ++t) acc[r][t] = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        if (usePrefetch && i + 4 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(&w0[i + 4]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(&w1[i + 4]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(&w2[i + 4]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(&w3[i + 4]), _MM_HINT_T0);
        }
        __m256i wVec[4], awVec[4];
        float wd[4];
        for (int r = 0; r < 4; ++r) {
            __m128i qw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[r][i].qs));
            __m256i qlo = _mm256_castsi128_si256(qw);
            __m256i qhi = _mm256_srli_epi16(qlo, 4);
            __m256i q32 = _mm256_inserti128_si256(qlo, _mm256_castsi256_si128(qhi), 1);
            wVec[r] = _mm256_sub_epi8(_mm256_and_si256(q32, m4b), s8b);
            awVec[r] = _mm256_sign_epi8(wVec[r], wVec[r]);
            wd[r] = fp16_to_fp32_sw(rows[r][i].d);
        }
        for (int t = 0; t < 8; ++t) {
            const BlockQ8_0& xb = xBase[t * xStrideBlocks + i];
            __m256i x_s8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
            float xd = fp16_to_fp32_sw(xb.d);
            for (int r = 0; r < 4; ++r) {
                __m256i sx = _mm256_sign_epi8(x_s8, wVec[r]);
                __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(awVec[r], sx), ones16);
                acc[r][t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd[r] * xd), acc[r][t]);
            }
        }
    }
    alignas(32) float tmp[8];
    for (int r = 0; r < 4; ++r) {
        for (int t = 0; t < 8; ++t) {
            _mm256_store_ps(tmp, acc[r][t]);
            out32[r * 8 + t] = (tmp[0] + tmp[1] + tmp[2] + tmp[3]) + (tmp[4] + tmp[5] + tmp[6] + tmp[7]);
        }
    }
}

__attribute__((target("avx2,fma")))
static float dot_q4_0_q8_0_avx2(const BlockQ4_0* __restrict w, const BlockQ8_0* __restrict x, int nb, bool usePrefetch) {
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i s8b = _mm256_set1_epi8(8);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 accF = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        if (usePrefetch && i + 8 < nb) _mm_prefetch(reinterpret_cast<const char*>(&w[i + 8]), _MM_HINT_T0);
        __m128i qw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[i].qs));
        __m256i qlo = _mm256_castsi128_si256(qw);
        __m256i qhi = _mm256_srli_epi16(qlo, 4);
        __m256i q32 = _mm256_inserti128_si256(qlo, _mm256_castsi256_si128(qhi), 1);
        __m256i w_s8 = _mm256_sub_epi8(_mm256_and_si256(q32, m4b), s8b);
        __m256i x_s8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w_s8, w_s8), _mm256_sign_epi8(x_s8, w_s8)), ones16);
        accF = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(fp16_to_fp32_sw(w[i].d) * fp16_to_fp32_sw(x[i].d)), accF);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, accF);
    return (tmp[0] + tmp[1] + tmp[2] + tmp[3]) + (tmp[4] + tmp[5] + tmp[6] + tmp[7]);
}

__attribute__((target("avx2,fma")))
static float dot_q8_0_q8_0_avx2(const BlockQ8_0* __restrict w, const BlockQ8_0* __restrict x, int nb, bool usePrefetch) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 accF = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        if (usePrefetch && i + 8 < nb) _mm_prefetch(reinterpret_cast<const char*>(&w[i + 8]), _MM_HINT_T0);
        __m256i w_s8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[i].qs));
        __m256i x_s8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w_s8, w_s8), _mm256_sign_epi8(x_s8, w_s8)), ones16);
        accF = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(fp16_to_fp32_sw(w[i].d) * fp16_to_fp32_sw(x[i].d)), accF);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, accF);
    return (tmp[0] + tmp[1] + tmp[2] + tmp[3]) + (tmp[4] + tmp[5] + tmp[6] + tmp[7]);
}
#endif

static float dot_q4_0_q8_0_scalar(const BlockQ4_0* __restrict w, const BlockQ8_0* __restrict x, int nb) {
    float sum = 0.0f;
    for (int i = 0; i < nb; ++i) {
        int32_t acc = 0;
        for (int j = 0; j < 16; ++j) {
            acc += ((int)(w[i].qs[j] & 0x0Fu) - 8) * x[i].qs[j] +
                   ((int)(w[i].qs[j] >> 4) - 8) * x[i].qs[j + 16];
        }
        sum += (float)acc * fp16_to_fp32_sw(w[i].d) * fp16_to_fp32_sw(x[i].d);
    }
    return sum;
}

static float dot_q8_0_q8_0_scalar(const BlockQ8_0* __restrict w, const BlockQ8_0* __restrict x, int nb) {
    float sum = 0.0f;
    for (int i = 0; i < nb; ++i) {
        int32_t acc = 0;
        for (int j = 0; j < QK; ++j) acc += (int)w[i].qs[j] * (int)x[i].qs[j];
        sum += (float)acc * fp16_to_fp32_sw(w[i].d) * fp16_to_fp32_sw(x[i].d);
    }
    return sum;
}

static float dot_q4_0_unfused_stock(const BlockQ4_0* __restrict w, const float* __restrict xFp32, float* __restrict scratch, int nb) {
    for (int i = 0; i < nb; ++i) {
        float d = fp16_to_fp32_sw(w[i].d);
        float* dst = scratch + i * QK;
        for (int j = 0; j < 16; ++j) {
            dst[j] = ((int)(w[i].qs[j] & 0x0Fu) - 8) * d;
            dst[j + 16] = ((int)(w[i].qs[j] >> 4) - 8) * d;
        }
    }
    float sum = 0.0f;
    int total = nb * QK;
    for (int k = 0; k < total; ++k) sum += scratch[k] * xFp32[k];
    return sum;
}

static float dot_q8_0_unfused_stock(const BlockQ8_0* __restrict w, const float* __restrict xFp32, float* __restrict scratch, int nb) {
    for (int i = 0; i < nb; ++i) {
        float d = fp16_to_fp32_sw(w[i].d);
        float* dst = scratch + i * QK;
        for (int j = 0; j < QK; ++j) dst[j] = (float)w[i].qs[j] * d;
    }
    float sum = 0.0f;
    int total = nb * QK;
    for (int k = 0; k < total; ++k) sum += scratch[k] * xFp32[k];
    return sum;
}

// ============================================================================
// Persistent Pool Parallel Contexts
// ============================================================================
struct DramCtx {
    const uint8_t* base;
    size_t totalBytes;
    int passes;
    uint64_t sinks[16];
};

static void dramTask(int tid, int n, void* raw) {
    auto* c = static_cast<DramCtx*>(raw);
    size_t chunk = (c->totalBytes / (size_t)n) & ~63ull;
    size_t start = (size_t)tid * chunk;
    size_t end = (tid == n - 1) ? c->totalBytes : start + chunk;
    const uint64_t* p = reinterpret_cast<const uint64_t*>(c->base + start);
    size_t count = (end - start) / sizeof(uint64_t);
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int pass = 0; pass < c->passes; ++pass) {
        size_t i = 0;
        for (; i + 3 < count; i += 4) {
            a0 += p[i]; a1 += p[i + 1]; a2 += p[i + 2]; a3 += p[i + 3];
        }
        for (; i < count; ++i) a0 += p[i];
    }
    c->sinks[tid] = a0 ^ a1 ^ a2 ^ a3;
}

struct DecodeCtx {
    int quantMode;
    int engineMode;
    bool usePrefetch;
    const uint8_t* arenaPtr;
    size_t arenaBytes;
    const BlockQ8_0* xQ8;
    const float* xFp32;
    int blocksPerRow;
    int totalRows;
    HardwareCaps caps;
    double partials[16];
};

static void decodeTask(int tid, int n, void* raw) {
    auto* a = static_cast<DecodeCtx*>(raw);
    int rowsPerThread = ((a->totalRows + n - 1) / n + 3) & ~3;
    int rStart = tid * rowsPerThread;
    int rEnd = std::min(a->totalRows, rStart + rowsPerThread);
    if (rStart >= rEnd) { a->partials[tid] = 0.0; return; }

    const int nb = a->blocksPerRow;
    const bool isQ8 = (a->quantMode == 2);
    const size_t rowBytes = isQ8 ? (size_t)nb * sizeof(BlockQ8_0) : (size_t)nb * sizeof(BlockQ4_0);
    const size_t arenaRows = std::max<size_t>(4, (a->arenaBytes / rowBytes) & ~3ull);

    std::vector<float> scratch;
    if (a->engineMode == 1) scratch.resize((size_t)nb * QK);

    double sum = 0.0;
    int r = rStart;

    if (a->engineMode == 0 && !isQ8) {
        // Fast 4-row unrolled fused decode path!
        float out4[4];
        for (; r + 3 < rEnd; r += 4) {
            size_t idx = (size_t)r % (arenaRows - 3);
            const auto* w0 = reinterpret_cast<const BlockQ4_0*>(a->arenaPtr + idx * rowBytes);
            const auto* w1 = reinterpret_cast<const BlockQ4_0*>(a->arenaPtr + (idx + 1) * rowBytes);
            const auto* w2 = reinterpret_cast<const BlockQ4_0*>(a->arenaPtr + (idx + 2) * rowBytes);
            const auto* w3 = reinterpret_cast<const BlockQ4_0*>(a->arenaPtr + (idx + 3) * rowBytes);
#if defined(__aarch64__)
            if (a->caps.hasDotProd && a->caps.hasFp16) {
                dot4rows_q4_0_q8_0_sdot_fp16(w0, w1, w2, w3, a->xQ8, nb, out4, a->usePrefetch);
            } else if (a->caps.hasDotProd) {
                out4[0] = dot_q4_0_q8_0_sdot(w0, a->xQ8, nb, a->usePrefetch);
                out4[1] = dot_q4_0_q8_0_sdot(w1, a->xQ8, nb, a->usePrefetch);
                out4[2] = dot_q4_0_q8_0_sdot(w2, a->xQ8, nb, a->usePrefetch);
                out4[3] = dot_q4_0_q8_0_sdot(w3, a->xQ8, nb, a->usePrefetch);
            } else {
                out4[0] = dot_q4_0_q8_0_neon(w0, a->xQ8, nb, a->usePrefetch);
                out4[1] = dot_q4_0_q8_0_neon(w1, a->xQ8, nb, a->usePrefetch);
                out4[2] = dot_q4_0_q8_0_neon(w2, a->xQ8, nb, a->usePrefetch);
                out4[3] = dot_q4_0_q8_0_neon(w3, a->xQ8, nb, a->usePrefetch);
            }
#elif defined(__x86_64__)
            if (a->caps.hasAvx2 && a->caps.hasFma) {
                dot4rows_q4_0_q8_0_avx2(w0, w1, w2, w3, a->xQ8, nb, out4, a->usePrefetch);
            } else {
                out4[0] = dot_q4_0_q8_0_scalar(w0, a->xQ8, nb);
                out4[1] = dot_q4_0_q8_0_scalar(w1, a->xQ8, nb);
                out4[2] = dot_q4_0_q8_0_scalar(w2, a->xQ8, nb);
                out4[3] = dot_q4_0_q8_0_scalar(w3, a->xQ8, nb);
            }
#else
            out4[0] = dot_q4_0_q8_0_scalar(w0, a->xQ8, nb);
            out4[1] = dot_q4_0_q8_0_scalar(w1, a->xQ8, nb);
            out4[2] = dot_q4_0_q8_0_scalar(w2, a->xQ8, nb);
            out4[3] = dot_q4_0_q8_0_scalar(w3, a->xQ8, nb);
#endif
            sum += out4[0] + out4[1] + out4[2] + out4[3];
        }
    }

    for (; r < rEnd; ++r) {
        size_t idx = (size_t)r % arenaRows;
        const uint8_t* rowPtr = a->arenaPtr + idx * rowBytes;
        if (a->engineMode == 1) {
            sum += isQ8
                ? dot_q8_0_unfused_stock(reinterpret_cast<const BlockQ8_0*>(rowPtr), a->xFp32, scratch.data(), nb)
                : dot_q4_0_unfused_stock(reinterpret_cast<const BlockQ4_0*>(rowPtr), a->xFp32, scratch.data(), nb);
        } else if (isQ8) {
#if defined(__aarch64__)
            sum += a->caps.hasDotProd
                ? dot_q8_0_q8_0_sdot(reinterpret_cast<const BlockQ8_0*>(rowPtr), a->xQ8, nb, a->usePrefetch)
                : dot_q8_0_q8_0_scalar(reinterpret_cast<const BlockQ8_0*>(rowPtr), a->xQ8, nb);
#elif defined(__x86_64__)
            sum += (a->caps.hasAvx2 && a->caps.hasFma)
                ? dot_q8_0_q8_0_avx2(reinterpret_cast<const BlockQ8_0*>(rowPtr), a->xQ8, nb, a->usePrefetch)
                : dot_q8_0_q8_0_scalar(reinterpret_cast<const BlockQ8_0*>(rowPtr), a->xQ8, nb);
#else
            sum += dot_q8_0_q8_0_scalar(reinterpret_cast<const BlockQ8_0*>(rowPtr), a->xQ8, nb);
#endif
        } else {
            sum += dot_q4_0_q8_0_scalar(reinterpret_cast<const BlockQ4_0*>(rowPtr), a->xQ8, nb);
        }
    }
    a->partials[tid] = sum;
}

struct PrefillCtx {
    int quantMode;
    int engineMode;
    bool usePrefetch;
    int batchTokens;
    const uint8_t* arenaPtr;
    size_t arenaBytes;
    const BlockQ8_0* xQ8Batch;
    const float* xFp32Batch;
    int blocksPerRow;
    int totalRows;
    HardwareCaps caps;
    double partials[16];
};

static void prefillTask(int tid, int n, void* raw) {
    auto* a = static_cast<PrefillCtx*>(raw);
    int rowsPerThread = ((a->totalRows + n - 1) / n + 3) & ~3;
    int rStart = tid * rowsPerThread;
    int rEnd = std::min(a->totalRows, rStart + rowsPerThread);
    if (rStart >= rEnd) { a->partials[tid] = 0.0; return; }

    const int nb = a->blocksPerRow;
    const int K = nb * QK;
    const bool isQ8 = (a->quantMode == 2);
    const size_t rowBytes = isQ8 ? (size_t)nb * sizeof(BlockQ8_0) : (size_t)nb * sizeof(BlockQ4_0);
    const size_t arenaRows = std::max<size_t>(4, (a->arenaBytes / rowBytes) & ~3ull);

    double sum = 0.0;

    if (a->engineMode == 1) {
        std::vector<float> scratch((size_t)K);
        for (int r = rStart; r < rEnd; ++r) {
            size_t idx = (size_t)r % arenaRows;
            const uint8_t* rowPtr = a->arenaPtr + idx * rowBytes;
            if (isQ8) {
                const auto* wb = reinterpret_cast<const BlockQ8_0*>(rowPtr);
                for (int i = 0; i < nb; ++i) {
                    float d = fp16_to_fp32_sw(wb[i].d);
                    for (int j = 0; j < QK; ++j) scratch[i * QK + j] = (float)wb[i].qs[j] * d;
                }
            } else {
                const auto* wb = reinterpret_cast<const BlockQ4_0*>(rowPtr);
                for (int i = 0; i < nb; ++i) {
                    float d = fp16_to_fp32_sw(wb[i].d);
                    for (int j = 0; j < 16; ++j) {
                        scratch[i * QK + j] = ((int)(wb[i].qs[j] & 0x0Fu) - 8) * d;
                        scratch[i * QK + j + 16] = ((int)(wb[i].qs[j] >> 4) - 8) * d;
                    }
                }
            }
            for (int t = 0; t < a->batchTokens; ++t) {
                const float* xt = a->xFp32Batch + (size_t)t * K;
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += scratch[k] * xt[k];
                sum += acc;
            }
        }
    } else if (!isQ8) {
        // Ultra-fast 4-Row x 8-Token Register-Blocked Prefill GEMM (32x operand reuse!)
        float out32[32];
        for (int t0 = 0; t0 < a->batchTokens; t0 += 8) {
            const BlockQ8_0* xb = a->xQ8Batch + (size_t)t0 * nb;
            int r = rStart;
            for (; r + 3 < rEnd; r += 4) {
                size_t idx = (size_t)r % (arenaRows - 3);
                const auto* w0 = reinterpret_cast<const BlockQ4_0*>(a->arenaPtr + idx * rowBytes);
                const auto* w1 = reinterpret_cast<const BlockQ4_0*>(a->arenaPtr + (idx + 1) * rowBytes);
                const auto* w2 = reinterpret_cast<const BlockQ4_0*>(a->arenaPtr + (idx + 2) * rowBytes);
                const auto* w3 = reinterpret_cast<const BlockQ4_0*>(a->arenaPtr + (idx + 3) * rowBytes);
#if defined(__aarch64__)
                if (a->caps.hasI8mm && a->caps.hasDotProd && a->caps.hasFp16) {
                    prefill_4x8_q4_0_i8mm(w0, w1, w2, w3, xb, nb, nb, out32, a->usePrefetch);
                } else if (a->caps.hasDotProd && a->caps.hasFp16) {
                    prefill_4x8_q4_0_sdot_fp16(w0, w1, w2, w3, xb, nb, nb, out32, a->usePrefetch);
                } else {
                    for (int t = 0; t < 8; ++t) {
                        out32[t] = dot_q4_0_q8_0_neon(w0, xb + t * nb, nb, a->usePrefetch);
                        out32[8 + t] = dot_q4_0_q8_0_neon(w1, xb + t * nb, nb, a->usePrefetch);
                        out32[16 + t] = dot_q4_0_q8_0_neon(w2, xb + t * nb, nb, a->usePrefetch);
                        out32[24 + t] = dot_q4_0_q8_0_neon(w3, xb + t * nb, nb, a->usePrefetch);
                    }
                }
#elif defined(__x86_64__)
                if (a->caps.hasAvx2 && a->caps.hasFma) {
                    prefill_4x8_q4_0_avx2(w0, w1, w2, w3, xb, nb, nb, out32, a->usePrefetch);
                } else {
                    for (int t = 0; t < 8; ++t) {
                        out32[t] = dot_q4_0_q8_0_scalar(w0, xb + t * nb, nb);
                        out32[8 + t] = dot_q4_0_q8_0_scalar(w1, xb + t * nb, nb);
                        out32[16 + t] = dot_q4_0_q8_0_scalar(w2, xb + t * nb, nb);
                        out32[24 + t] = dot_q4_0_q8_0_scalar(w3, xb + t * nb, nb);
                    }
                }
#else
                for (int t = 0; t < 8; ++t) {
                    out32[t] = dot_q4_0_q8_0_scalar(w0, xb + t * nb, nb);
                    out32[8 + t] = dot_q4_0_q8_0_scalar(w1, xb + t * nb, nb);
                    out32[16 + t] = dot_q4_0_q8_0_scalar(w2, xb + t * nb, nb);
                    out32[24 + t] = dot_q4_0_q8_0_scalar(w3, xb + t * nb, nb);
                }
#endif
                for (int k = 0; k < 32; ++k) sum += out32[k];
            }
        }
    } else {
        for (int t = 0; t < a->batchTokens; ++t) {
            const BlockQ8_0* xt = a->xQ8Batch + (size_t)t * nb;
            for (int r = rStart; r < rEnd; ++r) {
                size_t idx = (size_t)r % arenaRows;
                const auto* w = reinterpret_cast<const BlockQ8_0*>(a->arenaPtr + idx * rowBytes);
#if defined(__aarch64__)
                sum += a->caps.hasDotProd ? dot_q8_0_q8_0_sdot(w, xt, nb, a->usePrefetch) : dot_q8_0_q8_0_scalar(w, xt, nb);
#elif defined(__x86_64__)
                sum += (a->caps.hasAvx2 && a->caps.hasFma) ? dot_q8_0_q8_0_avx2(w, xt, nb, a->usePrefetch) : dot_q8_0_q8_0_scalar(w, xt, nb);
#else
                sum += dot_q8_0_q8_0_scalar(w, xt, nb);
#endif
            }
        }
    }
    a->partials[tid] = sum;
}

} // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_example_engine_NativeEngine_nativeGetHardwareCaps(JNIEnv* env, jobject) {
    HardwareCaps c = detectCaps();
    std::ostringstream oss;
    oss << "arch=" << c.arch
        << ";neon=" << (c.hasNeon ? 1 : 0)
        << ";sdot=" << (c.hasDotProd ? 1 : 0)
        << ";i8mm=" << (c.hasI8mm ? 1 : 0)
        << ";fp16=" << (c.hasFp16 ? 1 : 0)
        << ";avx2=" << (c.hasAvx2 ? 1 : 0)
        << ";fma=" << (c.hasFma ? 1 : 0)
        << ";kernel=" << c.activeKernel;
    return env->NewStringUTF(oss.str().c_str());
}

JNIEXPORT jdouble JNICALL
Java_com_example_engine_NativeEngine_nativeMeasureDramRoofline(JNIEnv*, jobject, jint arenaMb, jint threads) {
    int safeMb = std::max(16, std::min(96, (int)arenaMb));
    int safeThreads = std::max(1, std::min(16, (int)threads));
    size_t bytes = (size_t)safeMb * 1024ull * 1024ull;
    if (!gArena.ensure(bytes)) return 0.0;

    DramCtx ctx{ gArena.ptr, bytes, 4, {} };
    double t0 = nowMs();
    gPool.dispatch(safeThreads, dramTask, &ctx);
    double elapsedSec = std::max(1e-6, (nowMs() - t0) * 1e-3);
    volatile uint64_t sink = 0;
    for (int i = 0; i < safeThreads; ++i) sink ^= ctx.sinks[i];
    (void)sink;
    return ((double)bytes * 4.0 / 1e9) / elapsedSec;
}

JNIEXPORT jdoubleArray JNICALL
Java_com_example_engine_NativeEngine_nativeRunDecodeStep(
    JNIEnv* env, jobject, jint quantMode, jint engineMode, jint threads, jint arenaMb, jboolean usePrefetch) {
    int safeMb = std::max(16, std::min(96, (int)arenaMb));
    int safeThreads = std::max(1, std::min(16, (int)threads));
    size_t bytes = (size_t)safeMb * 1024ull * 1024ull;
    jdoubleArray out = env->NewDoubleArray(6);
    if (!gArena.ensure(bytes)) return out;

    const int blocksPerRow = 32; // K = 1024
    const int fullTokenRows = 512000; // 524.288M active weights

    std::vector<BlockQ8_0> xQ8((size_t)blocksPerRow);
    std::vector<float> xFp32((size_t)blocksPerRow * QK);
    for (int b = 0; b < blocksPerRow; ++b) {
        xQ8[b].d = fp32_to_fp16_sw(0.03125f);
        for (int j = 0; j < QK; ++j) {
            int8_t q = (int8_t)(((b * 17 + j * 31) & 0x7F) - 64);
            xQ8[b].qs[j] = q;
            xFp32[b * QK + j] = (float)q * 0.03125f;
        }
    }

    DecodeCtx ctx{
        quantMode, engineMode, (usePrefetch == JNI_TRUE),
        gArena.ptr, gArena.sizeBytes, xQ8.data(), xFp32.data(),
        blocksPerRow, fullTokenRows, detectCaps(), {}
    };

    double t0 = nowMs();
    gPool.dispatch(safeThreads, decodeTask, &ctx);
    double elapsedMs = std::max(0.01, nowMs() - t0);

    double checksum = 0.0;
    for (int i = 0; i < safeThreads; ++i) checksum += ctx.partials[i];

    double bytesPerBlock = (quantMode == 2) ? 34.0 : (quantMode == 1 ? 18.5 : 18.0);
    double activeBytes = (double)fullTokenRows * (double)blocksPerRow * bytesPerBlock;
    double activeBytesMb = activeBytes / (1024.0 * 1024.0);
    double tokPerSec = 1000.0 / elapsedMs;
    double bwGBs = (activeBytes / 1e9) / (elapsedMs * 1e-3);
    double gops = ((double)fullTokenRows * (double)(blocksPerRow * QK) * 2.0 / 1e9) / (elapsedMs * 1e-3);

    jdouble res[6] = { elapsedMs, tokPerSec, bwGBs, gops, activeBytesMb, checksum };
    env->SetDoubleArrayRegion(out, 0, 6, res);
    return out;
}

JNIEXPORT jdoubleArray JNICALL
Java_com_example_engine_NativeEngine_nativeRunPrefillBatch(
    JNIEnv* env, jobject, jint quantMode, jint engineMode, jint threads, jint batchTokens, jint arenaMb, jboolean usePrefetch) {
    int safeMb = std::max(16, std::min(96, (int)arenaMb));
    int safeThreads = std::max(1, std::min(16, (int)threads));
    int safeBatch = std::max(8, std::min(256, ((int)batchTokens / 8) * 8));
    size_t bytes = (size_t)safeMb * 1024ull * 1024ull;
    jdoubleArray out = env->NewDoubleArray(6);
    if (!gArena.ensure(bytes)) return out;

    const int blocksPerRow = 32;
    const int K = blocksPerRow * QK;
    const int measuredLayers = 6;
    const int totalLayers = 24;
    const int measuredRows = 90816; // 6 full layers

    std::vector<BlockQ8_0> xQ8Batch((size_t)safeBatch * blocksPerRow);
    std::vector<float> xFp32Batch((size_t)safeBatch * K);
    for (int t = 0; t < safeBatch; ++t) {
        for (int b = 0; b < blocksPerRow; ++b) {
            auto& blk = xQ8Batch[(size_t)t * blocksPerRow + b];
            blk.d = fp32_to_fp16_sw(0.03125f);
            for (int j = 0; j < QK; ++j) {
                int8_t q = (int8_t)((((t + 1) * 13 + b * 19 + j * 29) & 0x7F) - 64);
                blk.qs[j] = q;
                xFp32Batch[(size_t)t * K + b * QK + j] = (float)q * 0.03125f;
            }
        }
    }

    PrefillCtx ctx{
        quantMode, engineMode, (usePrefetch == JNI_TRUE), safeBatch,
        gArena.ptr, gArena.sizeBytes, xQ8Batch.data(), xFp32Batch.data(),
        blocksPerRow, measuredRows, detectCaps(), {}
    };

    double t0 = nowMs();
    gPool.dispatch(safeThreads, prefillTask, &ctx);
    double measuredMs = std::max(0.01, nowMs() - t0);
    double full24LayerMs = measuredMs * ((double)totalLayers / (double)measuredLayers);

    double checksum = 0.0;
    for (int i = 0; i < safeThreads; ++i) checksum += ctx.partials[i];

    double prefillTokPerSec = ((double)safeBatch * 1000.0) / full24LayerMs;
    double bytesPerBlock = (quantMode == 2) ? 34.0 : (quantMode == 1 ? 18.5 : 18.0);
    double weightBytesPerPass = (double)measuredRows * (double)blocksPerRow * bytesPerBlock;
    double tilePasses = (engineMode == 0) ? (double)(safeBatch / 8) : 1.0;
    double effectiveBwGBs = ((weightBytesPerPass * tilePasses) / 1e9) / (measuredMs * 1e-3);
    double totalOps = (double)measuredRows * (double)K * (double)safeBatch * 2.0;
    double gops = (totalOps / 1e9) / (measuredMs * 1e-3);
    double reuseFactor = (engineMode == 0) ? 32.0 : 1.0; // 4x row reuse x 8x token reuse!

    jdouble res[6] = { full24LayerMs, prefillTokPerSec, effectiveBwGBs, gops, reuseFactor, checksum };
    env->SetDoubleArrayRegion(out, 0, 6, res);
    return out;
}

JNIEXPORT jdoubleArray JNICALL
Java_com_example_engine_NativeEngine_nativeVerifyQuantAccuracy(JNIEnv* env, jobject) {
    const int rows = 128;
    const int nb = 32;
    const int K = nb * QK;

    std::vector<float> wFp32((size_t)rows * K);
    std::vector<float> xFp32((size_t)K);
    std::vector<BlockQ4_0> wQ4((size_t)rows * nb);
    std::vector<BlockQ8_0> wQ8((size_t)rows * nb);
    std::vector<BlockQ8_0> xQ8((size_t)nb);

    uint32_t s = 0x1337C0DEu;
    auto nextFloat = [&s]() -> float {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        return ((float)(s & 0xFFFFu) / 32768.0f) - 1.0f;
    };

    for (int k = 0; k < K; ++k) xFp32[k] = 0.5f * (nextFloat() + nextFloat());
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < QK; ++j) amax = std::max(amax, fabsf(xFp32[b * QK + j]));
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        xQ8[b].d = fp32_to_fp16_sw(d);
        for (int j = 0; j < QK; ++j) {
            xQ8[b].qs[j] = (int8_t)std::max(-127, std::min(127, (int)lrintf(xFp32[b * QK + j] * id)));
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < QK; ++j) {
                float v = 0.35f * (nextFloat() + nextFloat());
                wFp32[(size_t)r * K + b * QK + j] = v;
                amax = std::max(amax, fabsf(v));
            }
            float d4 = amax / 7.0f;
            float id4 = d4 > 0.0f ? 1.0f / d4 : 0.0f;
            auto& b4 = wQ4[(size_t)r * nb + b];
            b4.d = fp32_to_fp16_sw(d4);
            for (int j = 0; j < 16; ++j) {
                int q0 = std::max(0, std::min(15, (int)lrintf(wFp32[(size_t)r * K + b * QK + j] * id4) + 8));
                int q1 = std::max(0, std::min(15, (int)lrintf(wFp32[(size_t)r * K + b * QK + j + 16] * id4) + 8));
                b4.qs[j] = (uint8_t)(q0 | (q1 << 4));
            }
            float d8 = amax / 127.0f;
            float id8 = d8 > 0.0f ? 1.0f / d8 : 0.0f;
            auto& b8 = wQ8[(size_t)r * nb + b];
            b8.d = fp32_to_fp16_sw(d8);
            for (int j = 0; j < QK; ++j) {
                b8.qs[j] = (int8_t)std::max(-127, std::min(127, (int)lrintf(wFp32[(size_t)r * K + b * QK + j] * id8)));
            }
        }
    }

    HardwareCaps caps = detectCaps();
    double dotRefQ4 = 0.0, normRef = 0.0, normQ4 = 0.0, sqErrQ4 = 0.0, maxErrQ4 = 0.0;
    double dotRefQ8 = 0.0, normQ8 = 0.0, maxErrQ8 = 0.0;

    for (int r = 0; r < rows; ++r) {
        float ref = 0.0f;
        for (int k = 0; k < K; ++k) ref += wFp32[(size_t)r * K + k] * xFp32[k];
        const BlockQ4_0* rw4 = &wQ4[(size_t)r * nb];
        const BlockQ8_0* rw8 = &wQ8[(size_t)r * nb];
        float out4 = 0.0f, out8 = 0.0f;
#if defined(__aarch64__)
        out4 = caps.hasDotProd ? dot_q4_0_q8_0_sdot(rw4, xQ8.data(), nb, true)
                               : dot_q4_0_q8_0_neon(rw4, xQ8.data(), nb, true);
        out8 = caps.hasDotProd ? dot_q8_0_q8_0_sdot(rw8, xQ8.data(), nb, true)
                               : dot_q8_0_q8_0_scalar(rw8, xQ8.data(), nb);
#elif defined(__x86_64__)
        out4 = (caps.hasAvx2 && caps.hasFma) ? dot_q4_0_q8_0_avx2(rw4, xQ8.data(), nb, true)
                                             : dot_q4_0_q8_0_scalar(rw4, xQ8.data(), nb);
        out8 = (caps.hasAvx2 && caps.hasFma) ? dot_q8_0_q8_0_avx2(rw8, xQ8.data(), nb, true)
                                             : dot_q8_0_q8_0_scalar(rw8, xQ8.data(), nb);
#else
        out4 = dot_q4_0_q8_0_scalar(rw4, xQ8.data(), nb);
        out8 = dot_q8_0_q8_0_scalar(rw8, xQ8.data(), nb);
#endif
        dotRefQ4 += (double)ref * (double)out4;
        dotRefQ8 += (double)ref * (double)out8;
        normRef += (double)ref * (double)ref;
        normQ4 += (double)out4 * (double)out4;
        normQ8 += (double)out8 * (double)out8;
        double e4 = fabs((double)ref - (double)out4);
        double e8 = fabs((double)ref - (double)out8);
        sqErrQ4 += e4 * e4;
        if (e4 > maxErrQ4) maxErrQ4 = e4;
        if (e8 > maxErrQ8) maxErrQ8 = e8;
    }

    jdoubleArray out = env->NewDoubleArray(6);
    jdouble res[6] = {
        dotRefQ4 / (sqrt(normRef * normQ4) + 1e-12),
        maxErrQ4,
        sqrt(sqErrQ4 / (double)rows),
        dotRefQ8 / (sqrt(normRef * normQ8) + 1e-12),
        maxErrQ8,
        16.0 / 4.5
    };
    env->SetDoubleArrayRegion(out, 0, 6, res);
    return out;
}

JNIEXPORT void JNICALL
Java_com_example_engine_NativeEngine_nativeReleaseArena(JNIEnv*, jobject) {
    gArena.release();
}

} // extern "C"
