// engine/src/nemochonk/nc_mmproj_cpu.hpp - CPU (all cores, AVX2/AVX-512) helpers for the Pixtral vision encoder.
// Adapted from ncx/ncx_vision_cpu.cpp (Pool, packed 16-row panel GEMM) so the GGUF mmproj path can run without
// holding temporary CUDA buffers; vision is rare, so CPU is the right home when VRAM is full of LLM experts.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define NCMM_X86 1
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define NCMM_AVX2
#define NCMM_AVX512
#else
#define NCMM_AVX2 __attribute__((target("avx2,fma")))
#define NCMM_AVX512 __attribute__((target("avx512f")))
#endif
#else
#define NCMM_X86 0
#endif

namespace ncmm {

// Persistent worker pool: run(n, f) calls f(task, worker) for task in [0, n) on all workers (+ the caller).
struct Pool {
    explicit Pool(int nthreads) {
        nth = std::max(1, nthreads);
        for (int i = 1; i < nth; ++i) th.emplace_back([this, i]() { worker(i); });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++gen;
        }
        cv.notify_all();
        for (auto& t : th) t.join();
    }
    int size() const { return nth; }
    void run(int ntasks, const std::function<void(int, int)>& f) {
        if (ntasks <= 0) return;
        if (nth == 1 || ntasks == 1) {
            for (int t = 0; t < ntasks; ++t) f(t, 0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = &f;
            total = ntasks;
            next.store(0);
            busy = nth - 1;
            ++gen;
        }
        cv.notify_all();
        for (int t = next.fetch_add(1); t < total; t = next.fetch_add(1)) f(t, 0);
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return busy == 0; });
    }

  private:
    void worker(int id) {
        int seen = 0;
        for (;;) {
            const std::function<void(int, int)>* f;
            int n;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return gen != seen; });
                seen = gen;
                if (stop) return;
                f = fn;
                n = total;
            }
            for (int t = next.fetch_add(1); t < n; t = next.fetch_add(1)) (*f)(t, id);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (--busy == 0) cv_done.notify_all();
            }
        }
    }
    int nth = 1;
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv, cv_done;
    const std::function<void(int, int)>* fn = nullptr;
    std::atomic<int> next{0};
    int total = 0, gen = 0, busy = 0;
    bool stop = false;
};

inline bool avx2_available() {
#if NCMM_X86
#if defined(_MSC_VER) && !defined(__clang__)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const bool fma = (r[2] >> 12) & 1, osx = (r[2] >> 27) & 1;
    __cpuidex(r, 7, 0);
    const bool avx2 = (r[1] >> 5) & 1;
    if (!(fma && osx && avx2)) return false;
    return (_xgetbv(0) & 6) == 6;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
#else
    return false;
#endif
}

inline bool avx512_available() {
    if (!avx2_available()) return false;
#if NCMM_X86
#if defined(_MSC_VER) && !defined(__clang__)
    int r[4];
    __cpuidex(r, 7, 0);
    const bool f = (r[1] >> 16) & 1;
    return f && ((_xgetbv(0) & 0xE6) == 0xE6);
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f");
#endif
#else
    return false;
#endif
}

inline const bool g_avx2 = avx2_available();
inline const bool g_avx512 = avx512_available();

// Weight matrix [N, K] packed in 16-row panels: element (n, k) at [(n/16)*Kp + k]*16 + n%16.
struct CpuMat {
    int N = 0, K = 0, Kp = 0;  // Kp = K rounded up to 64 (zero padded)
    std::vector<float> f;
};

inline void pack_f32(const float* w, int N, int K, CpuMat& m) {
    m.N = N;
    m.K = K;
    m.Kp = (K + 63) / 64 * 64;
    m.f.assign((size_t)N * m.Kp, 0.f);
    for (int n = 0; n < N; ++n) {
        const size_t nb = (size_t)(n / 16), j = (size_t)(n % 16);
        for (int k = 0; k < K; ++k) m.f[(nb * m.Kp + k) * 16 + j] = w[(size_t)n * K + k];
    }
}

// ------------------------------------------------------------------------------------------------
// GEMM: 16-column panels, KC=256 k-blocks, MR x 16 register tiles (same kernels as ncxv::cpu_linear)
// ------------------------------------------------------------------------------------------------
inline constexpr int KC = 256;

template <int MR>
inline void ukr_scalar(const float* X, size_t ldx, const float* wb, int kc, float* C, size_t ldc, bool acc) {
    float c[MR][16];
    for (int i = 0; i < MR; ++i)
        for (int j = 0; j < 16; ++j) c[i][j] = acc ? C[i * ldc + j] : 0.f;
    for (int k = 0; k < kc; ++k)
        for (int i = 0; i < MR; ++i) {
            const float x = X[i * ldx + k];
            for (int j = 0; j < 16; ++j) c[i][j] += x * wb[k * 16 + j];
        }
    for (int i = 0; i < MR; ++i)
        for (int j = 0; j < 16; ++j) C[i * ldc + j] = c[i][j];
}

#if NCMM_X86
template <int MR>
NCMM_AVX2 inline void ukr_avx2(const float* X, size_t ldx, const float* wb, int kc, float* C, size_t ldc, bool acc) {
    static_assert(MR == 6, "6-row kernel");
    __m256 a0, b0, a1, b1, a2, b2, a3, b3, a4, b4, a5, b5;
    if (acc) {
        a0 = _mm256_loadu_ps(C), b0 = _mm256_loadu_ps(C + 8);
        a1 = _mm256_loadu_ps(C + ldc), b1 = _mm256_loadu_ps(C + ldc + 8);
        a2 = _mm256_loadu_ps(C + 2 * ldc), b2 = _mm256_loadu_ps(C + 2 * ldc + 8);
        a3 = _mm256_loadu_ps(C + 3 * ldc), b3 = _mm256_loadu_ps(C + 3 * ldc + 8);
        a4 = _mm256_loadu_ps(C + 4 * ldc), b4 = _mm256_loadu_ps(C + 4 * ldc + 8);
        a5 = _mm256_loadu_ps(C + 5 * ldc), b5 = _mm256_loadu_ps(C + 5 * ldc + 8);
    } else {
        a0 = b0 = a1 = b1 = a2 = b2 = a3 = b3 = a4 = b4 = a5 = b5 = _mm256_setzero_ps();
    }
    const float *x0 = X, *x1 = X + ldx, *x2 = X + 2 * ldx, *x3 = X + 3 * ldx, *x4 = X + 4 * ldx, *x5 = X + 5 * ldx;
    for (int k = 0; k < kc; ++k) {
        const __m256 w0 = _mm256_loadu_ps(wb + k * 16), w1 = _mm256_loadu_ps(wb + k * 16 + 8);
        __m256 x;
        x = _mm256_broadcast_ss(x0 + k), a0 = _mm256_fmadd_ps(x, w0, a0), b0 = _mm256_fmadd_ps(x, w1, b0);
        x = _mm256_broadcast_ss(x1 + k), a1 = _mm256_fmadd_ps(x, w0, a1), b1 = _mm256_fmadd_ps(x, w1, b1);
        x = _mm256_broadcast_ss(x2 + k), a2 = _mm256_fmadd_ps(x, w0, a2), b2 = _mm256_fmadd_ps(x, w1, b2);
        x = _mm256_broadcast_ss(x3 + k), a3 = _mm256_fmadd_ps(x, w0, a3), b3 = _mm256_fmadd_ps(x, w1, b3);
        x = _mm256_broadcast_ss(x4 + k), a4 = _mm256_fmadd_ps(x, w0, a4), b4 = _mm256_fmadd_ps(x, w1, b4);
        x = _mm256_broadcast_ss(x5 + k), a5 = _mm256_fmadd_ps(x, w0, a5), b5 = _mm256_fmadd_ps(x, w1, b5);
    }
    _mm256_storeu_ps(C, a0), _mm256_storeu_ps(C + 8, b0);
    _mm256_storeu_ps(C + ldc, a1), _mm256_storeu_ps(C + ldc + 8, b1);
    _mm256_storeu_ps(C + 2 * ldc, a2), _mm256_storeu_ps(C + 2 * ldc + 8, b2);
    _mm256_storeu_ps(C + 3 * ldc, a3), _mm256_storeu_ps(C + 3 * ldc + 8, b3);
    _mm256_storeu_ps(C + 4 * ldc, a4), _mm256_storeu_ps(C + 4 * ldc + 8, b4);
    _mm256_storeu_ps(C + 5 * ldc, a5), _mm256_storeu_ps(C + 5 * ldc + 8, b5);
}

#define NCMM_R12(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8) M(9) M(10) M(11)
template <int NPAN>
NCMM_AVX512 inline void ukr512(const float* X, size_t ldx, const float* w0p, const float* w1p, int kc, float* C, size_t ldc, bool acc) {
#define NCMM_DECL(i) __m512 a##i, b##i; const float* x##i = X + (i) * ldx;
    NCMM_R12(NCMM_DECL)
#undef NCMM_DECL
    if (acc) {
#define NCMM_LD(i) a##i = _mm512_loadu_ps(C + (i) * ldc); b##i = NPAN == 2 ? _mm512_loadu_ps(C + (i) * ldc + 16) : _mm512_setzero_ps();
        NCMM_R12(NCMM_LD)
#undef NCMM_LD
    } else {
#define NCMM_Z(i) a##i = _mm512_setzero_ps(); b##i = _mm512_setzero_ps();
        NCMM_R12(NCMM_Z)
#undef NCMM_Z
    }
    for (int k = 0; k < kc; ++k) {
        const __m512 w0 = _mm512_loadu_ps(w0p + k * 16);
        const __m512 w1 = NPAN == 2 ? _mm512_loadu_ps(w1p + k * 16) : w0;
#define NCMM_FM(i)                                         \
    {                                                      \
        const __m512 x = _mm512_set1_ps(x##i[k]);          \
        a##i = _mm512_fmadd_ps(x, w0, a##i);               \
        if (NPAN == 2) b##i = _mm512_fmadd_ps(x, w1, b##i); \
    }
        NCMM_R12(NCMM_FM)
#undef NCMM_FM
    }
#define NCMM_ST(i) _mm512_storeu_ps(C + (i) * ldc, a##i); if (NPAN == 2) _mm512_storeu_ps(C + (i) * ldc + 16, b##i);
    NCMM_R12(NCMM_ST)
#undef NCMM_ST
}

inline void ukr12(int mr, int np, const float* X, size_t ldx, const float* w0, const float* w1, int kc, float* C, size_t ldc, bool acc) {
    if (mr == 12) {
        if (np == 2) ukr512<2>(X, ldx, w0, w1, kc, C, ldc, acc);
        else ukr512<1>(X, ldx, w0, w0, kc, C, ldc, acc);
        return;
    }
    alignas(64) float xt[12 * KC];
    alignas(64) float ct[12 * 32];
    const int nc = 16 * np;
    for (int i = 0; i < 12; ++i) {
        for (int k = 0; k < kc; ++k) xt[i * KC + k] = i < mr ? X[i * ldx + k] : 0.f;
        for (int j = 0; j < nc; ++j) ct[i * 32 + j] = (i < mr && acc) ? C[i * ldc + j] : 0.f;
    }
    if (np == 2) ukr512<2>(xt, KC, w0, w1, kc, ct, 32, acc);
    else ukr512<1>(xt, KC, w0, w0, kc, ct, 32, acc);
    for (int i = 0; i < mr; ++i)
        for (int j = 0; j < nc; ++j) C[i * ldc + j] = ct[i * 32 + j];
}
#endif

inline void ukr(int mr, const float* X, size_t ldx, const float* wb, int kc, float* C, size_t ldc, bool acc) {
#if NCMM_X86
    if (g_avx2) {
        if (mr == 6) {
            ukr_avx2<6>(X, ldx, wb, kc, C, ldc, acc);
            return;
        }
        alignas(32) float xt[6 * KC];
        alignas(32) float ct[6 * 16];
        for (int i = 0; i < 6; ++i) {
            for (int k = 0; k < kc; ++k) xt[i * KC + k] = i < mr ? X[i * ldx + k] : 0.f;
            for (int j = 0; j < 16; ++j) ct[i * 16 + j] = (i < mr && acc) ? C[i * ldc + j] : 0.f;
        }
        ukr_avx2<6>(xt, KC, wb, kc, ct, 16, acc);
        for (int i = 0; i < mr; ++i)
            for (int j = 0; j < 16; ++j) C[i * ldc + j] = ct[i * 16 + j];
        return;
    }
#endif
    switch (mr) {
        case 6: ukr_scalar<6>(X, ldx, wb, kc, C, ldc, acc); return;
        case 5: ukr_scalar<5>(X, ldx, wb, kc, C, ldc, acc); return;
        case 4: ukr_scalar<4>(X, ldx, wb, kc, C, ldc, acc); return;
        case 3: ukr_scalar<3>(X, ldx, wb, kc, C, ldc, acc); return;
        case 2: ukr_scalar<2>(X, ldx, wb, kc, C, ldc, acc); return;
        default: ukr_scalar<1>(X, ldx, wb, kc, C, ldc, acc); return;
    }
}

// Y[M, N] (fp32) = X[M, K] W^T. X rows have stride ldx >= K.
inline void cpu_linear(Pool& pool, const CpuMat& W, const float* X, int M, size_t ldx, float* Y, std::vector<float>& xs) {
    const int K = W.K, Kp = W.Kp, N = W.N;
    const float* Xp = X;
    size_t ldp = ldx;
    if (Kp != K || ldx != (size_t)K) {
        xs.resize((size_t)M * Kp);
        pool.run(M, [&](int m, int) {
            float* d = xs.data() + (size_t)m * Kp;
            std::memcpy(d, X + (size_t)m * ldx, (size_t)K * 4);
            for (int k = K; k < Kp; ++k) d[k] = 0.f;
        });
        Xp = xs.data();
        ldp = (size_t)Kp;
    }
    constexpr int NP = 4;
    const int npan = N / 16;
    const int ngrp = (npan + NP - 1) / NP;
    const int nth = pool.size();
#if NCMM_X86
    const bool z = g_avx512;
#else
    const bool z = false;
#endif
    const int MR = z ? 12 : 6;
    int mch = std::max(1, std::min((3 * nth + ngrp - 1) / ngrp, (M + MR - 1) / MR));
    int MB = ((M + mch - 1) / mch + MR - 1) / MR * MR;
    mch = (M + MB - 1) / MB;
    pool.run(ngrp * mch, [&](int task, int) {
        const int g = task / mch, mc = task % mch;
        const int p0 = g * NP, np = std::min(NP, npan - p0);
        const int mlo = mc * MB, mhi = std::min(M, mlo + MB);
        for (int k0 = 0; k0 < Kp; k0 += KC) {
            const int kc = std::min(KC, Kp - k0);
            const float* wb[NP];
            for (int j = 0; j < np; ++j) {
                const int nb = p0 + j;
                wb[j] = W.f.data() + ((size_t)nb * Kp + k0) * 16;
            }
            for (int m0 = mlo; m0 < mhi; m0 += MR) {
                const int mr = std::min(MR, mhi - m0);
                const float* xt = Xp + (size_t)m0 * ldp + k0;
#if NCMM_X86
                if (z) {
                    for (int j = 0; j < np; j += 2) {
                        const int n2 = std::min(2, np - j);
                        ukr12(mr, n2, xt, ldp, wb[j], wb[j + n2 - 1], kc, Y + (size_t)m0 * N + (size_t)(p0 + j) * 16, (size_t)N, k0 > 0);
                    }
                    continue;
                }
#endif
                for (int j = 0; j < np; ++j)
                    ukr(mr, xt, ldp, wb[j], kc, Y + (size_t)m0 * N + (size_t)(p0 + j) * 16, (size_t)N, k0 > 0);
            }
        }
    });
}

#if NCMM_X86
NCMM_AVX2 inline float dot128_avx2(const float* a, const float* b) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (int i = 0; i < 128; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    s0 = _mm256_add_ps(s0, s1);
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
    return _mm_cvtss_f32(h);
}
NCMM_AVX2 inline void axpy128_avx2(float a, const float* x, float* y) {
    const __m256 av = _mm256_set1_ps(a);
    for (int i = 0; i < 128; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(av, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
}
#endif

inline float dot_hd(const float* a, const float* b, int hd) {
#if NCMM_X86
    if (hd == 128 && g_avx2) return dot128_avx2(a, b);
#endif
    float s = 0;
    for (int i = 0; i < hd; ++i) s += a[i] * b[i];
    return s;
}

inline void axpy_hd(float a, const float* x, float* y, int hd) {
#if NCMM_X86
    if (hd == 128 && g_avx2) {
        axpy128_avx2(a, x, y);
        return;
    }
#endif
    for (int i = 0; i < hd; ++i) y[i] += a * x[i];
}

// O[N, H*hd] = softmax(Q K^T / sqrt(hd)) V per head; Q/K/V/O are token-major [N, H*hd].
inline void attention_cpu(Pool& pool, const float* Q, const float* K, const float* V, int N, int n_heads, int hd, float* O) {
    const float scale = 1.0f / std::sqrt((float)hd);
    const int H = n_heads;
    const int QB = 4;
    const int nqb = (N + QB - 1) / QB;
    pool.run(H * nqb, [&](int task, int) {
        static thread_local std::vector<float> sc;
        static thread_local std::vector<float> accv;
        sc.resize((size_t)N);
        accv.assign((size_t)hd, 0.f);
        const int h = task / nqb, qb = task % nqb;
        for (int i = qb * QB; i < std::min(N, qb * QB + QB); ++i) {
            const float* q = Q + (size_t)i * H * hd + (size_t)h * hd;
            float mx = -INFINITY;
            for (int j = 0; j < N; ++j) {
                const float* kj = K + (size_t)j * H * hd + (size_t)h * hd;
                const float s = dot_hd(q, kj, hd) * scale;
                sc[(size_t)j] = s;
                if (s > mx) mx = s;
            }
            double l = 0.0;
            for (int j = 0; j < N; ++j) {
                const float e = std::exp(sc[(size_t)j] - mx);
                sc[(size_t)j] = e;
                l += e;
            }
            const float il = (float)(1.0 / std::max(l, 1e-12));
            std::fill(accv.begin(), accv.end(), 0.f);
            for (int j = 0; j < N; ++j) {
                const float a = sc[(size_t)j] * il;
                const float* vj = V + (size_t)j * H * hd + (size_t)h * hd;
                axpy_hd(a, vj, accv.data(), hd);
            }
            float* o = O + (size_t)i * H * hd + (size_t)h * hd;
            std::memcpy(o, accv.data(), (size_t)hd * sizeof(float));
        }
    });
}

}  // namespace ncmm
