// Lonk 1 (c) juniorguardia83-cloud. Experimental, row-major, K multiple of 64.
#include <stdint.h>
#include <math.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#include <sys/auxv.h>
#include <asm/hwcap.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

// Never issue optional instructions before checking the current CPU.
int lonk_isa(void) {
#if defined(__aarch64__)
    unsigned long caps = getauxval(AT_HWCAP);
    if (!(caps & HWCAP_ASIMD)) return 0;
    if (!(caps & HWCAP_ASIMDDP)) return 1;
    return (getauxval(AT_HWCAP2) & HWCAP2_I8MM) ? 3 : 2;
#elif defined(__x86_64__)
    if (__builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512bw"))
        return 4;
#endif
    return 0;
}

#if defined(__x86_64__)
__attribute__((target("avx512f,avx512bw,fma")))
#endif
void lonk_mv(const float *x, const int8_t *w, const float *s, float *out, int n, int k) {
    for (int j = 0; j < n; ++j) {
        float acc = 0;
        #pragma omp simd reduction(+:acc)
        for (int p = 0; p < k; ++p)
            acc += x[p] * ((float)w[j*k+p] * s[j]);
        out[j] = acc;
    }
}

int lonk_quant(const float *x, int8_t *q, float *scale, int m, int k) {
    for (int i = 0; i < m; ++i) {
        float peak = 0;
        for (int p = 0; p < k; ++p) {
            float a = fabsf(x[i*k+p]);
            if (!isfinite(a)) return 0;
            if (a > peak) peak = a;
        }
        float step = peak ? peak / 127.f : 1.f;
        if (step < 0x1p-126f) return 0;
        scale[i] = step;
        #pragma omp simd
        for (int p = 0; p < k; ++p)
            q[i*k+p] = (int8_t)nearbyintf(x[i*k+p] / step);
    }
    return 1;
}

#if defined(__aarch64__)
__attribute__((target("+dotprod")))
static int dot(const int8_t *a, const int8_t *b, int k) {
    int32x4_t v = vdupq_n_s32(0), u = v;
    for (int p = 0; p < k; p += 32) {
        v = vdotq_s32(v, vld1q_s8(a+p), vld1q_s8(b+p));
        u = vdotq_s32(u, vld1q_s8(a+p+16), vld1q_s8(b+p+16));
    }
    return vaddvq_s32(vaddq_s32(v,u));
}

// SMMLA consumes two adjacent rows of A and two output channels of W.
__attribute__((target("+i8mm")))
static void pair_mm(const int8_t *a, const int8_t *w, int32_t *y, int n, int k) {
    for (int j = 0; j < n; j += 2) {
        int32x4_t acc = vdupq_n_s32(0);
        for (int p = 0; p < k; p += 8) {
            const int8_t *b = w + j*k + p;
            acc = vmmlaq_s32(acc, vcombine_s8(vld1_s8(a+p),vld1_s8(a+p+k)),
                             vcombine_s8(vld1_s8(b),vld1_s8(b+k)));
        }
        vst1_s32(y+j, vget_low_s32(acc));
        vst1_s32(y+n+j, vget_high_s32(acc));
    }
}
#elif defined(__x86_64__)
// Four tokens share each weight load. Shift signed activations for VPDPBUSD.
__attribute__((target("avx512vnni,avx512bw")))
static void vnni(const int8_t *a, const int8_t *w, int32_t *y, int m, int n, int k,
                 const int32_t *correction) {
    const __m512i sign = _mm512_set1_epi8(-128);
    for (int i = 0; i < m; i += 4) {
        int rows = m-i < 4 ? m-i : 4;
        for (int j = 0; j < n; ++j) {
            __m512i sum[4] = {0};
            for (int p = 0; p < k; p += 64) {
                __m512i b = _mm512_loadu_si512(w+j*k+p);
                for (int r = 0; r < rows; ++r) {
                    __m512i x = _mm512_loadu_si512(a+(i+r)*k+p);
                    sum[r] = _mm512_dpbusd_epi32(sum[r], _mm512_xor_si512(x,sign), b);
                }
            }
            for (int r = 0; r < rows; ++r)
                y[(i+r)*n+j] = _mm512_reduce_add_epi32(sum[r]) - correction[j];
        }
    }
}
#endif

void lonk_mm(const int8_t *a, const int8_t *w, const float *sx, const float *sw,
             const int32_t *correction, float *out, int m, int n, int k, int isa) {
    // Bounded scratch, four rows per block. Python checks n <= 5636.
    int32_t y[4*5636];
    for (int i = 0; i < m; i += 4) {
        int rows = m-i < 4 ? m-i : 4;
#if defined(__x86_64__)
        (void)isa;
        vnni(a+i*k,w,y,rows,n,k,correction);
#else
        (void)correction;
        int r = 0;
#if defined(__aarch64__)
        if (isa == 3 && !(n % 2))
            for (; r+1 < rows; r += 2) pair_mm(a+(i+r)*k,w,y+r*n,n,k);
#endif
        for (; r < rows; ++r) {
            for (int j = 0; j < n; ++j) {
#if defined(__aarch64__)
                if (isa >= 2) {
                    y[r*n+j] = dot(a+(i+r)*k,w+j*k,k);
                    continue;
                }
#endif
                int32_t v = 0;
                #pragma omp simd reduction(+:v)
                for (int p = 0; p < k; ++p) v += a[(i+r)*k+p] * w[j*k+p];
                y[r*n+j] = v;
            }
        }
#endif
        for (int t = 0; t < rows; ++t) {
            #pragma omp simd
            for (int j = 0; j < n; ++j)
                out[(i+t)*n+j] = (float)y[t*n+j] * sx[i+t] * sw[j];
        }
    }
}
