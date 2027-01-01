// Lonk 1 (c) juniorguardia83-cloud. IA_A 11.2 only, guarded by cpu_lab.py.
#include <stdint.h>
#include <math.h>
#include <string.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

enum { D=576, F=1536, H=72, KV=288, LIMIT=64 };

#if defined(__x86_64__)
__attribute__((target("avx512f,avx512bw,fma")))
#endif
void lonk_dot_v1(const float *x, const int8_t *w, const float *scale,
                 float *out, int n, int k) {
    // Reduction in FP32. Each output has exactly one scale.
    for (int i=0; i<n; ++i, w+=k) {
#if defined(__x86_64__)
        __m512 sums[4] = {0};
        for (int p=0; p<k; p+=64) {
            for (int t=0; t<4; ++t) {
                int j = p+16*t;
                __m128i bytes = _mm_loadu_si128((const __m128i *)(w+j));
                __m512 q = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes));
                sums[t] = _mm512_fmadd_ps(q, _mm512_loadu_ps(x+j), sums[t]);
            }
        }
        float sum = _mm512_reduce_add_ps(_mm512_add_ps(
            _mm512_add_ps(sums[0],sums[2]), _mm512_add_ps(sums[1],sums[3])));
#else
        float sum = 0;
        #pragma omp simd reduction(+:sum)
        for (int j=0; j<k; ++j) sum += x[j]*w[j];
#endif
        out[i] = sum*scale[i];
    }
}

static void linear(const void *const *p, const float *x, float *out, int n, int k) {
    lonk_dot_v1(x,p[0],p[1],out,n,k);
    const float *bias = p[2];
    for (int i=0; i<n; ++i) out[i] += bias[i];
}

static void norm(const float *x, const float *g, float *y) {
    float v = 0;
    for (int i=0; i<D; ++i) v += x[i]*x[i];
    float rms = sqrtf(v/D+1e-5f);
    for (int i=0; i<D; ++i) y[i] = x[i]/rms*g[i];
}

static void rotate(float *x, int n, const float *c, const float *s) {
    for (int i=0; i<n; i+=H)
        for (int j=0; j<H/2; ++j) {
            float a=x[i+j], b=x[i+j+H/2];
            x[i+j] = a*c[j]-b*s[j];
            x[i+j+H/2] = a*s[j]+b*c[j];
        }
}

static void attend(const float *q, const float *kv, int len, float *out) {
    // [time, K|V, 4, 72]. Each pair of query heads shares a KV head.
    for (int h=0; h<8; ++h) {
        float z[LIMIT], peak=-INFINITY, sum=0;
        const float *base=kv+(h/2)*H;
        for (int t=0; t<len; ++t) {
            float dot=0;
            for (int j=0; j<H; ++j) dot += q[h*H+j]*base[t*D+j];
            z[t]=dot/sqrtf(H);
            if (z[t]>peak) peak=z[t];
        }
        for (int t=0; t<len; ++t) sum += (z[t]=expf(z[t]-peak));
        float *y=out+h*H;
        memset(y,0,H*sizeof(float));
        for (int t=0; t<len; ++t) {
            float prob=z[t]/sum;
            for (int j=0; j<H; ++j) y[j] += prob*base[t*D+KV+j];
        }
    }
}

// 3 RMS scales, 8 triples of (INT8 matrix, channel scales, bias), cross KV.
void lonk_layer_v1(const void *const *p, float *x, float *cache, const float *c,
                   const float *s, int pos, int len) {
    float y[D], q[D], a[D], gate[F], up[F];
    float *slot=cache+pos*D;
    norm(x,p[0],y);
    linear(p+3,y,q,D,D);
    linear(p+6,y,slot,D,D);
    rotate(q,D,c,s);
    rotate(slot,KV,c,s);
    attend(q,cache,pos+1,a);
    linear(p+9,a,y,D,D);
    for (int j=0; j<D; ++j) x[j]+=y[j];
    norm(x,p[1],y);
    linear(p+12,y,q,D,D);
    attend(q,p[27],len,a);
    linear(p+15,a,y,D,D);
    for (int j=0; j<D; ++j) x[j]+=y[j];
    norm(x,p[2],y);
    linear(p+18,y,gate,F,D);
    linear(p+21,y,up,F,D);
    for (int j=0; j<F; ++j) gate[j]=up[j]*(gate[j]/(1.f+expf(-gate[j])));
    linear(p+24,gate,y,D,F);
    for (int j=0; j<D; ++j) x[j]+=y[j];
}
