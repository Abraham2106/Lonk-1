// Lonk 1 (c) juniorguardia83-cloud
// One row scale per output channel. FP32 rounding precedes the BLAS reduction.
#include <stdint.h>
#include <stddef.h>

void lonk_unpack_v1(const int8_t *restrict q, const float *restrict scales,
                    float *restrict out, size_t rows, size_t width) {
    for (size_t i = 0; i < rows; ++i) {
        const float s = scales[i];
        for (size_t j = 0; j < width; ++j)
            out[i * width + j] = (float)q[i * width + j] * s;
    }
}
