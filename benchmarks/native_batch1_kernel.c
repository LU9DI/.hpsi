/* Feature 029 (research, benchmarks/): native batch=1 additive lookup.
 *
 * Same representation and rate as hpsi.codec.additive_lookup_kernel
 * (uint8 codes in transposed (stages, groups, m) layout, fp16
 * codebooks (stages, K, dim)); no format change, no dense weight
 * materialization. Per (stage, group) it builds the K-entry
 * partial-product table table[k] = center[k] . x_group and gathers
 * y[i] += table[codes[stage, group, i]]. Extra memory beyond the
 * inputs/output is one table (K floats) plus one stage of centers
 * converted to fp32 (K*dim floats) -- independent of m*n.
 *
 * Single-threaded on purpose: an OpenMP row-block variant measured
 * slower on the shared VM (table recomputation per block plus
 * contention); see benchmarks/results/feature029.md.
 *
 * Returns 0 on success, nonzero on invalid arguments (never writes
 * a partial result presented as success: y is only touched after
 * all argument checks pass).
 */
#include <stdint.h>
#include <string.h>

#define HPSI_MAX_K 256
#define HPSI_MAX_DIM 32

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign; /* zero */
        } else {
            /* subnormal: normalize */
            exp = 1;
            while ((frac & 0x400u) == 0) { frac <<= 1; exp--; }
            frac &= 0x3ffu;
            bits = sign | ((exp + 112u) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (frac << 13); /* inf / nan */
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof out);
    return out;
}

int hpsi_additive_lookup_batch1(const uint8_t *codes_t,
                                const uint16_t *centers_f16,
                                const float *x, float *y,
                                int m, int groups, int stages,
                                int k, int dim) {
    if (!codes_t || !centers_f16 || !x || !y) return 1;
    if (m <= 0 || groups <= 0 || stages <= 0) return 2;
    if (k <= 0 || k > HPSI_MAX_K || dim <= 0 || dim > HPSI_MAX_DIM)
        return 3;

    float centers[HPSI_MAX_K * HPSI_MAX_DIM];
    float table[HPSI_MAX_K];
    memset(y, 0, (size_t)m * sizeof(float));

    for (int s = 0; s < stages; s++) {
        const uint16_t *src = centers_f16 + (size_t)s * k * dim;
        for (int i = 0; i < k * dim; i++) centers[i] = f16_to_f32(src[i]);
        for (int g = 0; g < groups; g++) {
            const float *xg = x + (size_t)g * dim;
            for (int kk = 0; kk < k; kk++) {
                const float *c = centers + (size_t)kk * dim;
                float acc = 0.0f;
                for (int d = 0; d < dim; d++) acc += c[d] * xg[d];
                table[kk] = acc;
            }
            const uint8_t *cd = codes_t + ((size_t)s * groups + g) * m;
            for (int i = 0; i < m; i++) y[i] += table[cd[i]];
        }
    }
    return 0;
}
