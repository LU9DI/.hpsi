/* Kernel direto OWQ 0,5% + RVQ hier4 (matvec de decode, batch=1).
 *
 * Le o artefato como ele e: indices RVQ uint8 (reempacotados em
 * prepare() para (rows, vetores, 4 estagios), mesmos bytes), escalas
 * hier4 empacotadas (row_rms FP32 runtime + nibbles razao 4 bits),
 * LUT por token/estagio/vetor construida em C (owq_build_lut) a partir
 * dos codebooks, e colunas salientes BF16 exatas. Nenhum peso denso
 * (rows x cols) e materializado: dense=0.
 *
 * Matematica (identica a decode_owq(art) @ x):
 *   x_rot = RHT(x com salientes zeradas)      [Python, por token]
 *   LUT[s][v][e] = <codebook[s][e], x_rot[8v:8v+8]>   [C]
 *   y[r] = sum_bloco32 escala[r][bloco] *
 *            sum_{v no bloco} sum_s LUT[s][v][idx[r][v][s]]
 *          + sum_j sal_bf16[r][j] * x[sal_ids[j]]
 * Zerar as salientes antes da RHT faz a parte RVQ contribuir so com as
 * colunas nao-salientes da base; as salientes entram exatas no termo
 * final. Vale para override, residual e hier4 (mesmo decode).
 */
#include <stdint.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

void owq_rvq_matvec(const uint8_t *idx_packed, /* (rows, vpr, 4) */
                    const uint8_t *nibbles,    /* (rows, blocos/2) */
                    const float *row_rms,      /* (rows,) */
                    const float *factors,      /* 15: 2^((q-7)*0,2) */
                    const float *lut,          /* (4, vpr, 256) */
                    const uint16_t *sal_bf16,  /* (rows, k) */
                    const float *x_sal,        /* (k,) */
                    float *out,                /* (rows,) */
                    int rows, int cols, int k, int threads) {
    const int vpr = cols / 8;
    const int blocks = cols / 32;
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < rows; r++) {
        const uint8_t *idx_row = idx_packed + (size_t)r * vpr * 4;
        const uint8_t *nib_row = nibbles + (size_t)r * (blocks / 2);
        const float rms = row_rms[r];
        /* 4 acumuladores parciais: quebra a cadeia de dependencia do
         * gather+add escalar (latencia L2/L3 da LUT) */
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int b = 0; b < blocks; b++) {
            const uint8_t packed = nib_row[b >> 1];
            const int q = (b & 1) ? (packed >> 4) : (packed & 0x0F);
            float bs0 = 0.0f, bs1 = 0.0f, bs2 = 0.0f, bs3 = 0.0f;
            for (int vv = 0; vv < 4; vv++) {
                const int v = b * 4 + vv;
                const uint8_t *ix = idx_row + (size_t)v * 4;
                const float g0 = lut[((size_t)0 * vpr + v) * 256 + ix[0]];
                const float g1 = lut[((size_t)1 * vpr + v) * 256 + ix[1]];
                const float g2 = lut[((size_t)2 * vpr + v) * 256 + ix[2]];
                const float g3 = lut[((size_t)3 * vpr + v) * 256 + ix[3]];
                if (vv == 0) bs0 = g0 + g1 + g2 + g3;
                else if (vv == 1) bs1 = g0 + g1 + g2 + g3;
                else if (vv == 2) bs2 = g0 + g1 + g2 + g3;
                else bs3 = g0 + g1 + g2 + g3;
            }
            const float block_sum = (bs0 + bs1) + (bs2 + bs3);
            const float term = rms * factors[q] * block_sum;
            if ((b & 3) == 0) acc0 += term;
            else if ((b & 3) == 1) acc1 += term;
            else if ((b & 3) == 2) acc2 += term;
            else acc3 += term;
        }
        float acc = (acc0 + acc1) + (acc2 + acc3);
        const uint16_t *sal_row = sal_bf16 + (size_t)r * k;
        for (int j = 0; j < k; j++) {
            const uint32_t bits = ((uint32_t)sal_row[j]) << 16;
            float v;
            memcpy(&v, &bits, sizeof(v)); /* BF16 -> FP32 exato */
            acc += v * x_sal[j];
        }
        out[r] = acc;
    }
}

/* Variante codebook-dot: sem LUT. Por vetor dim-8, soma os 4 vetores
 * de codebook (4x256x8 FP32 = 32 KB, cabe em L1/L2) e faz dot com o
 * segmento de x_rot. Mais FMA que a LUT (4x por peso), mas loads
 * contiguos de 32 B em tabela pequena vs gather escalar em LUT de
 * MBs. x_rot ja vem com salientes zeradas + RHT (Python). */
void owq_rvq_matvec_cb(const uint8_t *idx_packed,
                       const uint8_t *nibbles,
                       const float *row_rms,
                       const float *factors,
                       const float *codebooks, /* (4,256,8) */
                       const float *x_rot,     /* (cols,) */
                       const uint16_t *sal_bf16,
                       const float *x_sal,
                       float *out,
                       int rows, int cols, int k, int threads) {
    const int vpr = cols / 8;
    const int blocks = cols / 32;
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < rows; r++) {
        const uint8_t *idx_row = idx_packed + (size_t)r * vpr * 4;
        const uint8_t *nib_row = nibbles + (size_t)r * (blocks / 2);
        const float rms = row_rms[r];
        float acc = 0.0f;
        for (int b = 0; b < blocks; b++) {
            const uint8_t packed = nib_row[b >> 1];
            const int q = (b & 1) ? (packed >> 4) : (packed & 0x0F);
            float block_sum = 0.0f;
            for (int vv = 0; vv < 4; vv++) {
                const int v = b * 4 + vv;
                const uint8_t *ix = idx_row + (size_t)v * 4;
                const float *c0 = codebooks + ((size_t)0 * 256 + ix[0]) * 8;
                const float *c1 = codebooks + ((size_t)1 * 256 + ix[1]) * 8;
                const float *c2 = codebooks + ((size_t)2 * 256 + ix[2]) * 8;
                const float *c3 = codebooks + ((size_t)3 * 256 + ix[3]) * 8;
                const float *xs = x_rot + (size_t)v * 8;
                float p0 = (c0[0] + c1[0] + c2[0] + c3[0]) * xs[0]
                         + (c0[1] + c1[1] + c2[1] + c3[1]) * xs[1];
                float p1 = (c0[2] + c1[2] + c2[2] + c3[2]) * xs[2]
                         + (c0[3] + c1[3] + c2[3] + c3[3]) * xs[3];
                float p2 = (c0[4] + c1[4] + c2[4] + c3[4]) * xs[4]
                         + (c0[5] + c1[5] + c2[5] + c3[5]) * xs[5];
                float p3 = (c0[6] + c1[6] + c2[6] + c3[6]) * xs[6]
                         + (c0[7] + c1[7] + c2[7] + c3[7]) * xs[7];
                block_sum += (p0 + p1) + (p2 + p3);
            }
            acc += rms * factors[q] * block_sum;
        }
        const uint16_t *sal_row = sal_bf16 + (size_t)r * k;
        for (int j = 0; j < k; j++) {
            const uint32_t bits = ((uint32_t)sal_row[j]) << 16;
            float v;
            memcpy(&v, &bits, sizeof(v));
            acc += v * x_sal[j];
        }
        out[r] = acc;
    }
}

/* Constrói LUT[s][v][e] = <codebook[s][e], x_rot[8v:8v+8]> vetorizando
 * sobre e (codebooks transpostos (4,8,256) em prepare()). Evita o
 * matmul skinny do numpy/BLAS, medido ~5 ms/matriz nesta VM. */
void owq_build_lut(const float *restrict codebooks_t, /* (4,8,256) */
                   const float *restrict x_rot,       /* (vpr*8,) */
                   float *restrict lut,               /* (4,vpr,256) */
                   int vpr, int threads) {
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#pragma omp parallel for schedule(static) collapse(2)
#endif
    for (int s = 0; s < 4; s++) {
        for (int v = 0; v < vpr; v++) {
            float *out = lut + ((size_t)s * vpr + v) * 256;
            const float *seg = x_rot + (size_t)v * 8;
            const float *cb = codebooks_t + (size_t)s * 8 * 256;
            for (int e = 0; e < 256; e++) out[e] = cb[e] * seg[0];
            for (int d = 1; d < 8; d++) {
                const float sd = seg[d];
                const float *cbd = cb + (size_t)d * 256;
                for (int e = 0; e < 256; e++) out[e] += cbd[e] * sd;
            }
        }
    }
}
