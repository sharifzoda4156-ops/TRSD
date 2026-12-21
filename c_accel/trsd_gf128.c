/*
 * Optional C99 accelerator for GF(2^128) = F_2[Z]/(Z^128 + Z^7 + Z^2 + Z + 1)
 * arithmetic and grouped trilinear contractions in TRSD v0.2 TZK1 prototype.
 *
 * Build (portable C99, any architecture):
 *     gcc -O3 -std=c99 -shared -fPIC c_accel/trsd_gf128.c -o c_accel/libtrsd_gf128_portable.so
 *
 * Build (x86_64 with hardware PCLMULQDQ):
 *     gcc -O3 -std=c99 -shared -fPIC -mpclmul -msse4.1 c_accel/trsd_gf128.c -o c_accel/libtrsd_gf128_pclmul.so
 *
 * NOTE: Research prototype only; not hardened against side-channel attacks.
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

#if defined(__x86_64__) && defined(__PCLMUL__)
#include <wmmintrin.h>
#define TRSD_USE_PCLMUL 1
#else
#define TRSD_USE_PCLMUL 0
#endif

typedef struct {
    uint64_t lo;
    uint64_t hi;
} gf128_t;

const char *trsd_gf128_backend_name(void) {
#if TRSD_USE_PCLMUL
    return "c99-pclmulqdq";
#else
    return "c99-portable";
#endif
}

static inline gf128_t gf128_reduce256(uint64_t r0, uint64_t r1, uint64_t r2, uint64_t r3) {
    /* Reduce (r0 + r1*Z^64 + r2*Z^128 + r3*Z^192) mod (Z^128 + Z^7 + Z^2 + Z + 1). */
    uint64_t ovf = (r3 >> 63) ^ (r3 >> 62) ^ (r3 >> 57);
    gf128_t out;
    out.lo = r0 ^ r2 ^ (r2 << 1) ^ (r2 << 2) ^ (r2 << 7)
                ^ ovf ^ (ovf << 1) ^ (ovf << 2) ^ (ovf << 7);
    out.hi = r1 ^ r3 ^ (r3 << 1) ^ (r3 << 2) ^ (r3 << 7)
                ^ (r2 >> 63) ^ (r2 >> 62) ^ (r2 >> 57);
    return out;
}

#if TRSD_USE_PCLMUL

static inline gf128_t gf128_mul_inline(gf128_t a, gf128_t b) {
    __m128i va = _mm_set_epi64x((long long)a.hi, (long long)a.lo);
    __m128i vb = _mm_set_epi64x((long long)b.hi, (long long)b.lo);

    __m128i p00 = _mm_clmulepi64_si128(va, vb, 0x00);
    __m128i p11 = _mm_clmulepi64_si128(va, vb, 0x11);
    __m128i p01 = _mm_clmulepi64_si128(va, vb, 0x01);
    __m128i p10 = _mm_clmulepi64_si128(va, vb, 0x10);
    __m128i mid = _mm_xor_si128(p01, p10);

    uint64_t r0 = (uint64_t)_mm_cvtsi128_si64(p00);
    uint64_t r1 = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(p00, 8))
                ^ (uint64_t)_mm_cvtsi128_si64(mid);
    uint64_t r2 = (uint64_t)_mm_cvtsi128_si64(p11)
                ^ (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(mid, 8));
    uint64_t r3 = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(p11, 8));
    return gf128_reduce256(r0, r1, r2, r3);
}

#else

/* Portable 64x64 -> 128-bit carry-less multiplication in pure C99. */
static inline void clmul64(uint64_t a, uint64_t b, uint64_t *lo, uint64_t *hi) {
    uint64_t r_lo = 0;
    uint64_t r_hi = 0;
    for (int i = 0; i < 64; i++) {
        uint64_t mask = (uint64_t)(-((int64_t)((b >> i) & 1ULL)));
        uint64_t am = a & mask;
        r_lo ^= (am << i);
        if (i > 0) {
            r_hi ^= (am >> (64 - i));
        }
    }
    *lo = r_lo;
    *hi = r_hi;
}

static inline gf128_t gf128_mul_inline(gf128_t a, gf128_t b) {
    uint64_t p00_lo, p00_hi, p11_lo, p11_hi, m_lo, m_hi;
    /* Karatsuba: 3 carry-less 64x64 muls instead of 4. */
    clmul64(a.lo, b.lo, &p00_lo, &p00_hi);
    clmul64(a.hi, b.hi, &p11_lo, &p11_hi);
    clmul64(a.lo ^ a.hi, b.lo ^ b.hi, &m_lo, &m_hi);
    uint64_t mid_lo = m_lo ^ p00_lo ^ p11_lo;
    uint64_t mid_hi = m_hi ^ p00_hi ^ p11_hi;

    uint64_t r0 = p00_lo;
    uint64_t r1 = p00_hi ^ mid_lo;
    uint64_t r2 = p11_lo ^ mid_hi;
    uint64_t r3 = p11_hi;
    return gf128_reduce256(r0, r1, r2, r3);
}

#endif

void trsd_gf128_mul(
    uint64_t a_lo, uint64_t a_hi,
    uint64_t b_lo, uint64_t b_hi,
    uint64_t *out_lo, uint64_t *out_hi
) {
    gf128_t a = {a_lo, a_hi};
    gf128_t b = {b_lo, b_hi};
    gf128_t c = gf128_mul_inline(a, b);
    *out_lo = c.lo;
    *out_hi = c.hi;
}

/*
 * Fold m rows of A (each n^3 bytes of GF(16) values 0..15) by gamma[0..m-1] in GF(2^128)
 * into C[0..n^3-1], and compute y_tilde = sum_l gamma[l] * emb(y[l]).
 */
void trsd_fold_public_tensor(
    int n3,
    int m,
    const uint8_t *A_flat,
    const uint8_t *y_vec,
    const uint64_t *gamma_lo,
    const uint64_t *gamma_hi,
    const uint64_t *emb_lo,
    const uint64_t *emb_hi,
    uint64_t *C_lo,
    uint64_t *C_hi,
    uint64_t *y_tilde_lo,
    uint64_t *y_tilde_hi
) {
    for (int idx = 0; idx < n3; idx++) {
        C_lo[idx] = 0;
        C_hi[idx] = 0;
    }
    gf128_t yt = {0, 0};
    gf128_t e2 = {emb_lo[2], emb_hi[2]};
    gf128_t e4 = {emb_lo[4], emb_hi[4]};
    gf128_t e8 = {emb_lo[8], emb_hi[8]};

    for (int l = 0; l < m; l++) {
        gf128_t g = {gamma_lo[l], gamma_hi[l]};
        if ((g.lo | g.hi) == 0) {
            continue;
        }
        gf128_t g1 = gf128_mul_inline(g, e2);
        gf128_t g2 = gf128_mul_inline(g, e4);
        gf128_t g3 = gf128_mul_inline(g, e8);
        gf128_t tbl[16];
        tbl[0].lo = 0; tbl[0].hi = 0;
        for (int x = 1; x < 16; x++) {
            uint64_t lo = 0, hi = 0;
            if (x & 1) { lo ^= g.lo;  hi ^= g.hi; }
            if (x & 2) { lo ^= g1.lo; hi ^= g1.hi; }
            if (x & 4) { lo ^= g2.lo; hi ^= g2.hi; }
            if (x & 8) { lo ^= g3.lo; hi ^= g3.hi; }
            tbl[x].lo = lo;
            tbl[x].hi = hi;
        }
        uint8_t yl = y_vec[l];
        if (yl) {
            yt.lo ^= tbl[yl].lo;
            yt.hi ^= tbl[yl].hi;
        }
        const uint8_t *row = A_flat + ((size_t)l * (size_t)n3);
        for (int idx = 0; idx < n3; idx++) {
            uint8_t av = row[idx];
            if (av) {
                C_lo[idx] ^= tbl[av].lo;
                C_hi[idx] ^= tbl[av].hi;
            }
        }
    }
    *y_tilde_lo = yt.lo;
    *y_tilde_hi = yt.hi;
}

static gf128_t eval_bilinear(int n, const gf128_t *Z, const gf128_t *lhs, const gf128_t *rhs) {
    gf128_t tot = {0, 0};
    for (int i = 0; i < n; i++) {
        gf128_t li = lhs[i];
        if ((li.lo | li.hi) == 0) continue;
        gf128_t si = {0, 0};
        const gf128_t *zi = Z + ((size_t)i * (size_t)n);
        for (int j = 0; j < n; j++) {
            gf128_t rj = rhs[j];
            if ((rj.lo | rj.hi) && (zi[j].lo | zi[j].hi)) {
                gf128_t prod = gf128_mul_inline(rj, zi[j]);
                si.lo ^= prod.lo;
                si.hi ^= prod.hi;
            }
        }
        if (si.lo | si.hi) {
            gf128_t prod = gf128_mul_inline(li, si);
            tot.lo ^= prod.lo;
            tot.hi ^= prod.hi;
        }
    }
    return tot;
}

/*
 * Grouped k-contraction prover evaluation of (A0, A1, A2) for Direct Degree-3 QuickSilver.
 */
void trsd_prover_deg3_coeffs(
    const uint64_t *C_lo,
    const uint64_t *C_hi,
    int n,
    int R,
    const uint8_t *w_flat,
    const uint64_t *V_lo,
    const uint64_t *V_hi,
    const uint64_t *emb_lo,
    const uint64_t *emb_hi,
    uint64_t *out_a_lo,
    uint64_t *out_a_hi
) {
    int n2 = n * n;
    gf128_t *Z0 = (gf128_t *)malloc((size_t)n2 * sizeof(gf128_t));
    gf128_t *Z1 = (gf128_t *)malloc((size_t)n2 * sizeof(gf128_t));
    gf128_t *u_ext = (gf128_t *)malloc((size_t)n * sizeof(gf128_t));
    gf128_t *v_ext = (gf128_t *)malloc((size_t)n * sizeof(gf128_t));
    gf128_t *w_ext = (gf128_t *)malloc((size_t)n * sizeof(gf128_t));
    gf128_t *Vu = (gf128_t *)malloc((size_t)n * sizeof(gf128_t));
    gf128_t *Vv = (gf128_t *)malloc((size_t)n * sizeof(gf128_t));
    gf128_t *Vw = (gf128_t *)malloc((size_t)n * sizeof(gf128_t));

    gf128_t A0 = {0, 0}, A1 = {0, 0}, A2 = {0, 0};

    for (int a = 0; a < R; a++) {
        int off = a * 3 * n;
        for (int i = 0; i < n; i++) {
            uint8_t uq = w_flat[off + i];
            uint8_t vq = w_flat[off + n + i];
            uint8_t wq = w_flat[off + 2 * n + i];
            u_ext[i].lo = emb_lo[uq]; u_ext[i].hi = emb_hi[uq];
            v_ext[i].lo = emb_lo[vq]; v_ext[i].hi = emb_hi[vq];
            w_ext[i].lo = emb_lo[wq]; w_ext[i].hi = emb_hi[wq];
            Vu[i].lo = V_lo[off + i];         Vu[i].hi = V_hi[off + i];
            Vv[i].lo = V_lo[off + n + i];     Vv[i].hi = V_hi[off + n + i];
            Vw[i].lo = V_lo[off + 2 * n + i]; Vw[i].hi = V_hi[off + 2 * n + i];
        }
        for (int i = 0; i < n; i++) {
            int base_i = i * n2;
            for (int j = 0; j < n; j++) {
                gf128_t s0 = {0, 0}, s1 = {0, 0};
                int base_ij = base_i + j * n;
                for (int k = 0; k < n; k++) {
                    gf128_t c_ijk = {C_lo[base_ij + k], C_hi[base_ij + k]};
                    if ((c_ijk.lo | c_ijk.hi) == 0) continue;
                    if (Vw[k].lo | Vw[k].hi) {
                        gf128_t p0 = gf128_mul_inline(c_ijk, Vw[k]);
                        s0.lo ^= p0.lo; s0.hi ^= p0.hi;
                    }
                    if (w_ext[k].lo | w_ext[k].hi) {
                        gf128_t p1 = gf128_mul_inline(c_ijk, w_ext[k]);
                        s1.lo ^= p1.lo; s1.hi ^= p1.hi;
                    }
                }
                Z0[i * n + j] = s0;
                Z1[i * n + j] = s1;
            }
        }
        gf128_t t;
        t = eval_bilinear(n, Z0, Vu, Vv);    A0.lo ^= t.lo; A0.hi ^= t.hi;
        t = eval_bilinear(n, Z0, u_ext, Vv); A1.lo ^= t.lo; A1.hi ^= t.hi;
        t = eval_bilinear(n, Z0, Vu, v_ext); A1.lo ^= t.lo; A1.hi ^= t.hi;
        t = eval_bilinear(n, Z1, Vu, Vv);    A1.lo ^= t.lo; A1.hi ^= t.hi;
        t = eval_bilinear(n, Z0, u_ext, v_ext); A2.lo ^= t.lo; A2.hi ^= t.hi;
        t = eval_bilinear(n, Z1, u_ext, Vv); A2.lo ^= t.lo; A2.hi ^= t.hi;
        t = eval_bilinear(n, Z1, Vu, v_ext); A2.lo ^= t.lo; A2.hi ^= t.hi;
    }

    out_a_lo[0] = A0.lo; out_a_hi[0] = A0.hi;
    out_a_lo[1] = A1.lo; out_a_hi[1] = A1.hi;
    out_a_lo[2] = A2.lo; out_a_hi[2] = A2.hi;

    free(Z0); free(Z1); free(u_ext); free(v_ext); free(w_ext);
    free(Vu); free(Vv); free(Vw);
}

/*
 * Verifier evaluation of F_C(Q_wit) = sum_{a=0}^{R-1} C(Qu_a, Qv_a, Qw_a) in GF(2^128).
 */
void trsd_verifier_fc_q(
    const uint64_t *C_lo,
    const uint64_t *C_hi,
    int n,
    int R,
    const uint64_t *Q_lo,
    const uint64_t *Q_hi,
    uint64_t *out_lo,
    uint64_t *out_hi
) {
    int n2 = n * n;
    gf128_t total = {0, 0};
    for (int a = 0; a < R; a++) {
        int off = a * 3 * n;
        for (int i = 0; i < n; i++) {
            gf128_t ui = {Q_lo[off + i], Q_hi[off + i]};
            if ((ui.lo | ui.hi) == 0) continue;
            gf128_t si = {0, 0};
            int base_i = i * n2;
            for (int j = 0; j < n; j++) {
                gf128_t vj = {Q_lo[off + n + j], Q_hi[off + n + j]};
                if ((vj.lo | vj.hi) == 0) continue;
                gf128_t sj = {0, 0};
                int base_ij = base_i + j * n;
                for (int k = 0; k < n; k++) {
                    gf128_t wk = {Q_lo[off + 2 * n + k], Q_hi[off + 2 * n + k]};
                    if ((wk.lo | wk.hi) == 0) continue;
                    gf128_t c_ijk = {C_lo[base_ij + k], C_hi[base_ij + k]};
                    if (c_ijk.lo | c_ijk.hi) {
                        gf128_t p = gf128_mul_inline(c_ijk, wk);
                        sj.lo ^= p.lo; sj.hi ^= p.hi;
                    }
                }
                if (sj.lo | sj.hi) {
                    gf128_t p = gf128_mul_inline(vj, sj);
                    si.lo ^= p.lo; si.hi ^= p.hi;
                }
            }
            if (si.lo | si.hi) {
                gf128_t p = gf128_mul_inline(ui, si);
                total.lo ^= p.lo; total.hi ^= p.hi;
            }
        }
    }
    *out_lo = total.lo;
    *out_hi = total.hi;
}
