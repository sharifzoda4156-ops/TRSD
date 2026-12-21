/*
 * Self-contained C99 constant-time engine for TRSD v0.2 TZK2
 * (Interleaved One-Tree BAVC + AES-128-CTR/MMO + Direct Degree-3 VOLEitH).
 *
 * Security & engineering properties:
 *   - Constant-time secret handling:
 *       * Hardware x86_64 path (__AES__ + __PCLMUL__): AES-NI + PCLMULQDQ.
 *       * Portable C99 fallback: 4-block uint64_t bitsliced AES-128 using the
 *         Boyar-Peralta (2010) tower-field S-box circuit — ZERO S-box / T-table
 *         lookup arrays anywhere in this file, ZERO secret-dependent branches.
 *       * Branchless GF(16) -> GF(2^128) embedding (`ct_gf16_emb`) via 4 masked
 *         XORs and branchless F_2-linear bit-plane assembly.
 *       * Unconditional degree-3 contraction in `prover_deg3_coeffs` (no early
 *         zero-skips on secret witness/VOLE values).
 *       * Explicit `volatile` zeroization (`ct_memzero`) of all secret buffers
 *         before returning from `trsd_tzk2_prove`.
 *   - Self-contained SHAKE-256 (scalar 64-bit C99 + optional 4-way AVX2 Keccak-f[1600]).
 *   - Produces 100% bit-for-bit identical proofs to the Python stdlib reference
 *     (`src/trsd_zk_v2.py`) for identical inputs and `salt`.
 *
 * Build examples:
 *   Portable constant-time C99:
 *     gcc -O3 -std=c99 -Wall -Wextra -Werror -shared -fPIC \
 *         c_accel/trsd_tzk2.c -o c_accel/libtrsd_tzk2_portable.so
 *   x86_64 hardware-accelerated (AES-NI + PCLMULQDQ + AVX2):
 *     gcc -O3 -std=c99 -Wall -Wextra -Werror -maes -mpclmul -msse4.1 -mavx2 \
 *         -shared -fPIC c_accel/trsd_tzk2.c -o c_accel/libtrsd_tzk2_aesni.so
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__AES__) || defined(__PCLMUL__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__AES__)
#include <wmmintrin.h>
#endif
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
#include <arm_neon.h>
#endif

/*
 * T45: ctgrind-style audit hook (Valgrind memcheck). Only compiled with -DTRSD_CTGRIND.
 * Secret inputs are marked UNDEFINED by the harness; memcheck then reports every branch
 * and every memory index that depends on a secret. CT_DECLASSIFY marks a value DEFINED
 * where the protocol makes it public by design (commitment/hash outputs, masked witness,
 * proof bytes). Every declassification point is listed in docs/T45.md. In normal builds
 * the macro expands to nothing.
 */
#ifdef TRSD_CTGRIND
#include <valgrind/memcheck.h>
#define CT_DECLASSIFY(p, n) VALGRIND_MAKE_MEM_DEFINED((p), (n))
#else
#define CT_DECLASSIFY(p, n) ((void)0)
#endif

/* ========================================================================= */
/* 0. Common utilities & secure zeroization                                  */
/* ========================================================================= */

static void ct_memzero(void *ptr, size_t len) {
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    while (len > 0U && (((uintptr_t)p & 7U) != 0U)) {
        *p++ = 0U;
        len--;
    }
    volatile uint64_t *pw = (volatile uint64_t *)p;
    while (len >= 8U) {
        *pw++ = 0ULL;
        len -= 8U;
    }
    p = (volatile uint8_t *)pw;
    while (len--) {
        *p++ = 0U;
    }
}

/* Constant-time 0/1 bit -> 0 / ~0ULL mask with compiler value barrier */
static inline uint64_t ct_mask64_bit(uint64_t bit) {
    uint64_t m = -(bit & 1ULL);
#if defined(__GNUC__) || defined(__clang__)
    __asm__ __volatile__("" : "+r"(m));
#else
    volatile uint64_t vm = m;
    m = vm;
#endif
    return m;
}

static inline int ct_memcmp_eq(const uint8_t *a, const uint8_t *b, size_t len) {
    uint64_t diff = 0ULL;
    for (size_t i = 0; i < len; i++) {
        diff |= (uint64_t)(a[i] ^ b[i]);
    }
    uint64_t nz = (diff | (uint64_t)(-(int64_t)diff)) >> 63;
    return (int)(1ULL ^ (nz & 1ULL));
}

static inline uint64_t load_le64(const uint8_t *p) {
    return ((uint64_t)p[0])
         | ((uint64_t)p[1] << 8)
         | ((uint64_t)p[2] << 16)
         | ((uint64_t)p[3] << 24)
         | ((uint64_t)p[4] << 32)
         | ((uint64_t)p[5] << 40)
         | ((uint64_t)p[6] << 48)
         | ((uint64_t)p[7] << 56);
}

static inline void store_le64(uint8_t *p, uint64_t v) {
    p[0] = (uint8_t)(v);
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
    p[4] = (uint8_t)(v >> 32);
    p[5] = (uint8_t)(v >> 40);
    p[6] = (uint8_t)(v >> 48);
    p[7] = (uint8_t)(v >> 56);
}

static inline uint32_t load_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24)
         | ((uint32_t)p[1] << 16)
         | ((uint32_t)p[2] << 8)
         | ((uint32_t)p[3]);
}

static inline void store_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)(v);
}

static inline void store_be16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v >> 8);
    p[1] = (uint8_t)(v);
}

int trsd_tzk2_backend_info(void) {
    int flags = 0;
#if defined(__x86_64__) && defined(__AES__)
    flags |= 1;
#endif
#if defined(__x86_64__) && defined(__PCLMUL__)
    flags |= 2;
#endif
#if defined(__x86_64__) && defined(__AVX2__)
    flags |= 4;
#endif
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
    flags |= 8;
#endif
    return flags;
}

/* ========================================================================= */
/* 1. Self-contained SHAKE-256 (scalar C99 + optional 4-way AVX2 Keccak)     */
/* ========================================================================= */

#define SHAKE256_RATE 136U

static const uint64_t KECCAK_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
    0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

#define ROL64_C(x, r) (((x) << (r)) | ((x) >> (64U - (r))))

static void keccak_f1600_scalar(uint64_t st[25]) {
    uint64_t s0  = st[0],  s1  = st[1],  s2  = st[2],  s3  = st[3],  s4  = st[4];
    uint64_t s5  = st[5],  s6  = st[6],  s7  = st[7],  s8  = st[8],  s9  = st[9];
    uint64_t s10 = st[10], s11 = st[11], s12 = st[12], s13 = st[13], s14 = st[14];
    uint64_t s15 = st[15], s16 = st[16], s17 = st[17], s18 = st[18], s19 = st[19];
    uint64_t s20 = st[20], s21 = st[21], s22 = st[22], s23 = st[23], s24 = st[24];

    for (int round = 0; round < 24; round++) {
        uint64_t c0 = s0 ^ s5 ^ s10 ^ s15 ^ s20;
        uint64_t c1 = s1 ^ s6 ^ s11 ^ s16 ^ s21;
        uint64_t c2 = s2 ^ s7 ^ s12 ^ s17 ^ s22;
        uint64_t c3 = s3 ^ s8 ^ s13 ^ s18 ^ s23;
        uint64_t c4 = s4 ^ s9 ^ s14 ^ s19 ^ s24;

        uint64_t d0 = c4 ^ ROL64_C(c1, 1);
        uint64_t d1 = c0 ^ ROL64_C(c2, 1);
        uint64_t d2 = c1 ^ ROL64_C(c3, 1);
        uint64_t d3 = c2 ^ ROL64_C(c4, 1);
        uint64_t d4 = c3 ^ ROL64_C(c0, 1);

        s0 ^= d0; s5 ^= d0; s10 ^= d0; s15 ^= d0; s20 ^= d0;
        s1 ^= d1; s6 ^= d1; s11 ^= d1; s16 ^= d1; s21 ^= d1;
        s2 ^= d2; s7 ^= d2; s12 ^= d2; s17 ^= d2; s22 ^= d2;
        s3 ^= d3; s8 ^= d3; s13 ^= d3; s18 ^= d3; s23 ^= d3;
        s4 ^= d4; s9 ^= d4; s14 ^= d4; s19 ^= d4; s24 ^= d4;

        uint64_t b0  = s0;
        uint64_t b10 = ROL64_C(s1,  1);
        uint64_t b20 = ROL64_C(s2,  62);
        uint64_t b5  = ROL64_C(s3,  28);
        uint64_t b15 = ROL64_C(s4,  27);
        uint64_t b16 = ROL64_C(s5,  36);
        uint64_t b1  = ROL64_C(s6,  44);
        uint64_t b11 = ROL64_C(s7,  6);
        uint64_t b21 = ROL64_C(s8,  55);
        uint64_t b6  = ROL64_C(s9,  20);
        uint64_t b7  = ROL64_C(s10, 3);
        uint64_t b17 = ROL64_C(s11, 10);
        uint64_t b2  = ROL64_C(s12, 43);
        uint64_t b12 = ROL64_C(s13, 25);
        uint64_t b22 = ROL64_C(s14, 39);
        uint64_t b23 = ROL64_C(s15, 41);
        uint64_t b8  = ROL64_C(s16, 45);
        uint64_t b18 = ROL64_C(s17, 15);
        uint64_t b3  = ROL64_C(s18, 21);
        uint64_t b13 = ROL64_C(s19, 8);
        uint64_t b14 = ROL64_C(s20, 18);
        uint64_t b24 = ROL64_C(s21, 2);
        uint64_t b9  = ROL64_C(s22, 61);
        uint64_t b19 = ROL64_C(s23, 56);
        uint64_t b4  = ROL64_C(s24, 14);

        s0  = b0  ^ ((~b1)  & b2) ^ KECCAK_RC[round];
        s1  = b1  ^ ((~b2)  & b3);
        s2  = b2  ^ ((~b3)  & b4);
        s3  = b3  ^ ((~b4)  & b0);
        s4  = b4  ^ ((~b0)  & b1);
        s5  = b5  ^ ((~b6)  & b7);
        s6  = b6  ^ ((~b7)  & b8);
        s7  = b7  ^ ((~b8)  & b9);
        s8  = b8  ^ ((~b9)  & b5);
        s9  = b9  ^ ((~b5)  & b6);
        s10 = b10 ^ ((~b11) & b12);
        s11 = b11 ^ ((~b12) & b13);
        s12 = b12 ^ ((~b13) & b14);
        s13 = b13 ^ ((~b14) & b10);
        s14 = b14 ^ ((~b10) & b11);
        s15 = b15 ^ ((~b16) & b17);
        s16 = b16 ^ ((~b17) & b18);
        s17 = b17 ^ ((~b18) & b19);
        s18 = b18 ^ ((~b19) & b15);
        s19 = b19 ^ ((~b15) & b16);
        s20 = b20 ^ ((~b21) & b22);
        s21 = b21 ^ ((~b22) & b23);
        s22 = b22 ^ ((~b23) & b24);
        s23 = b23 ^ ((~b24) & b20);
        s24 = b24 ^ ((~b20) & b21);
    }

    st[0]  = s0;  st[1]  = s1;  st[2]  = s2;  st[3]  = s3;  st[4]  = s4;
    st[5]  = s5;  st[6]  = s6;  st[7]  = s7;  st[8]  = s8;  st[9]  = s9;
    st[10] = s10; st[11] = s11; st[12] = s12; st[13] = s13; st[14] = s14;
    st[15] = s15; st[16] = s16; st[17] = s17; st[18] = s18; st[19] = s19;
    st[20] = s20; st[21] = s21; st[22] = s22; st[23] = s23; st[24] = s24;
}

typedef struct {
    uint64_t st[25];
    size_t pos;
} shake256_ctx_t;

static void shake256_init(shake256_ctx_t *ctx) {
    memset(ctx->st, 0, sizeof(ctx->st));
    ctx->pos = 0;
}

static void shake256_absorb(shake256_ctx_t *ctx, const uint8_t *in, size_t len) {
    uint8_t *st_b = (uint8_t *)ctx->st;
    while (len > 0) {
        size_t take = SHAKE256_RATE - ctx->pos;
        if (take > len) {
            take = len;
        }
        if (ctx->pos == 0 && take == SHAKE256_RATE) {
            for (size_t w = 0; w < 17; w++) {
                ctx->st[w] ^= load_le64(in + 8 * w);
            }
            keccak_f1600_scalar(ctx->st);
        } else {
            for (size_t i = 0; i < take; i++) {
                st_b[ctx->pos + i] ^= in[i];
            }
            ctx->pos += take;
            if (ctx->pos == SHAKE256_RATE) {
                keccak_f1600_scalar(ctx->st);
                ctx->pos = 0;
            }
        }
        in += take;
        len -= take;
    }
}

static void shake256_finalize(shake256_ctx_t *ctx) {
    uint8_t *st_b = (uint8_t *)ctx->st;
    st_b[ctx->pos] ^= 0x1FU;
    st_b[SHAKE256_RATE - 1U] ^= 0x80U;
    keccak_f1600_scalar(ctx->st);
    ctx->pos = 0;
}

static void shake256_squeeze(shake256_ctx_t *ctx, uint8_t *out, size_t len) {
    const uint8_t *st_b = (const uint8_t *)ctx->st;
    while (len > 0) {
        if (ctx->pos == SHAKE256_RATE) {
            keccak_f1600_scalar(ctx->st);
            ctx->pos = 0;
        }
        size_t take = SHAKE256_RATE - ctx->pos;
        if (take > len) {
            take = len;
        }
        memcpy(out, st_b + ctx->pos, take);
        ctx->pos += take;
        out += take;
        len -= take;
    }
}

#if defined(__x86_64__) && defined(__AVX2__)
#define ROL64_X4(x, r) _mm256_xor_si256(_mm256_slli_epi64((x), (r)), _mm256_srli_epi64((x), 64 - (r)))
#define XOR5_X4(a, b, c, d, e) _mm256_xor_si256(_mm256_xor_si256((a), (b)), _mm256_xor_si256(_mm256_xor_si256((c), (d)), (e)))
#define CHI_X4(a, b, c) _mm256_xor_si256((a), _mm256_andnot_si256((b), (c)))

static void keccak_f1600_x4(__m256i st[25]) {
    __m256i s0  = st[0],  s1  = st[1],  s2  = st[2],  s3  = st[3],  s4  = st[4];
    __m256i s5  = st[5],  s6  = st[6],  s7  = st[7],  s8  = st[8],  s9  = st[9];
    __m256i s10 = st[10], s11 = st[11], s12 = st[12], s13 = st[13], s14 = st[14];
    __m256i s15 = st[15], s16 = st[16], s17 = st[17], s18 = st[18], s19 = st[19];
    __m256i s20 = st[20], s21 = st[21], s22 = st[22], s23 = st[23], s24 = st[24];

    for (int round = 0; round < 24; round++) {
        __m256i c0 = XOR5_X4(s0, s5, s10, s15, s20);
        __m256i c1 = XOR5_X4(s1, s6, s11, s16, s21);
        __m256i c2 = XOR5_X4(s2, s7, s12, s17, s22);
        __m256i c3 = XOR5_X4(s3, s8, s13, s18, s23);
        __m256i c4 = XOR5_X4(s4, s9, s14, s19, s24);

        __m256i d0 = _mm256_xor_si256(c4, ROL64_X4(c1, 1));
        __m256i d1 = _mm256_xor_si256(c0, ROL64_X4(c2, 1));
        __m256i d2 = _mm256_xor_si256(c1, ROL64_X4(c3, 1));
        __m256i d3 = _mm256_xor_si256(c2, ROL64_X4(c4, 1));
        __m256i d4 = _mm256_xor_si256(c3, ROL64_X4(c0, 1));

        s0  = _mm256_xor_si256(s0,  d0); s5  = _mm256_xor_si256(s5,  d0);
        s10 = _mm256_xor_si256(s10, d0); s15 = _mm256_xor_si256(s15, d0); s20 = _mm256_xor_si256(s20, d0);
        s1  = _mm256_xor_si256(s1,  d1); s6  = _mm256_xor_si256(s6,  d1);
        s11 = _mm256_xor_si256(s11, d1); s16 = _mm256_xor_si256(s16, d1); s21 = _mm256_xor_si256(s21, d1);
        s2  = _mm256_xor_si256(s2,  d2); s7  = _mm256_xor_si256(s7,  d2);
        s12 = _mm256_xor_si256(s12, d2); s17 = _mm256_xor_si256(s17, d2); s22 = _mm256_xor_si256(s22, d2);
        s3  = _mm256_xor_si256(s3,  d3); s8  = _mm256_xor_si256(s8,  d3);
        s13 = _mm256_xor_si256(s13, d3); s18 = _mm256_xor_si256(s18, d3); s23 = _mm256_xor_si256(s23, d3);
        s4  = _mm256_xor_si256(s4,  d4); s9  = _mm256_xor_si256(s9,  d4);
        s14 = _mm256_xor_si256(s14, d4); s19 = _mm256_xor_si256(s19, d4); s24 = _mm256_xor_si256(s24, d4);

        __m256i b0  = s0;
        __m256i b10 = ROL64_X4(s1,  1);
        __m256i b20 = ROL64_X4(s2,  62);
        __m256i b5  = ROL64_X4(s3,  28);
        __m256i b15 = ROL64_X4(s4,  27);
        __m256i b16 = ROL64_X4(s5,  36);
        __m256i b1  = ROL64_X4(s6,  44);
        __m256i b11 = ROL64_X4(s7,  6);
        __m256i b21 = ROL64_X4(s8,  55);
        __m256i b6  = ROL64_X4(s9,  20);
        __m256i b7  = ROL64_X4(s10, 3);
        __m256i b17 = ROL64_X4(s11, 10);
        __m256i b2  = ROL64_X4(s12, 43);
        __m256i b12 = ROL64_X4(s13, 25);
        __m256i b22 = ROL64_X4(s14, 39);
        __m256i b23 = ROL64_X4(s15, 41);
        __m256i b8  = ROL64_X4(s16, 45);
        __m256i b18 = ROL64_X4(s17, 15);
        __m256i b3  = ROL64_X4(s18, 21);
        __m256i b13 = ROL64_X4(s19, 8);
        __m256i b14 = ROL64_X4(s20, 18);
        __m256i b24 = ROL64_X4(s21, 2);
        __m256i b9  = ROL64_X4(s22, 61);
        __m256i b19 = ROL64_X4(s23, 56);
        __m256i b4  = ROL64_X4(s24, 14);

        s0  = _mm256_xor_si256(CHI_X4(b0, b1, b2), _mm256_set1_epi64x((long long)KECCAK_RC[round]));
        s1  = CHI_X4(b1,  b2,  b3);
        s2  = CHI_X4(b2,  b3,  b4);
        s3  = CHI_X4(b3,  b4,  b0);
        s4  = CHI_X4(b4,  b0,  b1);
        s5  = CHI_X4(b5,  b6,  b7);
        s6  = CHI_X4(b6,  b7,  b8);
        s7  = CHI_X4(b7,  b8,  b9);
        s8  = CHI_X4(b8,  b9,  b5);
        s9  = CHI_X4(b9,  b5,  b6);
        s10 = CHI_X4(b10, b11, b12);
        s11 = CHI_X4(b11, b12, b13);
        s12 = CHI_X4(b12, b13, b14);
        s13 = CHI_X4(b13, b14, b10);
        s14 = CHI_X4(b14, b10, b11);
        s15 = CHI_X4(b15, b16, b17);
        s16 = CHI_X4(b16, b17, b18);
        s17 = CHI_X4(b17, b18, b19);
        s18 = CHI_X4(b18, b19, b15);
        s19 = CHI_X4(b19, b15, b16);
        s20 = CHI_X4(b20, b21, b22);
        s21 = CHI_X4(b21, b22, b23);
        s22 = CHI_X4(b22, b23, b24);
        s23 = CHI_X4(b23, b24, b20);
        s24 = CHI_X4(b24, b20, b21);
    }

    st[0]  = s0;  st[1]  = s1;  st[2]  = s2;  st[3]  = s3;  st[4]  = s4;
    st[5]  = s5;  st[6]  = s6;  st[7]  = s7;  st[8]  = s8;  st[9]  = s9;
    st[10] = s10; st[11] = s11; st[12] = s12; st[13] = s13; st[14] = s14;
    st[15] = s15; st[16] = s16; st[17] = s17; st[18] = s18; st[19] = s19;
    st[20] = s20; st[21] = s21; st[22] = s22; st[23] = s23; st[24] = s24;
}

/* Evaluate 4 consecutive grinding candidates ctr..ctr+3 (49-byte input -> 18-byte output) */
static void shake256x4_chal4(
    const uint8_t chal_prefix[45], uint32_t ctr0, uint8_t out[4][18]
) {
    __m256i st[25];
    memset(st, 0, sizeof(st));
    uint8_t buf[4][SHAKE256_RATE];
    for (int lane = 0; lane < 4; lane++) {
        memset(buf[lane], 0, SHAKE256_RATE);
        memcpy(buf[lane], chal_prefix, 45);
        store_be32(buf[lane] + 45, ctr0 + (uint32_t)lane);
        buf[lane][49] = 0x1FU;
        buf[lane][SHAKE256_RATE - 1U] = 0x80U;
    }
    for (size_t w = 0; w < 17; w++) {
        st[w] = _mm256_set_epi64x(
            (long long)load_le64(buf[3] + 8 * w),
            (long long)load_le64(buf[2] + 8 * w),
            (long long)load_le64(buf[1] + 8 * w),
            (long long)load_le64(buf[0] + 8 * w)
        );
    }
    keccak_f1600_x4(st);
    uint64_t tmp0[4], tmp1[4], tmp2[4];
    _mm256_storeu_si256((__m256i *)tmp0, st[0]);
    _mm256_storeu_si256((__m256i *)tmp1, st[1]);
    _mm256_storeu_si256((__m256i *)tmp2, st[2]);
    for (int lane = 0; lane < 4; lane++) {
        store_le64(out[lane] + 0, tmp0[lane]);
        store_le64(out[lane] + 8, tmp1[lane]);
        out[lane][16] = (uint8_t)(tmp2[lane]);
        out[lane][17] = (uint8_t)(tmp2[lane] >> 8);
    }
}

/* Hash 4 equal-length streams (30-byte header + count*32-byte body) in parallel */
static inline void shake256x4_tcom(
    const uint8_t salt[16],
    uint8_t rep0, uint8_t rep1, uint8_t rep2, uint8_t rep3,
    const uint8_t *coms0, const uint8_t *coms1,
    const uint8_t *coms2, const uint8_t *coms3,
    size_t body_len,
    uint8_t out0[32], uint8_t out1[32], uint8_t out2[32], uint8_t out3[32]
) {
    __m256i st[25];
    memset(st, 0, sizeof(st));
    uint8_t buf[4][SHAKE256_RATE];
    size_t pos = 30;
    const uint8_t reps[4] = { rep0, rep1, rep2, rep3 };
    for (int lane = 0; lane < 4; lane++) {
        memcpy(buf[lane], "TRSD-ZK2-TCOM", 13);
        memcpy(buf[lane] + 13, salt, 16);
        buf[lane][29] = reps[lane];
    }

    const uint8_t *ptrs[4] = { coms0, coms1, coms2, coms3 };
    size_t rem = body_len;
    while (rem > 0) {
        size_t take = SHAKE256_RATE - pos;
        if (take > rem) {
            take = rem;
        }
        for (int lane = 0; lane < 4; lane++) {
            memcpy(buf[lane] + pos, ptrs[lane], take);
            ptrs[lane] += take;
        }
        pos += take;
        rem -= take;
        if (pos == SHAKE256_RATE) {
            for (size_t w = 0; w < 17; w++) {
                __m256i v = _mm256_set_epi64x(
                    (long long)load_le64(buf[3] + 8 * w),
                    (long long)load_le64(buf[2] + 8 * w),
                    (long long)load_le64(buf[1] + 8 * w),
                    (long long)load_le64(buf[0] + 8 * w)
                );
                st[w] = _mm256_xor_si256(st[w], v);
            }
            keccak_f1600_x4(st);
            pos = 0;
        }
    }

    for (int lane = 0; lane < 4; lane++) {
        memset(buf[lane] + pos, 0, SHAKE256_RATE - pos);
        buf[lane][pos] ^= 0x1FU;
        buf[lane][SHAKE256_RATE - 1U] ^= 0x80U;
    }
    for (size_t w = 0; w < 17; w++) {
        __m256i v = _mm256_set_epi64x(
            (long long)load_le64(buf[3] + 8 * w),
            (long long)load_le64(buf[2] + 8 * w),
            (long long)load_le64(buf[1] + 8 * w),
            (long long)load_le64(buf[0] + 8 * w)
        );
        st[w] = _mm256_xor_si256(st[w], v);
    }
    keccak_f1600_x4(st);

    uint64_t tmp[4];
    for (size_t w = 0; w < 4; w++) {
        _mm256_storeu_si256((__m256i *)tmp, st[w]);
        store_le64(out0 + 8 * w, tmp[0]);
        store_le64(out1 + 8 * w, tmp[1]);
        store_le64(out2 + 8 * w, tmp[2]);
        store_le64(out3 + 8 * w, tmp[3]);
    }
}

/* Incremental 4-way AVX2 TCOM hasher for 4 lockstep equal-depth repetitions (~1.5 KB) */
typedef struct {
    __m256i st[25];
    uint8_t buf[4][SHAKE256_RATE];
    uint8_t overflow[4][32];
    size_t pos[4];
    size_t ov_len[4];
    unsigned int ready_mask;
} shake256x4_tcom_inc_t;

static inline void shake256x4_tcom_inc_init(
    shake256x4_tcom_inc_t *ctx, const uint8_t salt[16], uint8_t rep0, uint32_t version
) {
    memset(ctx, 0, sizeof(*ctx));
    for (int lane = 0; lane < 4; lane++) {
        memcpy(ctx->buf[lane], "TRSD-ZK2-TCOM", 13);
        ctx->buf[lane][7] = (uint8_t)('0' + version);
        memcpy(ctx->buf[lane] + 13, salt, 16);
        ctx->buf[lane][29] = (uint8_t)(rep0 + (uint8_t)lane);
        ctx->pos[lane] = 30U;
    }
}

static inline void shake256x4_tcom_inc_absorb32(
    shake256x4_tcom_inc_t *ctx, int lane, const uint8_t com[32]
) {
    size_t p = ctx->pos[lane];
    if (p + 32U < SHAKE256_RATE) {
        memcpy(ctx->buf[lane] + p, com, 32U);
        ctx->pos[lane] = p + 32U;
        return;
    }
    size_t first = SHAKE256_RATE - p;
    size_t rem = 32U - first;
    memcpy(ctx->buf[lane] + p, com, first);
    if (rem > 0U) {
        memcpy(ctx->overflow[lane], com + first, rem);
    }
    ctx->ov_len[lane] = rem;
    ctx->ready_mask |= (1U << lane);
    if (ctx->ready_mask == 0x0FU) {
        for (size_t w = 0; w < 17U; w++) {
            __m256i v = _mm256_set_epi64x(
                (long long)load_le64(ctx->buf[3] + 8U * w),
                (long long)load_le64(ctx->buf[2] + 8U * w),
                (long long)load_le64(ctx->buf[1] + 8U * w),
                (long long)load_le64(ctx->buf[0] + 8U * w)
            );
            ctx->st[w] = _mm256_xor_si256(ctx->st[w], v);
        }
        keccak_f1600_x4(ctx->st);
        for (int l = 0; l < 4; l++) {
            size_t r = ctx->ov_len[l];
            if (r > 0U) {
                memcpy(ctx->buf[l], ctx->overflow[l], r);
            }
            ctx->pos[l] = r;
            ctx->ov_len[l] = 0U;
        }
        ctx->ready_mask = 0U;
    }
}

static inline void shake256x4_tcom_inc_finalize(
    shake256x4_tcom_inc_t *ctx, uint8_t out4[4 * 32]
) {
    for (int lane = 0; lane < 4; lane++) {
        size_t p = ctx->pos[lane];
        memset(ctx->buf[lane] + p, 0, SHAKE256_RATE - p);
        ctx->buf[lane][p] ^= 0x1FU;
        ctx->buf[lane][SHAKE256_RATE - 1U] ^= 0x80U;
    }
    for (size_t w = 0; w < 17U; w++) {
        __m256i v = _mm256_set_epi64x(
            (long long)load_le64(ctx->buf[3] + 8U * w),
            (long long)load_le64(ctx->buf[2] + 8U * w),
            (long long)load_le64(ctx->buf[1] + 8U * w),
            (long long)load_le64(ctx->buf[0] + 8U * w)
        );
        ctx->st[w] = _mm256_xor_si256(ctx->st[w], v);
    }
    keccak_f1600_x4(ctx->st);
    uint64_t tmp[4];
    for (size_t w = 0; w < 4U; w++) {
        _mm256_storeu_si256((__m256i *)tmp, ctx->st[w]);
        for (int lane = 0; lane < 4; lane++) {
            store_le64(out4 + (size_t)lane * 32U + 8U * w, tmp[lane]);
        }
    }
}

/* Expand 4 consecutive matrix rows (52-byte input -> row_bytes output) in parallel */
static void shake256x4_expand_rows(
    const uint8_t prefix[50],
    uint16_t row0,
    size_t row_bytes,
    uint8_t *out0, uint8_t *out1, uint8_t *out2, uint8_t *out3
) {
    __m256i st[25];
    memset(st, 0, sizeof(st));
    uint8_t buf[4][SHAKE256_RATE];
    for (int lane = 0; lane < 4; lane++) {
        memset(buf[lane], 0, SHAKE256_RATE);
        memcpy(buf[lane], prefix, 50);
        store_be16(buf[lane] + 50, (uint16_t)(row0 + (uint16_t)lane));
        buf[lane][52] = 0x1FU;
        buf[lane][SHAKE256_RATE - 1U] = 0x80U;
    }
    for (size_t w = 0; w < 17; w++) {
        st[w] = _mm256_set_epi64x(
            (long long)load_le64(buf[3] + 8 * w),
            (long long)load_le64(buf[2] + 8 * w),
            (long long)load_le64(buf[1] + 8 * w),
            (long long)load_le64(buf[0] + 8 * w)
        );
    }
    keccak_f1600_x4(st);

    uint8_t *outs[4] = { out0, out1, out2, out3 };
    size_t off = 0;
    while (off < row_bytes) {
        size_t take = row_bytes - off;
        if (take > SHAKE256_RATE) {
            take = SHAKE256_RATE;
        }
        uint8_t blk[4][SHAKE256_RATE];
        uint64_t tmp[4];
        for (size_t w = 0; w < 17; w++) {
            _mm256_storeu_si256((__m256i *)tmp, st[w]);
            store_le64(blk[0] + 8 * w, tmp[0]);
            store_le64(blk[1] + 8 * w, tmp[1]);
            store_le64(blk[2] + 8 * w, tmp[2]);
            store_le64(blk[3] + 8 * w, tmp[3]);
        }
        for (int lane = 0; lane < 4; lane++) {
            memcpy(outs[lane] + off, blk[lane], take);
        }
        off += take;
        if (off < row_bytes) {
            keccak_f1600_x4(st);
        }
    }
}
#endif

/* ========================================================================= */
/* 2. Constant-time AES-128 (Hardware AES-NI vs. Portable Bitsliced CT)      */
/* ========================================================================= */

#if defined(__x86_64__) && defined(__AES__)

typedef struct {
    __m128i rk[11];
} aes128_ctx_t;

static inline __m128i aes128_key_assist(__m128i k, __m128i g) {
    g = _mm_shuffle_epi32(g, 0xFF);
    k = _mm_xor_si128(k, _mm_slli_si128(k, 4));
    k = _mm_xor_si128(k, _mm_slli_si128(k, 4));
    k = _mm_xor_si128(k, _mm_slli_si128(k, 4));
    return _mm_xor_si128(k, g);
}

static inline void aes128_set_key(aes128_ctx_t *ctx, const uint8_t key[16]) {
    __m128i k = _mm_loadu_si128((const __m128i *)key);
    ctx->rk[0]  = k;
    k = aes128_key_assist(k, _mm_aeskeygenassist_si128(k, 0x01)); ctx->rk[1]  = k;
    k = aes128_key_assist(k, _mm_aeskeygenassist_si128(k, 0x02)); ctx->rk[2]  = k;
    k = aes128_key_assist(k, _mm_aeskeygenassist_si128(k, 0x04)); ctx->rk[3]  = k;
    k = aes128_key_assist(k, _mm_aeskeygenassist_si128(k, 0x08)); ctx->rk[4]  = k;
    k = aes128_key_assist(k, _mm_aeskeygenassist_si128(k, 0x10)); ctx->rk[5]  = k;
    k = aes128_key_assist(k, _mm_aeskeygenassist_si128(k, 0x20)); ctx->rk[6]  = k;
    k = aes128_key_assist(k, _mm_aeskeygenassist_si128(k, 0x40)); ctx->rk[7]  = k;
    k = aes128_key_assist(k, _mm_aeskeygenassist_si128(k, 0x80)); ctx->rk[8]  = k;
    k = aes128_key_assist(k, _mm_aeskeygenassist_si128(k, 0x1B)); ctx->rk[9]  = k;
    k = aes128_key_assist(k, _mm_aeskeygenassist_si128(k, 0x36)); ctx->rk[10] = k;
}

static inline __m128i aes128_enc_1m(const aes128_ctx_t *ctx, __m128i b) {
    b = _mm_xor_si128(b, ctx->rk[0]);
    b = _mm_aesenc_si128(b, ctx->rk[1]);
    b = _mm_aesenc_si128(b, ctx->rk[2]);
    b = _mm_aesenc_si128(b, ctx->rk[3]);
    b = _mm_aesenc_si128(b, ctx->rk[4]);
    b = _mm_aesenc_si128(b, ctx->rk[5]);
    b = _mm_aesenc_si128(b, ctx->rk[6]);
    b = _mm_aesenc_si128(b, ctx->rk[7]);
    b = _mm_aesenc_si128(b, ctx->rk[8]);
    b = _mm_aesenc_si128(b, ctx->rk[9]);
    return _mm_aesenclast_si128(b, ctx->rk[10]);
}

static inline void aes128_enc_2m(const aes128_ctx_t *ctx, __m128i *b0, __m128i *b1) {
    __m128i s0 = _mm_xor_si128(*b0, ctx->rk[0]);
    __m128i s1 = _mm_xor_si128(*b1, ctx->rk[0]);
    for (int r = 1; r <= 9; r++) {
        __m128i k = ctx->rk[r];
        s0 = _mm_aesenc_si128(s0, k);
        s1 = _mm_aesenc_si128(s1, k);
    }
    *b0 = _mm_aesenclast_si128(s0, ctx->rk[10]);
    *b1 = _mm_aesenclast_si128(s1, ctx->rk[10]);
}

static inline void aes128_enc_4m(
    const aes128_ctx_t *ctx, __m128i *b0, __m128i *b1, __m128i *b2, __m128i *b3
) {
    __m128i k0 = ctx->rk[0];
    __m128i s0 = _mm_xor_si128(*b0, k0);
    __m128i s1 = _mm_xor_si128(*b1, k0);
    __m128i s2 = _mm_xor_si128(*b2, k0);
    __m128i s3 = _mm_xor_si128(*b3, k0);
    for (int r = 1; r <= 9; r++) {
        __m128i k = ctx->rk[r];
        s0 = _mm_aesenc_si128(s0, k);
        s1 = _mm_aesenc_si128(s1, k);
        s2 = _mm_aesenc_si128(s2, k);
        s3 = _mm_aesenc_si128(s3, k);
    }
    __m128i k10 = ctx->rk[10];
    *b0 = _mm_aesenclast_si128(s0, k10);
    *b1 = _mm_aesenclast_si128(s1, k10);
    *b2 = _mm_aesenclast_si128(s2, k10);
    *b3 = _mm_aesenclast_si128(s3, k10);
}

static inline void aes128_enc_8m(
    const aes128_ctx_t *ctx,
    __m128i *b0, __m128i *b1, __m128i *b2, __m128i *b3,
    __m128i *b4, __m128i *b5, __m128i *b6, __m128i *b7
) {
    __m128i k0 = ctx->rk[0];
    __m128i s0 = _mm_xor_si128(*b0, k0);
    __m128i s1 = _mm_xor_si128(*b1, k0);
    __m128i s2 = _mm_xor_si128(*b2, k0);
    __m128i s3 = _mm_xor_si128(*b3, k0);
    __m128i s4 = _mm_xor_si128(*b4, k0);
    __m128i s5 = _mm_xor_si128(*b5, k0);
    __m128i s6 = _mm_xor_si128(*b6, k0);
    __m128i s7 = _mm_xor_si128(*b7, k0);
    for (int r = 1; r <= 9; r++) {
        __m128i k = ctx->rk[r];
        s0 = _mm_aesenc_si128(s0, k); s1 = _mm_aesenc_si128(s1, k);
        s2 = _mm_aesenc_si128(s2, k); s3 = _mm_aesenc_si128(s3, k);
        s4 = _mm_aesenc_si128(s4, k); s5 = _mm_aesenc_si128(s5, k);
        s6 = _mm_aesenc_si128(s6, k); s7 = _mm_aesenc_si128(s7, k);
    }
    __m128i k10 = ctx->rk[10];
    *b0 = _mm_aesenclast_si128(s0, k10); *b1 = _mm_aesenclast_si128(s1, k10);
    *b2 = _mm_aesenclast_si128(s2, k10); *b3 = _mm_aesenclast_si128(s3, k10);
    *b4 = _mm_aesenclast_si128(s4, k10); *b5 = _mm_aesenclast_si128(s5, k10);
    *b6 = _mm_aesenclast_si128(s6, k10); *b7 = _mm_aesenclast_si128(s7, k10);
}

static void aes128_enc_blocks(
    const aes128_ctx_t *ctx, const uint8_t *in, uint8_t *out, size_t n_blocks
) {
    size_t i = 0;
    for (; i + 4 <= n_blocks; i += 4) {
        __m128i b0 = _mm_loadu_si128((const __m128i *)(in + 16 * (i + 0)));
        __m128i b1 = _mm_loadu_si128((const __m128i *)(in + 16 * (i + 1)));
        __m128i b2 = _mm_loadu_si128((const __m128i *)(in + 16 * (i + 2)));
        __m128i b3 = _mm_loadu_si128((const __m128i *)(in + 16 * (i + 3)));
        aes128_enc_4m(ctx, &b0, &b1, &b2, &b3);
        _mm_storeu_si128((__m128i *)(out + 16 * (i + 0)), b0);
        _mm_storeu_si128((__m128i *)(out + 16 * (i + 1)), b1);
        _mm_storeu_si128((__m128i *)(out + 16 * (i + 2)), b2);
        _mm_storeu_si128((__m128i *)(out + 16 * (i + 3)), b3);
    }
    if (i + 2 <= n_blocks) {
        __m128i b0 = _mm_loadu_si128((const __m128i *)(in + 16 * (i + 0)));
        __m128i b1 = _mm_loadu_si128((const __m128i *)(in + 16 * (i + 1)));
        aes128_enc_2m(ctx, &b0, &b1);
        _mm_storeu_si128((__m128i *)(out + 16 * (i + 0)), b0);
        _mm_storeu_si128((__m128i *)(out + 16 * (i + 1)), b1);
        i += 2;
    }
    if (i < n_blocks) {
        __m128i b0 = _mm_loadu_si128((const __m128i *)(in + 16 * i));
        b0 = aes128_enc_1m(ctx, b0);
        _mm_storeu_si128((__m128i *)(out + 16 * i), b0);
    }
}

#elif defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)

typedef struct {
    uint8x16_t rk[11];
} aes128_ctx_t;

static inline uint32_t arm64_aes_subword(uint32_t w) {
    uint8x16_t v = vreinterpretq_u8_u32(vdupq_n_u32(w));
    v = vaeseq_u8(v, vdupq_n_u8(0));
    return vgetq_lane_u32(vreinterpretq_u32_u8(v), 0);
}

static inline void aes128_set_key(aes128_ctx_t *ctx, const uint8_t key[16]) {
    static const uint32_t RCON[10] = {
        0x01U, 0x02U, 0x04U, 0x08U, 0x10U, 0x20U, 0x40U, 0x80U, 0x1BU, 0x36U
    };
    uint32_t w[4];
    memcpy(w, key, 16);
    ctx->rk[0] = vld1q_u8(key);
    for (int r = 0; r < 10; r++) {
        uint32_t rot = (w[3] >> 8) | (w[3] << 24);
        w[0] ^= arm64_aes_subword(rot) ^ RCON[r];
        w[1] ^= w[0];
        w[2] ^= w[1];
        w[3] ^= w[2];
        ctx->rk[r + 1] = vreinterpretq_u8_u32(vld1q_u32(w));
    }
    ct_memzero(w, sizeof(w));
}

static void aes128_enc_blocks(
    const aes128_ctx_t *ctx, const uint8_t *in, uint8_t *out, size_t n_blocks
) {
    size_t i = 0;
    for (; i + 4U <= n_blocks; i += 4U) {
        uint8x16_t s0 = vld1q_u8(in + 16U * (i + 0U));
        uint8x16_t s1 = vld1q_u8(in + 16U * (i + 1U));
        uint8x16_t s2 = vld1q_u8(in + 16U * (i + 2U));
        uint8x16_t s3 = vld1q_u8(in + 16U * (i + 3U));
        for (int r = 0; r < 9; r++) {
            uint8x16_t k = ctx->rk[r];
            s0 = vaesmcq_u8(vaeseq_u8(s0, k));
            s1 = vaesmcq_u8(vaeseq_u8(s1, k));
            s2 = vaesmcq_u8(vaeseq_u8(s2, k));
            s3 = vaesmcq_u8(vaeseq_u8(s3, k));
        }
        uint8x16_t k9 = ctx->rk[9];
        uint8x16_t k10 = ctx->rk[10];
        s0 = veorq_u8(vaeseq_u8(s0, k9), k10);
        s1 = veorq_u8(vaeseq_u8(s1, k9), k10);
        s2 = veorq_u8(vaeseq_u8(s2, k9), k10);
        s3 = veorq_u8(vaeseq_u8(s3, k9), k10);
        vst1q_u8(out + 16U * (i + 0U), s0);
        vst1q_u8(out + 16U * (i + 1U), s1);
        vst1q_u8(out + 16U * (i + 2U), s2);
        vst1q_u8(out + 16U * (i + 3U), s3);
    }
    for (; i < n_blocks; i++) {
        uint8x16_t s = vld1q_u8(in + 16U * i);
        for (int r = 0; r < 9; r++) {
            s = vaesmcq_u8(vaeseq_u8(s, ctx->rk[r]));
        }
        s = veorq_u8(vaeseq_u8(s, ctx->rk[9]), ctx->rk[10]);
        vst1q_u8(out + 16U * i, s);
    }
}

#else /* Portable constant-time bitsliced AES-128 (zero S-box tables) */

/*
 * 4-block uint64_t bitsliced AES-128:
 *   q[0..7] holds 8 bit-planes (q[0] = LSB, q[7] = MSB) of 4 AES blocks
 *   (64 bytes total: lane b in [0..3], byte pos in [0..15] at bit 16*b + pos).
 *   S-box: Boyar-Peralta (2010) combinational circuit (115 gates, zero tables).
 */

static inline uint64_t bs_transpose_8x8(uint64_t w) {
    uint64_t t;
    t = (w ^ (w >> 7))  & 0x00AA00AA00AA00AAULL; w ^= t ^ (t << 7);
    t = (w ^ (w >> 14)) & 0x0000CCCC0000CCCCULL; w ^= t ^ (t << 14);
    t = (w ^ (w >> 28)) & 0x00000000F0F0F0F0ULL; w ^= t ^ (t << 28);
    return w;
}

static void bs_pack4(const uint8_t in[64], uint64_t q[8]) {
    uint64_t tr[8];
    for (int g = 0; g < 8; g++) {
        tr[g] = bs_transpose_8x8(load_le64(in + 8 * g));
    }
    for (int k = 0; k < 8; k++) {
        uint64_t plane = 0;
        for (int g = 0; g < 8; g++) {
            plane |= ((tr[g] >> (8 * k)) & 0xFFULL) << (8 * g);
        }
        q[k] = plane;
    }
}

static void bs_unpack4(const uint64_t q[8], uint8_t out[64]) {
    for (int g = 0; g < 8; g++) {
        uint64_t w = 0;
        for (int k = 0; k < 8; k++) {
            w |= ((q[k] >> (8 * g)) & 0xFFULL) << (8 * k);
        }
        store_le64(out + 8 * g, bs_transpose_8x8(w));
    }
}

/* Boyar-Peralta (2010) constant-time bitsliced AES S-box on 64 bytes in parallel */
static void bs_sbox(uint64_t q[8]) {
    /* Boyar-Peralta convention: x0 = MSB (q[7]), ..., x7 = LSB (q[0]) */
    uint64_t x0 = q[7], x1 = q[6], x2 = q[5], x3 = q[4];
    uint64_t x4 = q[3], x5 = q[2], x6 = q[1], x7 = q[0];

    /* Top linear transform */
    uint64_t y14 = x3 ^ x5;
    uint64_t y13 = x0 ^ x6;
    uint64_t y9  = x0 ^ x3;
    uint64_t y8  = x0 ^ x5;
    uint64_t t0  = x1 ^ x2;
    uint64_t y1  = t0 ^ x7;
    uint64_t y4  = y1 ^ x3;
    uint64_t y12 = y13 ^ y14;
    uint64_t y2  = y1 ^ x0;
    uint64_t y5  = y1 ^ x6;
    uint64_t y3  = y5 ^ y8;
    uint64_t t1  = x4 ^ y12;
    uint64_t y15 = t1 ^ x5;
    uint64_t y20 = t1 ^ x1;
    uint64_t y6  = y15 ^ x7;
    uint64_t y10 = y15 ^ t0;
    uint64_t y11 = y20 ^ y9;
    uint64_t y7  = x7 ^ y11;
    uint64_t y17 = y10 ^ y11;
    uint64_t y19 = y10 ^ y8;
    uint64_t y16 = t0 ^ y11;
    uint64_t y21 = y13 ^ y16;
    uint64_t y18 = x0 ^ y16;

    /* Middle non-linear GF(2^4) inversion */
    uint64_t t2  = y12 & y15;
    uint64_t t3  = y3  & y6;
    uint64_t t4  = t3  ^ t2;
    uint64_t t5  = y4  & x7;
    uint64_t t6  = t5  ^ t2;
    uint64_t t7  = y13 & y16;
    uint64_t t8  = y5  & y1;
    uint64_t t9  = t8  ^ t7;
    uint64_t t10 = y2  & y7;
    uint64_t t11 = t10 ^ t7;
    uint64_t t12 = y9  & y11;
    uint64_t t13 = y14 & y17;
    uint64_t t14 = t13 ^ t12;
    uint64_t t15 = y8  & y10;
    uint64_t t16 = t15 ^ t12;
    uint64_t t17 = t4  ^ y20;
    uint64_t t18 = t6  ^ t16;
    uint64_t t19 = t9  ^ t14;
    uint64_t t20 = t11 ^ t16;
    uint64_t t21 = t17 ^ t14;
    uint64_t t22 = t18 ^ y19;
    uint64_t t23 = t19 ^ y21;
    uint64_t t24 = t20 ^ y18;

    uint64_t t25 = t21 ^ t22;
    uint64_t t26 = t21 & t23;
    uint64_t t27 = t24 ^ t26;
    uint64_t t28 = t25 & t27;
    uint64_t t29 = t28 ^ t22;
    uint64_t t30 = t23 ^ t24;
    uint64_t t31 = t22 ^ t26;
    uint64_t t32 = t31 & t30;
    uint64_t t33 = t32 ^ t24;
    uint64_t t34 = t23 ^ t33;
    uint64_t t35 = t27 ^ t33;
    uint64_t t36 = t24 & t35;
    uint64_t t37 = t36 ^ t34;
    uint64_t t38 = t27 ^ t36;
    uint64_t t39 = t29 & t38;
    uint64_t t40 = t25 ^ t39;

    uint64_t t41 = t40 ^ t37;
    uint64_t t42 = t29 ^ t33;
    uint64_t t43 = t29 ^ t40;
    uint64_t t44 = t33 ^ t37;
    uint64_t t45 = t42 ^ t41;
    uint64_t z0  = t44 & y15;
    uint64_t z1  = t37 & y6;
    uint64_t z2  = t33 & x7;
    uint64_t z3  = t43 & y16;
    uint64_t z4  = t40 & y1;
    uint64_t z5  = t29 & y7;
    uint64_t z6  = t42 & y11;
    uint64_t z7  = t45 & y17;
    uint64_t z8  = t41 & y10;
    uint64_t z9  = t44 & y12;
    uint64_t z10 = t37 & y3;
    uint64_t z11 = t33 & y4;
    uint64_t z12 = t43 & y13;
    uint64_t z13 = t40 & y5;
    uint64_t z14 = t29 & y2;
    uint64_t z15 = t42 & y9;
    uint64_t z16 = t45 & y14;
    uint64_t z17 = t41 & y8;

    /* Bottom linear transform + affine constant 0x63 */
    uint64_t t46 = z15 ^ z16;
    uint64_t t47 = z10 ^ z11;
    uint64_t t48 = z5  ^ z13;
    uint64_t t49 = z9  ^ z10;
    uint64_t t50 = z2  ^ z12;
    uint64_t t51 = z2  ^ z5;
    uint64_t t52 = z7  ^ z8;
    uint64_t t53 = z0  ^ z3;
    uint64_t t54 = z6  ^ z7;
    uint64_t t55 = z16 ^ z17;
    uint64_t t56 = z12 ^ t48;
    uint64_t t57 = t50 ^ t53;
    uint64_t t58 = z4  ^ t46;
    uint64_t t59 = z3  ^ t54;
    uint64_t t60 = t46 ^ t57;
    uint64_t t61 = z14 ^ t57;
    uint64_t t62 = t52 ^ t58;
    uint64_t t63 = t49 ^ t58;
    uint64_t t64 = z4  ^ t59;
    uint64_t t65 = t61 ^ t62;
    uint64_t t66 = z1  ^ t63;
    uint64_t s0  = t59 ^ t63;
    uint64_t s6  = ~(t56 ^ t62);
    uint64_t s7  = ~(t48 ^ t60);
    uint64_t t67 = t64 ^ t65;
    uint64_t s3  = t53 ^ t66;
    uint64_t s4  = t51 ^ t66;
    uint64_t s5  = t47 ^ t65;
    uint64_t s1  = ~(t64 ^ s3);
    uint64_t s2  = ~(t55 ^ t67);

    q[7] = s0; q[6] = s1; q[5] = s2; q[4] = s3;
    q[3] = s4; q[2] = s5; q[1] = s6; q[0] = s7;
}

static inline void bs_shift_rows(uint64_t q[8]) {
    for (int k = 0; k < 8; k++) {
        uint64_t x = q[k];
        q[k] = (x & 0x1111111111111111ULL)
             | ((x & 0x2220222022202220ULL) >> 4)  | ((x & 0x0002000200020002ULL) << 12)
             | ((x & 0x4400440044004400ULL) >> 8)  | ((x & 0x0044004400440044ULL) << 8)
             | ((x & 0x8000800080008000ULL) >> 12) | ((x & 0x0888088808880888ULL) << 4);
    }
}

static inline uint64_t nib_ror1(uint64_t x) {
    return ((x & 0xEEEEEEEEEEEEEEEEULL) >> 1) | ((x & 0x1111111111111111ULL) << 3);
}

static inline uint64_t nib_ror2(uint64_t x) {
    return ((x & 0xCCCCCCCCCCCCCCCCULL) >> 2) | ((x & 0x3333333333333333ULL) << 2);
}

static inline void bs_mix_columns(uint64_t q[8]) {
    uint64_t r1[8], a[8];
    for (int k = 0; k < 8; k++) {
        r1[k] = nib_ror1(q[k]);
        a[k] = q[k] ^ r1[k];
    }
    uint64_t a7 = a[7];
    q[0] = a7          ^ r1[0] ^ nib_ror2(a[0]);
    q[1] = a[0] ^ a7   ^ r1[1] ^ nib_ror2(a[1]);
    q[2] = a[1]        ^ r1[2] ^ nib_ror2(a[2]);
    q[3] = a[2] ^ a7   ^ r1[3] ^ nib_ror2(a[3]);
    q[4] = a[3] ^ a7   ^ r1[4] ^ nib_ror2(a[4]);
    q[5] = a[4]        ^ r1[5] ^ nib_ror2(a[5]);
    q[6] = a[5]        ^ r1[6] ^ nib_ror2(a[6]);
    q[7] = a[6]        ^ r1[7] ^ nib_ror2(a[7]);
}

/* Constant-time 4-byte SubWord using bs_sbox (zero lookup tables) */
static uint32_t bs_subword_ct(uint32_t w) {
    uint64_t q[8];
    for (int k = 0; k < 8; k++) {
        uint64_t b0 = (uint64_t)((w >> (24 + k)) & 1U);
        uint64_t b1 = (uint64_t)((w >> (16 + k)) & 1U);
        uint64_t b2 = (uint64_t)((w >> (8 + k))  & 1U);
        uint64_t b3 = (uint64_t)((w >> (0 + k))  & 1U);
        q[k] = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);
    }
    bs_sbox(q);
    uint32_t out = 0;
    for (int k = 0; k < 8; k++) {
        out |= (uint32_t)((q[k] & 1ULL) << (24 + k));
        out |= (uint32_t)(((q[k] >> 1) & 1ULL) << (16 + k));
        out |= (uint32_t)(((q[k] >> 2) & 1ULL) << (8 + k));
        out |= (uint32_t)(((q[k] >> 3) & 1ULL) << (0 + k));
    }
    return out;
}

typedef struct {
    uint64_t rk[11][8]; /* Each round key replicated across all 4 16-bit lanes */
} aes128_ctx_t;

static void aes128_set_key(aes128_ctx_t *ctx, const uint8_t key[16]) {
    static const uint32_t RCON[10] = {
        0x01000000U, 0x02000000U, 0x04000000U, 0x08000000U, 0x10000000U,
        0x20000000U, 0x40000000U, 0x80000000U, 0x1B000000U, 0x36000000U
    };
    uint32_t w[44];
    w[0] = load_be32(key + 0);
    w[1] = load_be32(key + 4);
    w[2] = load_be32(key + 8);
    w[3] = load_be32(key + 12);
    for (int r = 0; r < 10; r++) {
        uint32_t prev = w[4 * r + 3];
        uint32_t rot = (prev << 8) | (prev >> 24);
        uint32_t t = bs_subword_ct(rot) ^ RCON[r];
        w[4 * r + 4] = w[4 * r + 0] ^ t;
        w[4 * r + 5] = w[4 * r + 1] ^ w[4 * r + 4];
        w[4 * r + 6] = w[4 * r + 2] ^ w[4 * r + 5];
        w[4 * r + 7] = w[4 * r + 3] ^ w[4 * r + 6];
    }
    for (int r = 0; r < 11; r++) {
        uint8_t rkb[64];
        store_be32(rkb + 0,  w[4 * r + 0]);
        store_be32(rkb + 4,  w[4 * r + 1]);
        store_be32(rkb + 8,  w[4 * r + 2]);
        store_be32(rkb + 12, w[4 * r + 3]);
        memcpy(rkb + 16, rkb, 16);
        memcpy(rkb + 32, rkb, 32);
        bs_pack4(rkb, ctx->rk[r]);
    }
    ct_memzero(w, sizeof(w));
}

static void aes128_enc_4blocks_bs(const aes128_ctx_t *ctx, const uint8_t in[64], uint8_t out[64]) {
    uint64_t q[8];
    bs_pack4(in, q);
    for (int k = 0; k < 8; k++) {
        q[k] ^= ctx->rk[0][k];
    }
    for (int r = 1; r <= 9; r++) {
        bs_sbox(q);
        bs_shift_rows(q);
        bs_mix_columns(q);
        for (int k = 0; k < 8; k++) {
            q[k] ^= ctx->rk[r][k];
        }
    }
    bs_sbox(q);
    bs_shift_rows(q);
    for (int k = 0; k < 8; k++) {
        q[k] ^= ctx->rk[10][k];
    }
    bs_unpack4(q, out);
}

static void aes128_enc_blocks(
    const aes128_ctx_t *ctx, const uint8_t *in, uint8_t *out, size_t n_blocks
) {
    size_t i = 0;
    for (; i + 4 <= n_blocks; i += 4) {
        aes128_enc_4blocks_bs(ctx, in + 16 * i, out + 16 * i);
    }
    if (i < n_blocks) {
        uint8_t tmp_in[64];
        uint8_t tmp_out[64];
        size_t rem = n_blocks - i;
        memset(tmp_in, 0, sizeof(tmp_in));
        memcpy(tmp_in, in + 16 * i, rem * 16);
        aes128_enc_4blocks_bs(ctx, tmp_in, tmp_out);
        memcpy(out + 16 * i, tmp_out, rem * 16);
        ct_memzero(tmp_in, sizeof(tmp_in));
        ct_memzero(tmp_out, sizeof(tmp_out));
    }
}

#endif /* AES-NI vs Portable Bitsliced CT */

void trsd_tzk2_aes128_block(const uint8_t key[16], const uint8_t in[16], uint8_t out[16]) {
    aes128_ctx_t ctx;
    aes128_set_key(&ctx, key);
    aes128_enc_blocks(&ctx, in, out, 1);
    ct_memzero(&ctx, sizeof(ctx));
}

/* ========================================================================= */
/* 3. Constant-time GF(2^128) & branchless GF(16) embedding                  */
/* ========================================================================= */

typedef struct {
    uint64_t lo;
    uint64_t hi;
} gf128_t;

/* Exact GF(16) -> GF(2^128) basis images emb(1), emb(2), emb(4), emb(8) */
static const gf128_t GF16_E1 = { 0x0000000000000001ULL, 0x0000000000000000ULL };
static const gf128_t GF16_E2 = { 0x987a355cbf0c842bULL, 0x8b49849339334e30ULL };
static const gf128_t GF16_E4 = { 0xff1099c31bbe8f22ULL, 0xa2134422cd4054c9ULL };
static const gf128_t GF16_E8 = { 0x53b85b6402b1e849ULL, 0x7959d70ce1ee6942ULL };

static inline gf128_t gf128_xor(gf128_t a, gf128_t b) {
    gf128_t r;
    r.lo = a.lo ^ b.lo;
    r.hi = a.hi ^ b.hi;
    return r;
}

static inline gf128_t gf128_reduce256(uint64_t c0, uint64_t c1, uint64_t c2, uint64_t c3) {
    /* Reduce mod Z^128 + Z^7 + Z^2 + Z + 1 (pure shifts & XORs, constant-time) */
    c2 ^= (c3 >> 57) ^ (c3 >> 62) ^ (c3 >> 63);
    c1 ^= (c3 << 7)  ^ (c3 << 2)  ^ (c3 << 1) ^ c3;
    c1 ^= (c2 >> 57) ^ (c2 >> 62) ^ (c2 >> 63);
    c0 ^= (c2 << 7)  ^ (c2 << 2)  ^ (c2 << 1) ^ c2;
    gf128_t out;
    out.lo = c0;
    out.hi = c1;
    return out;
}

#if defined(__x86_64__) && defined(__PCLMUL__)
static inline gf128_t gf128_mul(gf128_t a, gf128_t b) {
    __m128i va = _mm_set_epi64x((long long)a.hi, (long long)a.lo);
    __m128i vb = _mm_set_epi64x((long long)b.hi, (long long)b.lo);
    __m128i p0 = _mm_clmulepi64_si128(va, vb, 0x00);
    __m128i p2 = _mm_clmulepi64_si128(va, vb, 0x11);
    __m128i xa = _mm_xor_si128(va, _mm_srli_si128(va, 8));
    __m128i xb = _mm_xor_si128(vb, _mm_srli_si128(vb, 8));
    __m128i pm = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(xa, xb, 0x00), p0), p2);

    uint64_t c0 = (uint64_t)_mm_cvtsi128_si64(p0);
    uint64_t c1 = (uint64_t)_mm_extract_epi64(p0, 1) ^ (uint64_t)_mm_cvtsi128_si64(pm);
    uint64_t c2 = (uint64_t)_mm_cvtsi128_si64(p2)    ^ (uint64_t)_mm_extract_epi64(pm, 1);
    uint64_t c3 = (uint64_t)_mm_extract_epi64(p2, 1);
    return gf128_reduce256(c0, c1, c2, c3);
}
#elif defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
static inline gf128_t gf128_mul(gf128_t a, gf128_t b) {
    uint64x2_t p0 = vreinterpretq_u64_p128(vmull_p64((poly64_t)a.lo, (poly64_t)b.lo));
    uint64x2_t p2 = vreinterpretq_u64_p128(vmull_p64((poly64_t)a.hi, (poly64_t)b.hi));
    uint64x2_t pm = vreinterpretq_u64_p128(
        vmull_p64((poly64_t)(a.lo ^ a.hi), (poly64_t)(b.lo ^ b.hi))
    );
    pm = veorq_u64(veorq_u64(pm, p0), p2);
    uint64_t c0 = vgetq_lane_u64(p0, 0);
    uint64_t c1 = vgetq_lane_u64(p0, 1) ^ vgetq_lane_u64(pm, 0);
    uint64_t c2 = vgetq_lane_u64(p2, 0) ^ vgetq_lane_u64(pm, 1);
    uint64_t c3 = vgetq_lane_u64(p2, 1);
    return gf128_reduce256(c0, c1, c2, c3);
}
#else
static inline void clmul64_ct(uint64_t a, uint64_t b, uint64_t *lo, uint64_t *hi) {
    uint64_t rlo = 0, rhi = 0;
    uint64_t m0 = ct_mask64_bit(b & 1ULL);
    rlo ^= a & m0;
    for (int i = 1; i < 64; i++) {
        uint64_t mask = ct_mask64_bit((b >> i) & 1ULL);
        rlo ^= (a << i) & mask;
        rhi ^= (a >> (64 - i)) & mask;
    }
    *lo = rlo;
    *hi = rhi;
}

static inline gf128_t gf128_mul(gf128_t a, gf128_t b) {
    uint64_t p0_lo, p0_hi, p2_lo, p2_hi, pm_lo, pm_hi;
    clmul64_ct(a.lo, b.lo, &p0_lo, &p0_hi);
    clmul64_ct(a.hi, b.hi, &p2_lo, &p2_hi);
    clmul64_ct(a.lo ^ a.hi, b.lo ^ b.hi, &pm_lo, &pm_hi);
    pm_lo ^= p0_lo ^ p2_lo;
    pm_hi ^= p0_hi ^ p2_hi;
    return gf128_reduce256(p0_lo, p0_hi ^ pm_lo, p2_lo ^ pm_hi, p2_hi);
}
#endif

static inline gf128_t gf128_mul_z_pow(gf128_t a, unsigned int s) {
    /* Multiply a by Z^s for 0 <= s < 64 (constant-time in a, public s) */
    if (s == 0U) {
        return a;
    }
    uint64_t c0 = a.lo << s;
    uint64_t c1 = (a.hi << s) | (a.lo >> (64U - s));
    uint64_t c2 = a.hi >> (64U - s);
    return gf128_reduce256(c0, c1, c2, 0ULL);
}

/* Branchless, table-free GF(16) -> GF(2^128) embedding */
static inline gf128_t ct_gf16_emb(uint8_t nib) {
    uint64_t m0 = ct_mask64_bit((uint64_t)(nib & 1U));
    uint64_t m1 = ct_mask64_bit((uint64_t)((nib >> 1) & 1U));
    uint64_t m2 = ct_mask64_bit((uint64_t)((nib >> 2) & 1U));
    uint64_t m3 = ct_mask64_bit((uint64_t)((nib >> 3) & 1U));
    gf128_t out;
    out.lo = (GF16_E1.lo & m0) ^ (GF16_E2.lo & m1) ^ (GF16_E4.lo & m2) ^ (GF16_E8.lo & m3);
    out.hi = (GF16_E1.hi & m0) ^ (GF16_E2.hi & m1) ^ (GF16_E4.hi & m2) ^ (GF16_E8.hi & m3);
    return out;
}

/* Branchless, table-free multiplication of public/secret gf128 by secret GF(16) nibble */
static inline gf128_t ct_gf128_mul_gf16_basis(
    gf128_t g1, gf128_t g2, gf128_t g4, gf128_t g8, uint8_t nib
) {
    uint64_t m0 = ct_mask64_bit((uint64_t)(nib & 1U));
    uint64_t m1 = ct_mask64_bit((uint64_t)((nib >> 1) & 1U));
    uint64_t m2 = ct_mask64_bit((uint64_t)((nib >> 2) & 1U));
    uint64_t m3 = ct_mask64_bit((uint64_t)((nib >> 3) & 1U));
    gf128_t out;
    out.lo = (g1.lo & m0) ^ (g2.lo & m1) ^ (g4.lo & m2) ^ (g8.lo & m3);
    out.hi = (g1.hi & m0) ^ (g2.hi & m1) ^ (g4.hi & m2) ^ (g8.hi & m3);
    return out;
}

static inline void gf128_store_le(uint8_t out[16], gf128_t v) {
    store_le64(out, v.lo);
    store_le64(out + 8, v.hi);
}

static inline gf128_t gf128_load_le(const uint8_t in[16]) {
    gf128_t v;
    v.lo = load_le64(in);
    v.hi = load_le64(in + 8);
    return v;
}

/* ========================================================================= */
/* 4. TZK2 profiles, One-Tree BAVC geometry & AES-128-CTR/MMO tree expansion */
/* ========================================================================= */

#define TZK2_HEADER_LEN 89U
#define TZK2_SEED_LEN   16U
#define TZK2_COM_LEN    32U
#define TZK2_MAX_TAU    12U
#define TZK2_MAX_DEPTH  16U

typedef struct {
    int profile_id;
    uint32_t tau;
    uint32_t depths[TZK2_MAX_TAU];
    uint32_t w_grind;
    uint32_t t_open;
    uint32_t total_leaves;
    uint32_t k_max;
    uint32_t k_min;
    uint32_t tau1;
    uint32_t half_leaves;
    uint32_t version;   /* 2 = TZK2 (ids 11-13), 3 = TZK3 with VOLE check (ids 21-23) */
} tzk2_profile_t;

/* Absorb a 'TRSD-ZK2-...' label with the protocol version digit patched in at byte 7. */
static void absorb_label_v(shake256_ctx_t *ctx, const char *label, size_t len, uint32_t version) {
    uint8_t buf[16];
    memcpy(buf, label, len);
    buf[7] = (uint8_t)('0' + version);
    shake256_absorb(ctx, buf, len);
}

static int get_profile(int profile_id, tzk2_profile_t *p) {
    memset(p, 0, sizeof(*p));
    p->profile_id = profile_id;
    p->w_grind = 4U;
    p->version = 2U;
    if (profile_id >= 21 && profile_id <= 23) {
        p->version = 3U;
        profile_id -= 10;
    }
    if (profile_id == 11) {
        p->tau = 12U;
        for (uint32_t i = 0; i < 8; i++) p->depths[i] = 11U;
        for (uint32_t i = 8; i < 12; i++) p->depths[i] = 10U;
        p->t_open = 107U;
        p->total_leaves = 20480U;
        p->k_max = 11U; p->k_min = 10U; p->tau1 = 8U; p->half_leaves = 1024U;
        return 0;
    } else if (profile_id == 12) {
        p->tau = 10U;
        for (uint32_t i = 0; i < 8; i++) p->depths[i] = 13U;
        for (uint32_t i = 8; i < 10; i++) p->depths[i] = 12U;
        p->t_open = 109U;
        p->total_leaves = 73728U;
        p->k_max = 13U; p->k_min = 12U; p->tau1 = 8U; p->half_leaves = 4096U;
        return 0;
    } else if (profile_id == 13) {
        p->tau = 8U;
        for (uint32_t i = 0; i < 8; i++) p->depths[i] = 16U;
        p->t_open = 109U;
        p->total_leaves = 524288U;
        p->k_max = 16U; p->k_min = 16U; p->tau1 = 8U; p->half_leaves = 65536U;
        return 0;
    }
    return -1;
}

static inline uint32_t bavc_leaf_pos(const tzk2_profile_t *p, uint32_t rep_i, uint32_t leaf_j) {
    if (p->k_max == p->k_min || leaf_j < p->half_leaves) {
        return leaf_j * p->tau + rep_i;
    }
    return p->half_leaves * p->tau + (leaf_j - p->half_leaves) * p->tau1 + rep_i;
}

static inline void bavc_pos_to_rep_leaf(
    const tzk2_profile_t *p, uint32_t pos, uint32_t *rep_i_out, uint32_t *leaf_j_out
) {
    uint32_t first_block = p->half_leaves * p->tau;
    if (p->k_max == p->k_min || pos < first_block) {
        *leaf_j_out = pos / p->tau;
        *rep_i_out = pos % p->tau;
    } else {
        uint32_t rem = pos - first_block;
        *leaf_j_out = p->half_leaves + (rem / p->tau1);
        *rep_i_out = rem % p->tau1;
    }
}

static inline uint32_t u32_msb(uint32_t x) {
    uint32_t r = 0U;
    while (x > 1U) {
        x >>= 1;
        r++;
    }
    return r;
}

static inline int bavc_subtree_in_pass(
    uint32_t u, uint32_t count, uint32_t d_top, uint32_t split_pow2, int is_pow2, int pass
) {
    if (is_pow2) {
        return pass == 1;
    }
    if (u >= count) {
        return (pass == 0) ? (u < split_pow2) : (u >= split_pow2);
    }
    uint32_t h = d_top - u32_msb(u);
    uint32_t lo = u << h;
    uint32_t hi = ((u + 1U) << h) - 1U;
    return (pass == 0) ? (hi >= count) : (lo < count);
}

static inline int u32_bsearch(const uint32_t *arr, size_t n, uint32_t target, size_t *idx_out) {
    size_t lo = 0U, hi = n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] == target) {
            if (idx_out) {
                *idx_out = mid;
            }
            return 1;
        }
        if (arr[mid] < target) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    return 0;
}

typedef struct {
    uint32_t node;
    uint8_t seed[TZK2_SEED_LEN];
    uint8_t has_seed;
} bavc_dfs_node_t;

typedef struct {
    uint32_t tau;
    uint32_t n_x4_groups;
#if defined(__x86_64__) && defined(__AVX2__)
    shake256x4_tcom_inc_t x4[3];
#endif
    shake256_ctx_t scalar[TZK2_MAX_TAU];
} tcom_stream_t;

static inline void tcom_stream_init(
    tcom_stream_t *ts, const tzk2_profile_t *prof, const uint8_t salt[16]
) {
    ts->tau = prof->tau;
    uint32_t g = 0U;
#if defined(__x86_64__) && defined(__AVX2__)
    while ((g + 1U) * 4U <= prof->tau &&
           prof->depths[4U * g] == prof->depths[4U * g + 1U] &&
           prof->depths[4U * g] == prof->depths[4U * g + 2U] &&
           prof->depths[4U * g] == prof->depths[4U * g + 3U]) {
        shake256x4_tcom_inc_init(&ts->x4[g], salt, (uint8_t)(4U * g), prof->version);
        g++;
    }
#endif
    ts->n_x4_groups = g;
    for (uint32_t i = 4U * g; i < prof->tau; i++) {
        uint8_t rep_b = (uint8_t)i;
        shake256_init(&ts->scalar[i]);
        absorb_label_v(&ts->scalar[i], "TRSD-ZK2-TCOM", 13, prof->version);
        shake256_absorb(&ts->scalar[i], salt, 16);
        shake256_absorb(&ts->scalar[i], &rep_b, 1);
    }
}

static inline void tcom_stream_absorb32(
    tcom_stream_t *ts, uint32_t rep_i, const uint8_t com[32]
) {
#if defined(__x86_64__) && defined(__AVX2__)
    if (rep_i < 4U * ts->n_x4_groups) {
        shake256x4_tcom_inc_absorb32(&ts->x4[rep_i >> 2], (int)(rep_i & 3U), com);
        return;
    }
#endif
    shake256_absorb(&ts->scalar[rep_i], com, 32U);
}

static inline void tcom_stream_finalize(
    tcom_stream_t *ts, uint8_t tree_com_hashes[TZK2_MAX_TAU * 32U]
) {
    memset(tree_com_hashes, 0, TZK2_MAX_TAU * 32U);
#if defined(__x86_64__) && defined(__AVX2__)
    for (uint32_t g = 0U; g < ts->n_x4_groups; g++) {
        shake256x4_tcom_inc_finalize(&ts->x4[g], tree_com_hashes + (size_t)(4U * g) * 32U);
    }
#endif
    for (uint32_t i = 4U * ts->n_x4_groups; i < ts->tau; i++) {
        shake256_finalize(&ts->scalar[i]);
        shake256_squeeze(&ts->scalar[i], tree_com_hashes + (size_t)i * 32U, 32U);
    }
}

static inline void bavc_expand_node_ctx(
    aes128_ctx_t *ctx,
    const uint8_t node_seed[16], const uint8_t salt[16], uint32_t node_idx,
    uint8_t left_out[16], uint8_t right_out[16]
) {
    aes128_set_key(ctx, node_seed);

    uint8_t in[32];
    uint8_t out[32];
    memcpy(in, salt, 16);
    in[0] ^= 0x01U;
    in[2] ^= (uint8_t)(node_idx >> 24);
    in[3] ^= (uint8_t)(node_idx >> 16);
    in[4] ^= (uint8_t)(node_idx >> 8);
    in[5] ^= (uint8_t)(node_idx);
    memcpy(in + 16, in, 16);
    in[16 + 7] ^= 0x01U;

    aes128_enc_blocks(ctx, in, out, 2);
    for (int i = 0; i < 16; i++) {
        left_out[i]  = (uint8_t)(out[i] ^ in[i]);
        right_out[i] = (uint8_t)(out[16 + i] ^ in[16 + i]);
    }
    ct_memzero(in, sizeof(in));
    ct_memzero(out, sizeof(out));
}

static inline void bavc_leaf_commit_and_tape_ctx(
    aes128_ctx_t *ctx,
    const uint8_t leaf_seed[16], const uint8_t salt[16],
    uint32_t rep_i, uint32_t leaf_j, size_t tape_bytes,
    uint8_t com_out[32], uint8_t *tape_out,
    uint8_t *scratch_in, uint8_t *scratch_out
) {
    aes128_set_key(ctx, leaf_seed);

    size_t tape_blocks = (tape_bytes + 15U) / 16U;
    size_t total_blocks = 2U + tape_blocks;

    uint8_t base_com[16];
    memcpy(base_com, salt, 16);
    base_com[0] ^= 0x02U;
    base_com[1] ^= (uint8_t)(rep_i);
    base_com[2] ^= (uint8_t)(leaf_j >> 24);
    base_com[3] ^= (uint8_t)(leaf_j >> 16);
    base_com[4] ^= (uint8_t)(leaf_j >> 8);
    base_com[5] ^= (uint8_t)(leaf_j);

    memcpy(scratch_in, base_com, 16);
    memcpy(scratch_in + 16, base_com, 16);
    scratch_in[16 + 7] ^= 0x01U;

    uint8_t base_tape[16];
    memcpy(base_tape, base_com, 16);
    base_tape[0] ^= 0x01U;
    for (size_t c = 0; c < tape_blocks; c++) {
        uint8_t *dst = scratch_in + (2U + c) * 16U;
        memcpy(dst, base_tape, 16);
        dst[6] ^= (uint8_t)(c >> 8);
        dst[7] ^= (uint8_t)(c);
    }

    aes128_enc_blocks(ctx, scratch_in, scratch_out, total_blocks);

    for (int i = 0; i < 32; i++) {
        com_out[i] = (uint8_t)(scratch_out[i] ^ scratch_in[i]);
    }
    memcpy(tape_out, scratch_out + 32, tape_bytes);
    ct_memzero(base_com, sizeof(base_com));
    ct_memzero(base_tape, sizeof(base_tape));
}

#if defined(__x86_64__) && defined(__AES__)
/* Interleaved 4-key AES-128 key expansion (hides aeskeygenassist latency) */
static inline void aes128_set_key4(
    aes128_ctx_t ctx[4],
    const uint8_t *k0_p, const uint8_t *k1_p, const uint8_t *k2_p, const uint8_t *k3_p
) {
    __m128i k0 = _mm_loadu_si128((const __m128i *)k0_p);
    __m128i k1 = _mm_loadu_si128((const __m128i *)k1_p);
    __m128i k2 = _mm_loadu_si128((const __m128i *)k2_p);
    __m128i k3 = _mm_loadu_si128((const __m128i *)k3_p);
    ctx[0].rk[0] = k0; ctx[1].rk[0] = k1; ctx[2].rk[0] = k2; ctx[3].rk[0] = k3;
#define KEY4_STEP(R, RCON) do { \
    __m128i g0 = _mm_aeskeygenassist_si128(k0, (RCON)); \
    __m128i g1 = _mm_aeskeygenassist_si128(k1, (RCON)); \
    __m128i g2 = _mm_aeskeygenassist_si128(k2, (RCON)); \
    __m128i g3 = _mm_aeskeygenassist_si128(k3, (RCON)); \
    k0 = aes128_key_assist(k0, g0); ctx[0].rk[(R)] = k0; \
    k1 = aes128_key_assist(k1, g1); ctx[1].rk[(R)] = k1; \
    k2 = aes128_key_assist(k2, g2); ctx[2].rk[(R)] = k2; \
    k3 = aes128_key_assist(k3, g3); ctx[3].rk[(R)] = k3; \
} while (0)
    KEY4_STEP(1,  0x01); KEY4_STEP(2,  0x02); KEY4_STEP(3,  0x04); KEY4_STEP(4,  0x08);
    KEY4_STEP(5,  0x10); KEY4_STEP(6,  0x20); KEY4_STEP(7,  0x40); KEY4_STEP(8,  0x80);
    KEY4_STEP(9,  0x1B); KEY4_STEP(10, 0x36);
#undef KEY4_STEP
}

static inline __m128i make_tweak_m128(
    __m128i salt_m, uint8_t domain, uint8_t rep_i, uint32_t idx, uint16_t ctr
) {
    uint64_t lo = ((uint64_t)domain)
                | ((uint64_t)rep_i << 8)
                | ((uint64_t)((idx >> 24) & 0xFFU) << 16)
                | ((uint64_t)((idx >> 16) & 0xFFU) << 24)
                | ((uint64_t)((idx >> 8)  & 0xFFU) << 32)
                | ((uint64_t)(idx         & 0xFFU) << 40)
                | ((uint64_t)((ctr >> 8)  & 0xFFU) << 48)
                | ((uint64_t)(ctr         & 0xFFU) << 56);
    return _mm_xor_si128(salt_m, _mm_set_epi64x(0LL, (long long)lo));
}

/* Expand 4 consecutive One-Tree parent nodes u0..u0+3 in parallel (8 AES-NI blocks) */
static inline void bavc_expand_4nodes_aesni(
    aes128_ctx_t ctx[4], uint8_t *tree_nodes, uint32_t u0, __m128i salt_m
) {
    aes128_set_key4(
        ctx,
        tree_nodes + (size_t)(u0 + 0U) * 16U,
        tree_nodes + (size_t)(u0 + 1U) * 16U,
        tree_nodes + (size_t)(u0 + 2U) * 16U,
        tree_nodes + (size_t)(u0 + 3U) * 16U
    );
    __m128i c1_mask = _mm_set_epi64x(0LL, (long long)(1ULL << 56));
    __m128i in0 = make_tweak_m128(salt_m, 0x01U, 0U, u0 + 0U, 0U);
    __m128i in1 = _mm_xor_si128(in0, c1_mask);
    __m128i in2 = make_tweak_m128(salt_m, 0x01U, 0U, u0 + 1U, 0U);
    __m128i in3 = _mm_xor_si128(in2, c1_mask);
    __m128i in4 = make_tweak_m128(salt_m, 0x01U, 0U, u0 + 2U, 0U);
    __m128i in5 = _mm_xor_si128(in4, c1_mask);
    __m128i in6 = make_tweak_m128(salt_m, 0x01U, 0U, u0 + 3U, 0U);
    __m128i in7 = _mm_xor_si128(in6, c1_mask);

    __m128i s0 = _mm_xor_si128(in0, ctx[0].rk[0]);
    __m128i s1 = _mm_xor_si128(in1, ctx[0].rk[0]);
    __m128i s2 = _mm_xor_si128(in2, ctx[1].rk[0]);
    __m128i s3 = _mm_xor_si128(in3, ctx[1].rk[0]);
    __m128i s4 = _mm_xor_si128(in4, ctx[2].rk[0]);
    __m128i s5 = _mm_xor_si128(in5, ctx[2].rk[0]);
    __m128i s6 = _mm_xor_si128(in6, ctx[3].rk[0]);
    __m128i s7 = _mm_xor_si128(in7, ctx[3].rk[0]);

    for (int r = 1; r <= 9; r++) {
        __m128i k0 = ctx[0].rk[r], k1 = ctx[1].rk[r], k2 = ctx[2].rk[r], k3 = ctx[3].rk[r];
        s0 = _mm_aesenc_si128(s0, k0); s1 = _mm_aesenc_si128(s1, k0);
        s2 = _mm_aesenc_si128(s2, k1); s3 = _mm_aesenc_si128(s3, k1);
        s4 = _mm_aesenc_si128(s4, k2); s5 = _mm_aesenc_si128(s5, k2);
        s6 = _mm_aesenc_si128(s6, k3); s7 = _mm_aesenc_si128(s7, k3);
    }
    s0 = _mm_xor_si128(_mm_aesenclast_si128(s0, ctx[0].rk[10]), in0);
    s1 = _mm_xor_si128(_mm_aesenclast_si128(s1, ctx[0].rk[10]), in1);
    s2 = _mm_xor_si128(_mm_aesenclast_si128(s2, ctx[1].rk[10]), in2);
    s3 = _mm_xor_si128(_mm_aesenclast_si128(s3, ctx[1].rk[10]), in3);
    s4 = _mm_xor_si128(_mm_aesenclast_si128(s4, ctx[2].rk[10]), in4);
    s5 = _mm_xor_si128(_mm_aesenclast_si128(s5, ctx[2].rk[10]), in5);
    s6 = _mm_xor_si128(_mm_aesenclast_si128(s6, ctx[3].rk[10]), in6);
    s7 = _mm_xor_si128(_mm_aesenclast_si128(s7, ctx[3].rk[10]), in7);

    uint8_t *dst = tree_nodes + (size_t)(2U * u0) * 16U;
    _mm_storeu_si128((__m128i *)(dst + 0),   s0);
    _mm_storeu_si128((__m128i *)(dst + 16),  s1);
    _mm_storeu_si128((__m128i *)(dst + 32),  s2);
    _mm_storeu_si128((__m128i *)(dst + 48),  s3);
    _mm_storeu_si128((__m128i *)(dst + 64),  s4);
    _mm_storeu_si128((__m128i *)(dst + 80),  s5);
    _mm_storeu_si128((__m128i *)(dst + 96),  s6);
    _mm_storeu_si128((__m128i *)(dst + 112), s7);
}

static inline __m128i xor_ctr_m128(__m128i base, size_t c) {
    uint64_t m = (((uint64_t)c & 0xFFU) << 56) | ((((uint64_t)c >> 8) & 0xFFU) << 48);
    return _mm_xor_si128(base, _mm_set_epi64x(0LL, (long long)m));
}

/* Register-direct single leaf (com + tape) using pre-expanded AES-NI context */
static inline void bavc_leaf_eval_prekey_aesni(
    const aes128_ctx_t *ctx, __m128i salt_m,
    uint32_t rep_i, uint32_t leaf_j, size_t tape_bytes,
    uint8_t com_out[32], uint8_t *tape_out
) {
    __m128i base_com = make_tweak_m128(salt_m, 0x02U, (uint8_t)rep_i, leaf_j, 0U);
    __m128i base_tap = _mm_xor_si128(base_com, _mm_set_epi64x(0LL, 1LL));
    size_t tape_blocks = (tape_bytes + 15U) / 16U;

    if (tape_bytes >= 96U) {
        /* Batch 0 (8 blocks): com0, com1, tape0..tape5 */
        __m128i in0 = base_com;
        __m128i in1 = xor_ctr_m128(base_com, 1U);
        __m128i b0 = in0, b1 = in1;
        __m128i b2 = base_tap;
        __m128i b3 = xor_ctr_m128(base_tap, 1U);
        __m128i b4 = xor_ctr_m128(base_tap, 2U);
        __m128i b5 = xor_ctr_m128(base_tap, 3U);
        __m128i b6 = xor_ctr_m128(base_tap, 4U);
        __m128i b7 = xor_ctr_m128(base_tap, 5U);
        aes128_enc_8m(ctx, &b0, &b1, &b2, &b3, &b4, &b5, &b6, &b7);
        _mm_storeu_si128((__m128i *)(com_out + 0),   _mm_xor_si128(b0, in0));
        _mm_storeu_si128((__m128i *)(com_out + 16),  _mm_xor_si128(b1, in1));
        _mm_storeu_si128((__m128i *)(tape_out + 0),  b2);
        _mm_storeu_si128((__m128i *)(tape_out + 16), b3);
        _mm_storeu_si128((__m128i *)(tape_out + 32), b4);
        _mm_storeu_si128((__m128i *)(tape_out + 48), b5);
        _mm_storeu_si128((__m128i *)(tape_out + 64), b6);
        _mm_storeu_si128((__m128i *)(tape_out + 80), b7);

        size_t c = 6U;
        for (; (c + 8U) * 16U <= tape_bytes; c += 8U) {
            __m128i t0 = xor_ctr_m128(base_tap, c + 0U);
            __m128i t1 = xor_ctr_m128(base_tap, c + 1U);
            __m128i t2 = xor_ctr_m128(base_tap, c + 2U);
            __m128i t3 = xor_ctr_m128(base_tap, c + 3U);
            __m128i t4 = xor_ctr_m128(base_tap, c + 4U);
            __m128i t5 = xor_ctr_m128(base_tap, c + 5U);
            __m128i t6 = xor_ctr_m128(base_tap, c + 6U);
            __m128i t7 = xor_ctr_m128(base_tap, c + 7U);
            aes128_enc_8m(ctx, &t0, &t1, &t2, &t3, &t4, &t5, &t6, &t7);
            _mm_storeu_si128((__m128i *)(tape_out + (c + 0U) * 16U), t0);
            _mm_storeu_si128((__m128i *)(tape_out + (c + 1U) * 16U), t1);
            _mm_storeu_si128((__m128i *)(tape_out + (c + 2U) * 16U), t2);
            _mm_storeu_si128((__m128i *)(tape_out + (c + 3U) * 16U), t3);
            _mm_storeu_si128((__m128i *)(tape_out + (c + 4U) * 16U), t4);
            _mm_storeu_si128((__m128i *)(tape_out + (c + 5U) * 16U), t5);
            _mm_storeu_si128((__m128i *)(tape_out + (c + 6U) * 16U), t6);
            _mm_storeu_si128((__m128i *)(tape_out + (c + 7U) * 16U), t7);
        }
        for (; (c + 4U) * 16U <= tape_bytes; c += 4U) {
            __m128i t0 = xor_ctr_m128(base_tap, c + 0U);
            __m128i t1 = xor_ctr_m128(base_tap, c + 1U);
            __m128i t2 = xor_ctr_m128(base_tap, c + 2U);
            __m128i t3 = xor_ctr_m128(base_tap, c + 3U);
            aes128_enc_4m(ctx, &t0, &t1, &t2, &t3);
            _mm_storeu_si128((__m128i *)(tape_out + (c + 0U) * 16U), t0);
            _mm_storeu_si128((__m128i *)(tape_out + (c + 1U) * 16U), t1);
            _mm_storeu_si128((__m128i *)(tape_out + (c + 2U) * 16U), t2);
            _mm_storeu_si128((__m128i *)(tape_out + (c + 3U) * 16U), t3);
        }
        for (; c < tape_blocks; c++) {
            __m128i t0 = aes128_enc_1m(ctx, xor_ctr_m128(base_tap, c));
            size_t off = c * 16U;
            size_t rem = tape_bytes - off;
            if (rem >= 16U) {
                _mm_storeu_si128((__m128i *)(tape_out + off), t0);
            } else {
                uint8_t tmp[16];
                _mm_storeu_si128((__m128i *)tmp, t0);
                memcpy(tape_out + off, tmp, rem);
            }
        }
    } else if (tape_blocks >= 2U) {
        __m128i in0 = base_com;
        __m128i in1 = xor_ctr_m128(base_com, 1U);
        __m128i b0 = in0, b1 = in1, b2 = base_tap, b3 = xor_ctr_m128(base_tap, 1U);
        aes128_enc_4m(ctx, &b0, &b1, &b2, &b3);
        _mm_storeu_si128((__m128i *)(com_out + 0),  _mm_xor_si128(b0, in0));
        _mm_storeu_si128((__m128i *)(com_out + 16), _mm_xor_si128(b1, in1));
        if (tape_bytes >= 32U) {
            _mm_storeu_si128((__m128i *)(tape_out + 0),  b2);
            _mm_storeu_si128((__m128i *)(tape_out + 16), b3);
        } else {
            uint8_t tmp[32];
            _mm_storeu_si128((__m128i *)(tmp + 0),  b2);
            _mm_storeu_si128((__m128i *)(tmp + 16), b3);
            memcpy(tape_out, tmp, tape_bytes);
            return;
        }
        for (size_t c = 2U; c < tape_blocks; c++) {
            __m128i t0 = aes128_enc_1m(ctx, xor_ctr_m128(base_tap, c));
            size_t off = c * 16U;
            size_t rem = tape_bytes - off;
            if (rem >= 16U) {
                _mm_storeu_si128((__m128i *)(tape_out + off), t0);
            } else {
                uint8_t tmp[16];
                _mm_storeu_si128((__m128i *)tmp, t0);
                memcpy(tape_out + off, tmp, rem);
            }
        }
    } else {
        __m128i in0 = base_com;
        __m128i in1 = xor_ctr_m128(base_com, 1U);
        __m128i b0 = in0, b1 = in1;
        aes128_enc_2m(ctx, &b0, &b1);
        _mm_storeu_si128((__m128i *)(com_out + 0),  _mm_xor_si128(b0, in0));
        _mm_storeu_si128((__m128i *)(com_out + 16), _mm_xor_si128(b1, in1));
        if (tape_blocks == 1U) {
            __m128i t0 = aes128_enc_1m(ctx, base_tap);
            uint8_t tmp[16];
            _mm_storeu_si128((__m128i *)tmp, t0);
            memcpy(tape_out, tmp, tape_bytes);
        }
    }
}
#endif

static void bavc_leaf_commit_only_ctx(
    aes128_ctx_t *ctx,
    const uint8_t leaf_seed[16], const uint8_t salt[16],
    uint32_t rep_i, uint32_t leaf_j,
    uint8_t com_out[32]
) {
    aes128_set_key(ctx, leaf_seed);
    uint8_t in[32];
    uint8_t out[32];
    memcpy(in, salt, 16);
    in[0] ^= 0x02U;
    in[1] ^= (uint8_t)(rep_i);
    in[2] ^= (uint8_t)(leaf_j >> 24);
    in[3] ^= (uint8_t)(leaf_j >> 16);
    in[4] ^= (uint8_t)(leaf_j >> 8);
    in[5] ^= (uint8_t)(leaf_j);
    memcpy(in + 16, in, 16);
    in[16 + 7] ^= 0x01U;
    aes128_enc_blocks(ctx, in, out, 2);
    for (int i = 0; i < 32; i++) {
        com_out[i] = (uint8_t)(out[i] ^ in[i]);
    }
    ct_memzero(in, sizeof(in));
    ct_memzero(out, sizeof(out));
}

static void bavc_derive_node_seed(
    aes128_ctx_t *ctx,
    const uint8_t root_seed[16], const uint8_t salt[16],
    uint32_t target_u,
    uint8_t seed_out[16]
) {
    uint8_t cur[16];
    uint8_t left[16];
    uint8_t right[16];
    memcpy(cur, root_seed, 16);
    if (target_u > 1U) {
        uint32_t depth = u32_msb(target_u);
        uint32_t u = 1U;
        for (uint32_t step = depth; step > 0U; step--) {
            uint32_t bit = (target_u >> (step - 1U)) & 1U;
            bavc_expand_node_ctx(ctx, cur, salt, u, left, right);
            if (bit == 0U) {
                memcpy(cur, left, 16);
                u = 2U * u;
            } else {
                memcpy(cur, right, 16);
                u = 2U * u + 1U;
            }
        }
    }
    memcpy(seed_out, cur, 16);
    ct_memzero(cur, sizeof(cur));
    ct_memzero(left, sizeof(left));
    ct_memzero(right, sizeof(right));
}

/* Compute canonical ascending One-Tree BAVC revealed node list (and optional hidden ancestors) */
static size_t bavc_opening_indices_with_hidden_c(
    const tzk2_profile_t *p, const uint32_t delta_indices[TZK2_MAX_TAU],
    uint32_t revealed_out[256],
    uint32_t *hidden_out, size_t *n_hidden_out
) {
    uint32_t hidden[320];
    size_t n_hid = 0;
    uint32_t L_tot = p->total_leaves;

    for (uint32_t i = 0; i < p->tau; i++) {
        uint32_t u = L_tot + bavc_leaf_pos(p, i, delta_indices[i]);
        while (u >= 1U) {
            hidden[n_hid++] = u;
            u >>= 1;
        }
    }

    /* Insertion sort hidden[0..n_hid-1] (n_hid <= ~240) */
    for (size_t i = 1; i < n_hid; i++) {
        uint32_t key = hidden[i];
        size_t j = i;
        while (j > 0 && hidden[j - 1] > key) {
            hidden[j] = hidden[j - 1];
            j--;
        }
        hidden[j] = key;
    }

    /* Deduplicate in place */
    size_t uniq = 0;
    for (size_t i = 0; i < n_hid; i++) {
        if (uniq == 0 || hidden[i] != hidden[uniq - 1]) {
            hidden[uniq++] = hidden[i];
        }
    }

    if (hidden_out && n_hidden_out) {
        memcpy(hidden_out, hidden, uniq * sizeof(uint32_t));
        *n_hidden_out = uniq;
    }

    /* Binary search helper over sorted unique hidden[0..uniq-1] */
    size_t n_rev = 0;
    for (size_t i = 0; i < uniq; i++) {
        uint32_t u = hidden[i];
        if (u >= L_tot) {
            continue;
        }
        uint32_t children[2] = { 2U * u, 2U * u + 1U };
        for (int c = 0; c < 2; c++) {
            uint32_t target = children[c];
            size_t lo = i + 1, hi = uniq;
            int found = 0;
            while (lo < hi) {
                size_t mid = lo + ((hi - lo) >> 1);
                if (hidden[mid] == target) {
                    found = 1;
                    break;
                } else if (hidden[mid] < target) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if (!found && n_rev < 256U) {
                revealed_out[n_rev++] = target;
            }
        }
    }
    return n_rev;
}

static size_t bavc_opening_indices_c(
    const tzk2_profile_t *p, const uint32_t delta_indices[TZK2_MAX_TAU],
    uint32_t revealed_out[256]
) {
    return bavc_opening_indices_with_hidden_c(p, delta_indices, revealed_out, NULL, NULL);
}

static void unpack_delta_indices_c(
    gf128_t delta, const tzk2_profile_t *p, uint32_t out[TZK2_MAX_TAU]
) {
    uint32_t bit_off = 0;
    for (uint32_t i = 0; i < p->tau; i++) {
        uint32_t k = p->depths[i];
        uint32_t val = 0;
        for (uint32_t b = 0; b < k; b++) {
            uint32_t pos = bit_off + b;
            uint32_t bit;
            if (pos < 64U) {
                bit = (uint32_t)((delta.lo >> pos) & 1ULL);
            } else {
                bit = (uint32_t)((delta.hi >> (pos - 64U)) & 1ULL);
            }
            val |= bit << b;
        }
        out[i] = val;
        bit_off += k;
    }
}

/* ========================================================================= */
/* 5. Shared TZK2 math helpers: packing, instance digest, A-folding, VOLE    */
/* ========================================================================= */

static void pack_nibbles(const uint8_t *nibbles, size_t count, uint8_t *out) {
    size_t n_bytes = (count + 1U) / 2U;
    memset(out, 0, n_bytes);
    for (size_t i = 0; i < count; i++) {
        uint8_t v = (uint8_t)(nibbles[i] & 0x0FU);
        if (i & 1U) {
            out[i >> 1] |= (uint8_t)(v << 4);
        } else {
            out[i >> 1] = v;
        }
    }
}

static void compute_instance_digest(
    int n, int R, int m, const uint8_t seed_a[32], const uint8_t *y_nibbles, uint8_t out[32]
) {
    size_t y_bytes = ((size_t)m + 1U) / 2U;
    uint8_t *y_packed = (uint8_t *)malloc(y_bytes ? y_bytes : 1U);
    pack_nibbles(y_nibbles, (size_t)m, y_packed);

    uint8_t hdr[18];
    memcpy(hdr, "TRSD-ZK-INST", 12);
    store_be16(hdr + 12, (uint16_t)n);
    store_be16(hdr + 14, (uint16_t)R);
    store_be16(hdr + 16, (uint16_t)m);

    shake256_ctx_t ctx;
    shake256_init(&ctx);
    shake256_absorb(&ctx, hdr, 18);
    shake256_absorb(&ctx, seed_a, 32);
    shake256_absorb(&ctx, y_packed, y_bytes);
    shake256_finalize(&ctx);
    shake256_squeeze(&ctx, out, 32);
    free(y_packed);
}

static void derive_gamma(const uint8_t h1[32], int m, gf128_t *gamma_out) {
    shake256_ctx_t ctx;
    shake256_init(&ctx);
    shake256_absorb(&ctx, (const uint8_t *)"TRSD-ZK-GAMMA", 13);
    shake256_absorb(&ctx, h1, 32);
    shake256_finalize(&ctx);

    uint8_t blk[16];
    for (int l = 0; l < m; l++) {
        shake256_squeeze(&ctx, blk, 16);
        gamma_out[l] = gf128_load_le(blk);
    }
}

/* Fold public matrix A (expanded on-the-fly from seed_a via SHAKE-256) with public gamma */
static int fold_public_tensor(
    int n, int m, const uint8_t seed_a[32], const uint8_t *y_nibbles,
    const gf128_t *gamma, gf128_t *C_out, gf128_t *y_tilde_out
) {
    size_t n3 = (size_t)n * (size_t)n * (size_t)n;
    size_t row_bytes = (n3 + 1U) / 2U;
    memset(C_out, 0, n3 * sizeof(gf128_t));
    gf128_t y_tilde = { 0ULL, 0ULL };

    /* Exact TRSD-v0.2-A prefix: b"TRSD-v0.2-A" + struct.pack(">BHHH", 0, 16, n, m) + seed_a */
    uint8_t prefix[50];
    memcpy(prefix, "TRSD-v0.2-A", 11);
    prefix[11] = 0U;
    store_be16(prefix + 12, 16U);
    store_be16(prefix + 14, (uint16_t)n);
    store_be16(prefix + 16, (uint16_t)m);
    memcpy(prefix + 18, seed_a, 32);

    uint8_t *row_buf = (uint8_t *)malloc(4U * row_bytes);
    if (!row_buf) {
        return -1;
    }

    int l = 0;
#if defined(__x86_64__) && defined(__AVX2__)
    for (; l + 4 <= m; l += 4) {
        uint8_t *rb[4] = {
            row_buf,
            row_buf + row_bytes,
            row_buf + 2U * row_bytes,
            row_buf + 3U * row_bytes
        };
        shake256x4_expand_rows(prefix, (uint16_t)l, row_bytes, rb[0], rb[1], rb[2], rb[3]);
        for (int lane = 0; lane < 4; lane++) {
            gf128_t g = gamma[l + lane];
            gf128_t tbl[16];
            tbl[0].lo = 0ULL; tbl[0].hi = 0ULL;
            tbl[1] = g;
            tbl[2] = gf128_mul(g, GF16_E2);
            tbl[3] = gf128_xor(tbl[1], tbl[2]);
            tbl[4] = gf128_mul(g, GF16_E4);
            tbl[5] = gf128_xor(tbl[1], tbl[4]);
            tbl[6] = gf128_xor(tbl[2], tbl[4]);
            tbl[7] = gf128_xor(tbl[3], tbl[4]);
            tbl[8] = gf128_mul(g, GF16_E8);
            for (int k = 1; k < 8; k++) {
                tbl[8 + k] = gf128_xor(tbl[8], tbl[k]);
            }
            /* Public y and public A row: direct table indexing is on public data only */
            y_tilde = gf128_xor(y_tilde, tbl[y_nibbles[l + lane] & 0x0FU]);
            const uint8_t *rptr = rb[lane];
            size_t idx = 0;
            for (size_t bi = 0; bi < row_bytes; bi++) {
                uint8_t byte_val = rptr[bi];
                C_out[idx] = gf128_xor(C_out[idx], tbl[byte_val & 0x0FU]);
                idx++;
                if (idx < n3) {
                    C_out[idx] = gf128_xor(C_out[idx], tbl[byte_val >> 4]);
                    idx++;
                }
            }
        }
    }
#endif
    for (; l < m; l++) {
        uint8_t row_be[2];
        store_be16(row_be, (uint16_t)l);
        shake256_ctx_t ctx;
        shake256_init(&ctx);
        shake256_absorb(&ctx, prefix, 50);
        shake256_absorb(&ctx, row_be, 2);
        shake256_finalize(&ctx);
        shake256_squeeze(&ctx, row_buf, row_bytes);

        gf128_t g = gamma[l];
        gf128_t tbl[16];
        tbl[0].lo = 0ULL; tbl[0].hi = 0ULL;
        tbl[1] = g;
        tbl[2] = gf128_mul(g, GF16_E2);
        tbl[3] = gf128_xor(tbl[1], tbl[2]);
        tbl[4] = gf128_mul(g, GF16_E4);
        tbl[5] = gf128_xor(tbl[1], tbl[4]);
        tbl[6] = gf128_xor(tbl[2], tbl[4]);
        tbl[7] = gf128_xor(tbl[3], tbl[4]);
        tbl[8] = gf128_mul(g, GF16_E8);
        for (int k = 1; k < 8; k++) {
            tbl[8 + k] = gf128_xor(tbl[8], tbl[k]);
        }
        y_tilde = gf128_xor(y_tilde, tbl[y_nibbles[l] & 0x0FU]);
        size_t idx = 0;
        for (size_t bi = 0; bi < row_bytes; bi++) {
            uint8_t byte_val = row_buf[bi];
            C_out[idx] = gf128_xor(C_out[idx], tbl[byte_val & 0x0FU]);
            idx++;
            if (idx < n3) {
                C_out[idx] = gf128_xor(C_out[idx], tbl[byte_val >> 4]);
                idx++;
            }
        }
    }

    free(row_buf);
    *y_tilde_out = y_tilde;
    return 0;
}

/*
 * Constant-time F_2-linear bit-plane assembly:
 *   V_ext[t] = sum_{p=0}^{127} emb(nibble(planes[p], t)) * Z^p
 *            = B0(t) ^ B1(t)*E2 ^ B2(t)*E4 ^ B3(t)*E8
 * Zero secret branches, zero table lookups, only 3 gf128_mul per coordinate!
 */
static void assemble_ext_vector_ct(
    const uint8_t *planes, size_t tape_bytes, size_t count, gf128_t *out
) {
    for (size_t t = 0; t < count; t++) {
        size_t byte_idx = t >> 1;
        unsigned int shift = (unsigned int)((t & 1U) * 4U);
        gf128_t b0 = { 0ULL, 0ULL };
        gf128_t b1 = { 0ULL, 0ULL };
        gf128_t b2 = { 0ULL, 0ULL };
        gf128_t b3 = { 0ULL, 0ULL };
        for (unsigned int p = 0; p < 64U; p++) {
            uint8_t nib = (uint8_t)((planes[(size_t)p * tape_bytes + byte_idx] >> shift) & 0x0FU);
            b0.lo |= (uint64_t)(nib & 1U) << p;
            b1.lo |= (uint64_t)((nib >> 1) & 1U) << p;
            b2.lo |= (uint64_t)((nib >> 2) & 1U) << p;
            b3.lo |= (uint64_t)((nib >> 3) & 1U) << p;
        }
        for (unsigned int p = 0; p < 64U; p++) {
            uint8_t nib = (uint8_t)((planes[(size_t)(p + 64U) * tape_bytes + byte_idx] >> shift) & 0x0FU);
            b0.hi |= (uint64_t)(nib & 1U) << p;
            b1.hi |= (uint64_t)((nib >> 1) & 1U) << p;
            b2.hi |= (uint64_t)((nib >> 2) & 1U) << p;
            b3.hi |= (uint64_t)((nib >> 3) & 1U) << p;
        }
        gf128_t v = b0;
        v = gf128_xor(v, gf128_mul(b1, GF16_E2));
        v = gf128_xor(v, gf128_mul(b2, GF16_E4));
        v = gf128_xor(v, gf128_mul(b3, GF16_E8));
        out[t] = v;
    }
}

/* Unconditional constant-time degree-3 prover contraction (zero secret branches) */
static int prover_deg3_coeffs_ct(
    const gf128_t *C, int n, int R, const uint8_t *w_flat, const gf128_t *V_wit,
    gf128_t *A0_out, gf128_t *A1_out, gf128_t *A2_out
) {
    size_t nn = (size_t)n;
    size_t n2 = nn * nn;
    gf128_t *M_V = (gf128_t *)malloc(n2 * sizeof(gf128_t));
    gf128_t *M_u = (gf128_t *)malloc(n2 * sizeof(gf128_t));
    gf128_t *u_emb = (gf128_t *)malloc(nn * sizeof(gf128_t));
    gf128_t *v_emb = (gf128_t *)malloc(nn * sizeof(gf128_t));
    gf128_t *w_emb = (gf128_t *)malloc(nn * sizeof(gf128_t));
    if (!M_V || !M_u || !u_emb || !v_emb || !w_emb) {
        free(M_V); free(M_u); free(u_emb); free(v_emb); free(w_emb);
        return -1;
    }

    gf128_t A0 = { 0ULL, 0ULL };
    gf128_t A1 = { 0ULL, 0ULL };
    gf128_t A2 = { 0ULL, 0ULL };

    for (int a = 0; a < R; a++) {
        size_t off = (size_t)a * 3U * nn;
        const uint8_t *u_fq = w_flat + off;
        const uint8_t *v_fq = w_flat + off + nn;
        const uint8_t *w_fq = w_flat + off + 2U * nn;
        const gf128_t *Vu = V_wit + off;
        const gf128_t *Vv = V_wit + off + nn;
        const gf128_t *Vw = V_wit + off + 2U * nn;

        for (size_t i = 0; i < nn; i++) {
            u_emb[i] = ct_gf16_emb(u_fq[i]);
            v_emb[i] = ct_gf16_emb(v_fq[i]);
            w_emb[i] = ct_gf16_emb(w_fq[i]);
        }

        /* Mode-0 contraction: (i, j, k) -> (j, k) */
        for (size_t jk = 0; jk < n2; jk++) {
            gf128_t sv = { 0ULL, 0ULL };
            gf128_t su = { 0ULL, 0ULL };
            for (size_t i = 0; i < nn; i++) {
                gf128_t c_val = C[i * n2 + jk];
                sv = gf128_xor(sv, gf128_mul(c_val, Vu[i]));
                su = gf128_xor(su, gf128_mul(c_val, u_emb[i]));
            }
            M_V[jk] = sv;
            M_u[jk] = su;
        }

        /* Mode-1 & Mode-2 contractions: (j, k) -> scalar */
        for (size_t k = 0; k < nn; k++) {
            gf128_t p_VV = { 0ULL, 0ULL };
            gf128_t p_uV = { 0ULL, 0ULL };
            gf128_t p_Vv = { 0ULL, 0ULL };
            gf128_t p_uv = { 0ULL, 0ULL };
            for (size_t j = 0; j < nn; j++) {
                gf128_t mv = M_V[j * nn + k];
                gf128_t mu = M_u[j * nn + k];
                p_VV = gf128_xor(p_VV, gf128_mul(mv, Vv[j]));
                p_uV = gf128_xor(p_uV, gf128_mul(mu, Vv[j]));
                p_Vv = gf128_xor(p_Vv, gf128_mul(mv, v_emb[j]));
                p_uv = gf128_xor(p_uv, gf128_mul(mu, v_emb[j]));
            }
            gf128_t p_lin = gf128_xor(p_uV, p_Vv);
            A0 = gf128_xor(A0, gf128_mul(p_VV, Vw[k]));
            A1 = gf128_xor(A1, gf128_xor(gf128_mul(p_lin, Vw[k]), gf128_mul(p_VV, w_emb[k])));
            A2 = gf128_xor(A2, gf128_xor(gf128_mul(p_uv,  Vw[k]), gf128_mul(p_lin, w_emb[k])));
        }
    }

    ct_memzero(M_V, n2 * sizeof(gf128_t));
    ct_memzero(M_u, n2 * sizeof(gf128_t));
    ct_memzero(u_emb, nn * sizeof(gf128_t));
    ct_memzero(v_emb, nn * sizeof(gf128_t));
    ct_memzero(w_emb, nn * sizeof(gf128_t));
    free(M_V); free(M_u); free(u_emb); free(v_emb); free(w_emb);

    *A0_out = A0;
    *A1_out = A1;
    *A2_out = A2;
    return 0;
}

static gf128_t verifier_fc_q(const gf128_t *C, int n, int R, const gf128_t *Q_wit) {
    size_t nn = (size_t)n;
    size_t n2 = nn * nn;
    gf128_t total = { 0ULL, 0ULL };
    for (int a = 0; a < R; a++) {
        size_t off = (size_t)a * 3U * nn;
        const gf128_t *qu = Q_wit + off;
        const gf128_t *qv = Q_wit + off + nn;
        const gf128_t *qw = Q_wit + off + 2U * nn;
        for (size_t i = 0; i < nn; i++) {
            gf128_t si = { 0ULL, 0ULL };
            size_t base_i = i * n2;
            for (size_t j = 0; j < nn; j++) {
                gf128_t sj = { 0ULL, 0ULL };
                size_t base_ij = base_i + j * nn;
                for (size_t k = 0; k < nn; k++) {
                    sj = gf128_xor(sj, gf128_mul(C[base_ij + k], qw[k]));
                }
                si = gf128_xor(si, gf128_mul(qv[j], sj));
            }
            total = gf128_xor(total, gf128_mul(qu[i], si));
        }
    }
    return total;
}

static inline void xor_bytes(uint8_t *dst, const uint8_t *src, size_t n) {
    size_t i = 0;
#if defined(__x86_64__) && defined(__AVX2__)
    for (; i + 32U <= n; i += 32U) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(dst + i));
        __m256i b = _mm256_loadu_si256((const __m256i *)(src + i));
        _mm256_storeu_si256((__m256i *)(dst + i), _mm256_xor_si256(a, b));
    }
#endif
    for (; i + 8U <= n; i += 8U) {
        uint64_t a, b;
        memcpy(&a, dst + i, 8);
        memcpy(&b, src + i, 8);
        a ^= b;
        memcpy(dst + i, &a, 8);
    }
    for (; i < n; i++) {
        dst[i] ^= src[i];
    }
}

/* ========================================================================= */
/* 6. Public C API: trsd_tzk2_prove & trsd_tzk2_verify                       */
/* ========================================================================= */

#define TZK3_HEADER_LEN     107U
#define TZK3_CHECK_BYTES    18U
#define TZK3_CHECK_NIBBLES  36U
#define TZK3_SK_PRF_LEN     32U

/*
 * TZK3 VOLE consistency hash (GF(2)-linear, 144-bit output):
 *   H(x) = M * x[0 : main_bits]  XOR  x[main_bits : main_bits + 144],
 * column t of M = bytes [18t, 18t+18) of SHAKE256("TRSD-ZK3-CHI" || h1).
 * Hashes `count` vectors with byte stride `stride`; out = count * 18 bytes.
 * Bit selection is mask-based (no secret-dependent branches or indices).
 */
static void vole_check_hash(
    const uint8_t h1[32], size_t main_bits,
    const uint8_t *vecs, size_t stride, size_t count, uint8_t *out
) {
    shake256_ctx_t ctx;
    shake256_init(&ctx);
    shake256_absorb(&ctx, (const uint8_t *)"TRSD-ZK3-CHI", 12);
    shake256_absorb(&ctx, h1, 32);
    shake256_finalize(&ctx);
    memset(out, 0, count * TZK3_CHECK_BYTES);
    uint8_t col[TZK3_CHECK_BYTES];
    for (size_t t = 0; t < main_bits; t++) {
        shake256_squeeze(&ctx, col, TZK3_CHECK_BYTES);
        for (size_t k = 0; k < count; k++) {
            uint8_t bit = (uint8_t)((vecs[k * stride + (t >> 3)] >> (t & 7U)) & 1U);
            uint8_t mask = (uint8_t)(0U - bit);
            uint8_t *o = out + k * TZK3_CHECK_BYTES;
            for (size_t j = 0; j < TZK3_CHECK_BYTES; j++) {
                o[j] ^= (uint8_t)(col[j] & mask);
            }
        }
    }
    size_t main_bytes = main_bits >> 3;
    for (size_t k = 0; k < count; k++) {
        for (size_t j = 0; j < TZK3_CHECK_BYTES; j++) {
            out[k * TZK3_CHECK_BYTES + j] ^= vecs[k * stride + main_bytes + j];
        }
    }
    ct_memzero(&ctx, sizeof(ctx));
}

typedef struct {
    uint8_t root_seed[16];
    gf128_t u_star0;
    gf128_t v_star0;
    gf128_t u_star1;
    gf128_t v_star1;
    gf128_t A0;
    gf128_t A1;
    gf128_t A2;
    gf128_t A0_tilde;
    uint8_t A0_b[16];
    shake256_ctx_t h2_ctx;
} tzk2_secret_locals_t;

static int tzk2_grind_chal_bounded(
    const uint8_t h2[32],
    const tzk2_profile_t *prof,
    uint32_t max_ctr,
    uint32_t *ctr_out,
    uint32_t delta_indices[TZK2_MAX_TAU],
    uint32_t revealed[256],
    size_t *n_revealed_out
) {
    uint16_t w_mask = (uint16_t)((1U << prof->w_grind) - 1U);
    uint8_t chal_in[49];
    memcpy(chal_in, "TRSD-ZK2-CHAL", 13);
    chal_in[7] = (uint8_t)('0' + prof->version);
    memcpy(chal_in + 13, h2, 32);

    uint64_t limit = (uint64_t)max_ctr;
    uint64_t c = 0ULL;

#if defined(__x86_64__) && defined(__AVX2__)
    while (c + 3ULL <= limit) {
        uint8_t raw4[4][18];
        shake256x4_chal4(chal_in, (uint32_t)c, raw4);
        for (uint32_t lane = 0; lane < 4U; lane++) {
            uint16_t w_bits = (uint16_t)(((uint16_t)raw4[lane][16] << 8) | raw4[lane][17]);
            if ((w_bits & w_mask) == 0U) {
                gf128_t delta = gf128_load_le(raw4[lane]);
                unpack_delta_indices_c(delta, prof, delta_indices);
                size_t n_rev = bavc_opening_indices_c(prof, delta_indices, revealed);
                if (n_rev <= (size_t)prof->t_open) {
                    *ctr_out = (uint32_t)(c + (uint64_t)lane);
                    *n_revealed_out = n_rev;
                    return 0;
                }
            }
        }
        c += 4ULL;
    }
#endif
    for (; c <= limit; c++) {
        store_be32(chal_in + 45, (uint32_t)c);
        uint8_t raw[18];
        shake256_ctx_t ctx;
        shake256_init(&ctx);
        shake256_absorb(&ctx, chal_in, 49);
        shake256_finalize(&ctx);
        shake256_squeeze(&ctx, raw, 18);

        uint16_t w_bits = (uint16_t)(((uint16_t)raw[16] << 8) | raw[17]);
        if ((w_bits & w_mask) == 0U) {
            gf128_t delta = gf128_load_le(raw);
            unpack_delta_indices_c(delta, prof, delta_indices);
            size_t n_rev = bavc_opening_indices_c(prof, delta_indices, revealed);
            if (n_rev <= (size_t)prof->t_open) {
                *ctr_out = (uint32_t)c;
                *n_revealed_out = n_rev;
                return 0;
            }
        }
    }
    return -6;
}

static int tzk_prove_impl(
    uint32_t version,
    int n, int R, int m,
    const uint8_t *seed_a,
    const uint8_t *y_nibbles,
    const uint8_t *w_nibbles,
    const uint8_t *sk_prf,
    const uint8_t *msg, size_t msg_len,
    int profile_id,
    const uint8_t salt[16],
    uint8_t *proof_out, size_t proof_cap, size_t *proof_len_out
) {
    tzk2_profile_t prof;
    if (n <= 0 || R <= 0 || m <= 0 || get_profile(profile_id, &prof) != 0 ||
        prof.version != version) {
        return -1;
    }
    size_t L = 3U * (size_t)R * (size_t)n;
    size_t L_vole = L + 64U;
    size_t L_ext = L_vole + (version == 3U ? TZK3_CHECK_NIBBLES : 0U);
    size_t header_len = (version == 3U) ? TZK3_HEADER_LEN : TZK2_HEADER_LEN;
    size_t wit_bytes = (L + 1U) / 2U;
    size_t tape_bytes = (L_ext + 1U) / 2U;
    size_t corr_len = (size_t)(prof.tau - 1U) * tape_bytes;
    size_t bavc_nodes_len = (size_t)prof.t_open * TZK2_SEED_LEN;
    size_t hid_coms_len = (size_t)prof.tau * TZK2_COM_LEN;
    size_t expected_len = header_len + wit_bytes + corr_len + bavc_nodes_len + hid_coms_len;
    if (proof_cap < expected_len) {
        return -2;
    }

    uint32_t L_tot = prof.total_leaves;
    size_t tape_blocks = (tape_bytes + 15U) / 16U;
    size_t aes_buf_bytes = (2U + tape_blocks) * 16U;
    size_t n3 = (size_t)n * (size_t)n * (size_t)n;

    uint8_t *u_trees    = (uint8_t *)calloc((size_t)prof.tau, tape_bytes);
    uint8_t *v_planes   = (uint8_t *)calloc(128U, tape_bytes);
    uint8_t *cur_tape   = (uint8_t *)malloc(tape_bytes);
    uint8_t *aes_in     = (uint8_t *)malloc(aes_buf_bytes);
    uint8_t *aes_out    = (uint8_t *)malloc(aes_buf_bytes);
    uint8_t *w_packed   = (uint8_t *)malloc(wit_bytes);
    uint8_t *d_bytes    = (uint8_t *)malloc(wit_bytes);
    uint8_t *corrs      = (uint8_t *)malloc(corr_len ? corr_len : 1U);
    gf128_t *gamma      = (gf128_t *)malloc((size_t)m * sizeof(gf128_t));
    gf128_t *C_tensor   = (gf128_t *)malloc(n3 * sizeof(gf128_t));
    gf128_t *V_ext      = (gf128_t *)malloc(L_ext * sizeof(gf128_t));

    if (!u_trees || !v_planes || !cur_tape || !aes_in || !aes_out || !w_packed ||
        !d_bytes || !corrs || !gamma || !C_tensor || !V_ext) {
        free(u_trees); free(v_planes); free(cur_tape); free(aes_in); free(aes_out);
        free(w_packed); free(d_bytes); free(corrs); free(gamma);
        free(C_tensor); free(V_ext);
        return -3;
    }

    int rc = 0;
    uint8_t inst_hash[32];
    tzk2_secret_locals_t sec;
    memset(&sec, 0, sizeof(sec));
    uint8_t *root_seed = sec.root_seed;
    aes128_ctx_t aes_ctxs[4];
    bavc_dfs_node_t tree_nodes[24];
    memset(tree_nodes, 0, sizeof(tree_nodes));
    compute_instance_digest(n, R, m, seed_a, y_nibbles, inst_hash);
    pack_nibbles(w_nibbles, L, w_packed);

    /* 1. Hedged deterministic root seed */
    {
        shake256_ctx_t ctx;
        shake256_init(&ctx);
        absorb_label_v(&ctx, "TRSD-ZK2-ROOT", 13, version);
        if (version == 3U) {
            /* TZK3: root seed from an independent secret PRF key, not from the witness. */
            shake256_absorb(&ctx, sk_prf, TZK3_SK_PRF_LEN);
            shake256_absorb(&ctx, salt, 16);
            shake256_absorb(&ctx, inst_hash, 32);
            shake256_absorb(&ctx, msg, msg_len);
        } else {
            shake256_absorb(&ctx, salt, 16);
            shake256_absorb(&ctx, inst_hash, 32);
            shake256_absorb(&ctx, msg, msg_len);
            shake256_absorb(&ctx, w_packed, wit_bytes);
        }
        shake256_finalize(&ctx);
        shake256_squeeze(&ctx, root_seed, 16);
        ct_memzero(&ctx, sizeof(ctx));
    }

    /* 2-4. Streaming Two-Pass DFS One-Tree BAVC (< 32 KB RAM, 0 MB tree_nodes/leaf_coms) */
    size_t plane_offsets[TZK2_MAX_TAU];
    tcom_stream_t tcom_stream;
    {
        size_t poff = 0;
        for (uint32_t i = 0; i < prof.tau; i++) {
            plane_offsets[i] = poff;
            poff += prof.depths[i];
        }
        tcom_stream_init(&tcom_stream, &prof, salt);
    }

    {
        uint32_t d_top = u32_msb(L_tot);
        int is_pow2 = ((L_tot & (L_tot - 1U)) == 0U);
        uint32_t split_pow2 = is_pow2 ? L_tot : (1U << (d_top + 1U));
        uint8_t com_tmp[TZK2_COM_LEN];
        uint8_t batch_seeds[4][TZK2_SEED_LEN];
        uint32_t batch_rep[4];
        uint32_t batch_leaf[4];
        size_t batch_cnt = 0;
#if defined(__x86_64__) && defined(__AES__)
        __m128i salt_m_leaf = _mm_loadu_si128((const __m128i *)salt);
#endif

        for (int pass = 0; pass < 2; pass++) {
            if (!bavc_subtree_in_pass(1U, L_tot, d_top, split_pow2, is_pow2, pass)) {
                continue;
            }
            size_t sp = 0;
            tree_nodes[sp].node = 1U;
            memcpy(tree_nodes[sp].seed, root_seed, TZK2_SEED_LEN);
            tree_nodes[sp].has_seed = 1U;
            sp++;

            while (sp > 0U) {
                sp--;
                bavc_dfs_node_t item = tree_nodes[sp];
                uint32_t u = item.node;
                if (u >= L_tot) {
                    uint32_t rep_i = 0, leaf_j = 0;
                    bavc_pos_to_rep_leaf(&prof, u - L_tot, &rep_i, &leaf_j);
                    memcpy(batch_seeds[batch_cnt], item.seed, TZK2_SEED_LEN);
                    batch_rep[batch_cnt] = rep_i;
                    batch_leaf[batch_cnt] = leaf_j;
                    batch_cnt++;

                    if (batch_cnt == 4U) {
#if defined(__x86_64__) && defined(__AES__)
                        aes128_set_key4(
                            aes_ctxs, batch_seeds[0], batch_seeds[1], batch_seeds[2], batch_seeds[3]
                        );
                        for (size_t lane = 0; lane < 4U; lane++) {
                            uint32_t ri = batch_rep[lane];
                            uint32_t lj = batch_leaf[lane];
                            bavc_leaf_eval_prekey_aesni(
                                &aes_ctxs[lane], salt_m_leaf, ri, lj, tape_bytes, com_tmp, cur_tape
                            );
                            tcom_stream_absorb32(&tcom_stream, ri, com_tmp);
                            xor_bytes(u_trees + (size_t)ri * tape_bytes, cur_tape, tape_bytes);
                            uint8_t *v_i = v_planes + plane_offsets[ri] * tape_bytes;
                            uint32_t depth = prof.depths[ri];
                            for (uint32_t b = 0; b < depth; b++) {
                                if (((lj >> b) & 1U) != 0U) {
                                    xor_bytes(v_i + (size_t)b * tape_bytes, cur_tape, tape_bytes);
                                }
                            }
                        }
#else
                        for (size_t lane = 0; lane < 4U; lane++) {
                            uint32_t ri = batch_rep[lane];
                            uint32_t lj = batch_leaf[lane];
                            bavc_leaf_commit_and_tape_ctx(
                                &aes_ctxs[0], batch_seeds[lane], salt, ri, lj, tape_bytes,
                                com_tmp, cur_tape, aes_in, aes_out
                            );
                            tcom_stream_absorb32(&tcom_stream, ri, com_tmp);
                            xor_bytes(u_trees + (size_t)ri * tape_bytes, cur_tape, tape_bytes);
                            uint8_t *v_i = v_planes + plane_offsets[ri] * tape_bytes;
                            uint32_t depth = prof.depths[ri];
                            for (uint32_t b = 0; b < depth; b++) {
                                if (((lj >> b) & 1U) != 0U) {
                                    xor_bytes(v_i + (size_t)b * tape_bytes, cur_tape, tape_bytes);
                                }
                            }
                        }
#endif
                        batch_cnt = 0;
                    }
                } else {
                    uint8_t left_s[TZK2_SEED_LEN], right_s[TZK2_SEED_LEN];
                    bavc_expand_node_ctx(&aes_ctxs[0], item.seed, salt, u, left_s, right_s);
                    uint32_t right = 2U * u + 1U;
                    uint32_t left = 2U * u;
                    if (bavc_subtree_in_pass(right, L_tot, d_top, split_pow2, is_pow2, pass)) {
                        tree_nodes[sp].node = right;
                        memcpy(tree_nodes[sp].seed, right_s, TZK2_SEED_LEN);
                        tree_nodes[sp].has_seed = 1U;
                        sp++;
                    }
                    if (bavc_subtree_in_pass(left, L_tot, d_top, split_pow2, is_pow2, pass)) {
                        tree_nodes[sp].node = left;
                        memcpy(tree_nodes[sp].seed, left_s, TZK2_SEED_LEN);
                        tree_nodes[sp].has_seed = 1U;
                        sp++;
                    }
                    ct_memzero(left_s, sizeof(left_s));
                    ct_memzero(right_s, sizeof(right_s));
                }
            }
        }

        for (size_t lane = 0; lane < batch_cnt; lane++) {
            uint32_t ri = batch_rep[lane];
            uint32_t lj = batch_leaf[lane];
            bavc_leaf_commit_and_tape_ctx(
                &aes_ctxs[0], batch_seeds[lane], salt, ri, lj, tape_bytes,
                com_tmp, cur_tape, aes_in, aes_out
            );
            tcom_stream_absorb32(&tcom_stream, ri, com_tmp);
            xor_bytes(u_trees + (size_t)ri * tape_bytes, cur_tape, tape_bytes);
            uint8_t *v_i = v_planes + plane_offsets[ri] * tape_bytes;
            uint32_t depth = prof.depths[ri];
            for (uint32_t b = 0; b < depth; b++) {
                if (((lj >> b) & 1U) != 0U) {
                    xor_bytes(v_i + (size_t)b * tape_bytes, cur_tape, tape_bytes);
                }
            }
        }
        ct_memzero(batch_seeds, sizeof(batch_seeds));
        ct_memzero(com_tmp, sizeof(com_tmp));
    }
    ct_memzero(aes_ctxs, sizeof(aes_ctxs));

    uint8_t tree_com_hashes[TZK2_MAX_TAU * 32U];
    tcom_stream_finalize(&tcom_stream, tree_com_hashes);
    ct_memzero(&tcom_stream, sizeof(tcom_stream));

    uint8_t com_root[32];
    {
        shake256_ctx_t ctx;
        shake256_init(&ctx);
        absorb_label_v(&ctx, "TRSD-ZK2-CROOT", 14, version);
        shake256_absorb(&ctx, tree_com_hashes, (size_t)prof.tau * 32U);
        shake256_finalize(&ctx);
        shake256_squeeze(&ctx, com_root, 32);
    }
    CT_DECLASSIFY(com_root, sizeof(com_root));  /* hash of hiding tree commitments: public */

    /* 5. Consistency corrections corr_i = u^(0) ^ u^(i) and masked witness d = W ^ u^(0)_{0:L} */
    const uint8_t *u0 = u_trees;
    for (uint32_t i = 1; i < prof.tau; i++) {
        uint8_t *dst = corrs + (size_t)(i - 1U) * tape_bytes;
        const uint8_t *ui = u_trees + (size_t)i * tape_bytes;
        for (size_t b = 0; b < tape_bytes; b++) {
            dst[b] = (uint8_t)(u0[b] ^ ui[b]);
        }
    }
    for (size_t b = 0; b < wit_bytes; b++) {
        d_bytes[b] = (uint8_t)(w_packed[b] ^ u0[b]);
    }
    if (L & 1U) {
        d_bytes[wit_bytes - 1U] &= 0x0FU;
    }
    CT_DECLASSIFY(corrs, corr_len);        /* one-time-pad consistency corrections: public */
    CT_DECLASSIFY(d_bytes, wit_bytes);     /* witness masked by VOLE tape u^(0): public */

    /* 6. Fiat-Shamir H1 -> gamma -> public tensor fold */
    uint8_t h1[32];
    {
        shake256_ctx_t ctx;
        shake256_init(&ctx);
        absorb_label_v(&ctx, "TRSD-ZK2-H1", 11, version);
        shake256_absorb(&ctx, inst_hash, 32);
        shake256_absorb(&ctx, msg, msg_len);
        shake256_absorb(&ctx, salt, 16);
        shake256_absorb(&ctx, com_root, 32);
        shake256_absorb(&ctx, corrs, corr_len);
        shake256_absorb(&ctx, d_bytes, wit_bytes);
        shake256_finalize(&ctx);
        shake256_squeeze(&ctx, h1, 32);
    }
    derive_gamma(h1, m, gamma);
    gf128_t y_tilde_unused;
    if (fold_public_tensor(n, m, seed_a, y_nibbles, gamma, C_tensor, &y_tilde_unused) != 0) {
        rc = -4;
        goto cleanup;
    }

    /* 7. Constant-time VOLE extension assembly & degree-3 QuickSilver coefficients */
    /* 6b. TZK3 VOLE consistency check: u~ = H(u0), V~_p = H(v_p), h_V = SHAKE(V~) */
    uint8_t u_tilde[TZK3_CHECK_BYTES];
    uint8_t h_v[32];
    if (version == 3U) {
        uint8_t *v_tilde = (uint8_t *)malloc(128U * TZK3_CHECK_BYTES);
        if (!v_tilde) {
            rc = -3;
            goto cleanup;
        }
        vole_check_hash(h1, 4U * L_vole, u0, tape_bytes, 1U, u_tilde);
        vole_check_hash(h1, 4U * L_vole, v_planes, tape_bytes, 128U, v_tilde);
        shake256_ctx_t ctx;
        shake256_init(&ctx);
        shake256_absorb(&ctx, (const uint8_t *)"TRSD-ZK3-HV", 11);
        shake256_absorb(&ctx, v_tilde, 128U * TZK3_CHECK_BYTES);
        shake256_finalize(&ctx);
        shake256_squeeze(&ctx, h_v, 32);
        ct_memzero(&ctx, sizeof(ctx));
        ct_memzero(v_tilde, 128U * TZK3_CHECK_BYTES);
        free(v_tilde);
        CT_DECLASSIFY(u_tilde, sizeof(u_tilde)); /* masked by the hiding block r: public */
        CT_DECLASSIFY(h_v, sizeof(h_v));
    }

    assemble_ext_vector_ct(v_planes, tape_bytes, L_vole, V_ext);

    for (unsigned int s = 0; s < 32U; s++) {
        size_t idx0 = L + (size_t)s;
        size_t idx1 = L + 32U + (size_t)s;
        uint8_t nib0 = (uint8_t)((u0[idx0 >> 1] >> ((idx0 & 1U) * 4U)) & 0x0FU);
        uint8_t nib1 = (uint8_t)((u0[idx1 >> 1] >> ((idx1 & 1U) * 4U)) & 0x0FU);
        sec.u_star0 = gf128_xor(sec.u_star0, gf128_mul_z_pow(ct_gf16_emb(nib0), s));
        sec.v_star0 = gf128_xor(sec.v_star0, gf128_mul_z_pow(V_ext[idx0], s));
        sec.u_star1 = gf128_xor(sec.u_star1, gf128_mul_z_pow(ct_gf16_emb(nib1), s));
        sec.v_star1 = gf128_xor(sec.v_star1, gf128_mul_z_pow(V_ext[idx1], s));
    }

    if (prover_deg3_coeffs_ct(C_tensor, n, R, w_nibbles, V_ext, &sec.A0, &sec.A1, &sec.A2) != 0) {
        rc = -5;
        goto cleanup;
    }
    sec.A0_tilde = gf128_xor(sec.A0, sec.v_star0);
    gf128_t A1_tilde = gf128_xor(gf128_xor(sec.A1, sec.u_star0), sec.v_star1);
    gf128_t A2_tilde = gf128_xor(sec.A2, sec.u_star1);

    uint8_t A1_b[16], A2_b[16];
    gf128_store_le(sec.A0_b, sec.A0_tilde);
    gf128_store_le(A1_b, A1_tilde);
    gf128_store_le(A2_b, A2_tilde);

    /* 8. Fiat-Shamir H2 -> bounded lightweight grinding over CHAL (w_grind + T_open) */
    uint8_t h2[32];
    shake256_init(&sec.h2_ctx);
    absorb_label_v(&sec.h2_ctx, "TRSD-ZK2-H2", 11, version);
    shake256_absorb(&sec.h2_ctx, h1, 32);
    if (version == 3U) {
        shake256_absorb(&sec.h2_ctx, u_tilde, TZK3_CHECK_BYTES);
        shake256_absorb(&sec.h2_ctx, h_v, 32);
    }
    shake256_absorb(&sec.h2_ctx, sec.A0_b, 16);
    shake256_absorb(&sec.h2_ctx, A1_b, 16);
    shake256_absorb(&sec.h2_ctx, A2_b, 16);
    shake256_finalize(&sec.h2_ctx);
    shake256_squeeze(&sec.h2_ctx, h2, 32);
    CT_DECLASSIFY(A1_b, sizeof(A1_b));     /* masked QuickSilver coefficients: public */
    CT_DECLASSIFY(A2_b, sizeof(A2_b));
    CT_DECLASSIFY(h2, sizeof(h2));         /* Fiat-Shamir challenge hash: public */

    uint32_t ctr = 0;
    uint32_t delta_indices[TZK2_MAX_TAU];
    uint32_t revealed[256];
    size_t n_revealed = 0;
    rc = tzk2_grind_chal_bounded(h2, &prof, 0xFFFFFFFFU, &ctr, delta_indices, revealed, &n_revealed);
    if (rc != 0) {
        goto cleanup;
    }

    /* 9. Serialize fixed-length TZK2 proof */
    size_t pos = 0;
    memcpy(proof_out + pos, version == 3U ? "TZK3" : "TZK2", 4); pos += 4;
    proof_out[pos++] = (uint8_t)prof.profile_id;
    memcpy(proof_out + pos, salt, 16); pos += 16;
    store_be32(proof_out + pos, ctr); pos += 4;
    memcpy(proof_out + pos, A1_b, 16); pos += 16;
    memcpy(proof_out + pos, A2_b, 16); pos += 16;
    memcpy(proof_out + pos, h2, 32); pos += 32;
    if (version == 3U) {
        memcpy(proof_out + pos, u_tilde, TZK3_CHECK_BYTES); pos += TZK3_CHECK_BYTES;
    }
    memcpy(proof_out + pos, d_bytes, wit_bytes); pos += wit_bytes;
    memcpy(proof_out + pos, corrs, corr_len); pos += corr_len;

    for (size_t k = 0; k < n_revealed; k++) {
        bavc_derive_node_seed(&aes_ctxs[0], root_seed, salt, revealed[k], proof_out + pos);
        pos += TZK2_SEED_LEN;
    }
    size_t pad_nodes = (size_t)prof.t_open - n_revealed;
    if (pad_nodes > 0U) {
        memset(proof_out + pos, 0, pad_nodes * TZK2_SEED_LEN);
        pos += pad_nodes * TZK2_SEED_LEN;
    }
    for (uint32_t i = 0; i < prof.tau; i++) {
        uint8_t leaf_seed[TZK2_SEED_LEN];
        uint32_t leaf_u = L_tot + bavc_leaf_pos(&prof, i, delta_indices[i]);
        bavc_derive_node_seed(&aes_ctxs[0], root_seed, salt, leaf_u, leaf_seed);
        bavc_leaf_commit_only_ctx(
            &aes_ctxs[0], leaf_seed, salt, i, delta_indices[i], proof_out + pos
        );
        ct_memzero(leaf_seed, sizeof(leaf_seed));
        pos += TZK2_COM_LEN;
    }
    *proof_len_out = pos;
    CT_DECLASSIFY(proof_out, pos);         /* serialized proof: public by design */

cleanup:
    ct_memzero(root_seed, sizeof(sec.root_seed));
    ct_memzero(&sec, sizeof(sec));
    ct_memzero(aes_ctxs, sizeof(aes_ctxs));
    ct_memzero(tree_nodes, sizeof(tree_nodes));
    ct_memzero(u_trees, (size_t)prof.tau * tape_bytes);
    ct_memzero(v_planes, 128U * tape_bytes);
    ct_memzero(cur_tape, tape_bytes);
    ct_memzero(aes_in, aes_buf_bytes);
    ct_memzero(aes_out, aes_buf_bytes);
    ct_memzero(w_packed, wit_bytes);
    ct_memzero(V_ext, L_ext * sizeof(gf128_t));
    free(u_trees); free(v_planes);
    free(cur_tape); free(aes_in); free(aes_out);
    free(w_packed); free(d_bytes); free(corrs); free(gamma);
    free(C_tensor); free(V_ext);
    return rc;
}

int trsd_tzk2_prove(
    int n, int R, int m,
    const uint8_t *seed_a,
    const uint8_t *y_nibbles,
    const uint8_t *w_nibbles,
    const uint8_t *msg, size_t msg_len,
    int profile_id,
    const uint8_t salt[16],
    uint8_t *proof_out, size_t proof_cap, size_t *proof_len_out
) {
    return tzk_prove_impl(2U, n, R, m, seed_a, y_nibbles, w_nibbles, NULL, msg, msg_len,
                          profile_id, salt, proof_out, proof_cap, proof_len_out);
}

/* TZK3 prover (profiles 21-23): TZK2 + VOLE consistency check + root seed from sk_prf. */
int trsd_tzk3_prove(
    int n, int R, int m,
    const uint8_t *seed_a,
    const uint8_t *y_nibbles,
    const uint8_t *w_nibbles,
    const uint8_t sk_prf[32],
    const uint8_t *msg, size_t msg_len,
    int profile_id,
    const uint8_t salt[16],
    uint8_t *proof_out, size_t proof_cap, size_t *proof_len_out
) {
    if (sk_prf == NULL) {
        return -1;
    }
    return tzk_prove_impl(3U, n, R, m, seed_a, y_nibbles, w_nibbles, sk_prf, msg, msg_len,
                          profile_id, salt, proof_out, proof_cap, proof_len_out);
}

static int tzk_verify_impl(
    uint32_t version,
    int n, int R, int m,
    const uint8_t *seed_a,
    const uint8_t *y_nibbles,
    const uint8_t *msg, size_t msg_len,
    const uint8_t *proof, size_t proof_len
) {
    size_t header_len = (version == 3U) ? TZK3_HEADER_LEN : TZK2_HEADER_LEN;
    if (n <= 0 || R <= 0 || m <= 0 || proof_len < header_len) {
        return 0;
    }
    if (memcmp(proof, version == 3U ? "TZK3" : "TZK2", 4) != 0) {
        return 0;
    }
    tzk2_profile_t prof;
    if (get_profile((int)proof[4], &prof) != 0 || prof.version != version) {
        return 0;
    }

    size_t L = 3U * (size_t)R * (size_t)n;
    size_t L_vole = L + 64U;
    size_t L_ext = L_vole + (version == 3U ? TZK3_CHECK_NIBBLES : 0U);
    size_t wit_bytes = (L + 1U) / 2U;
    size_t tape_bytes = (L_ext + 1U) / 2U;
    size_t corr_len = (size_t)(prof.tau - 1U) * tape_bytes;
    size_t bavc_nodes_len = (size_t)prof.t_open * TZK2_SEED_LEN;
    size_t hid_coms_len = (size_t)prof.tau * TZK2_COM_LEN;
    size_t expected_len = header_len + wit_bytes + corr_len + bavc_nodes_len + hid_coms_len;
    if (proof_len != expected_len) {
        return 0;
    }

    const uint8_t *salt = proof + 5;
    uint32_t ctr = load_be32(proof + 21);
    const uint8_t *A1_b = proof + 25;
    const uint8_t *A2_b = proof + 41;
    const uint8_t *h2   = proof + 57;
    const uint8_t *u_tilde = proof + TZK2_HEADER_LEN; /* TZK3 only */
    const uint8_t *d_bytes = proof + header_len;
    const uint8_t *corrs_bytes = d_bytes + wit_bytes;
    const uint8_t *bavc_nodes_bytes = corrs_bytes + corr_len;
    const uint8_t *hid_coms_bytes = bavc_nodes_bytes + bavc_nodes_len;

    /* 1. Verify grinding and T_open bound */
    uint8_t chal_in[49];
    uint8_t chal_raw[18];
    memcpy(chal_in, "TRSD-ZK2-CHAL", 13);
    chal_in[7] = (uint8_t)('0' + version);
    memcpy(chal_in + 13, h2, 32);
    store_be32(chal_in + 45, ctr);
    {
        shake256_ctx_t ctx;
        shake256_init(&ctx);
        shake256_absorb(&ctx, chal_in, 49);
        shake256_finalize(&ctx);
        shake256_squeeze(&ctx, chal_raw, 18);
    }
    uint16_t w_mask = (uint16_t)((1U << prof.w_grind) - 1U);
    uint16_t w_bits = (uint16_t)(((uint16_t)chal_raw[16] << 8) | chal_raw[17]);
    if ((w_bits & w_mask) != 0U) {
        return 0;
    }

    gf128_t delta = gf128_load_le(chal_raw);
    uint32_t delta_indices[TZK2_MAX_TAU];
    uint32_t revealed[256];
    uint32_t hidden_anc[320];
    size_t n_hidden = 0;
    unpack_delta_indices_c(delta, &prof, delta_indices);
    size_t n_revealed = bavc_opening_indices_with_hidden_c(
        &prof, delta_indices, revealed, hidden_anc, &n_hidden
    );
    if (n_revealed > (size_t)prof.t_open) {
        return 0;
    }

    /* Enforce canonical zero-padding on unused BAVC node slots */
    size_t used_node_bytes = n_revealed * TZK2_SEED_LEN;
    uint8_t pad_or = 0;
    for (size_t i = used_node_bytes; i < bavc_nodes_len; i++) {
        pad_or |= bavc_nodes_bytes[i];
    }
    if (pad_or != 0U) {
        return 0;
    }

    /* 2-4. Streaming Two-Pass DFS One-Tree BAVC reconstruction (< 32 KB peak heap) */
    uint32_t L_tot = prof.total_leaves;
    size_t tape_blocks = (tape_bytes + 15U) / 16U;
    size_t aes_buf_bytes = (2U + tape_blocks) * 16U;
    size_t n3 = (size_t)n * (size_t)n * (size_t)n;

    uint8_t *q_planes = (uint8_t *)calloc(128U, tape_bytes);
    uint8_t *cur_tape = (uint8_t *)malloc(tape_bytes);
    uint8_t *aes_in   = (uint8_t *)malloc(aes_buf_bytes);
    uint8_t *aes_out  = (uint8_t *)malloc(aes_buf_bytes);
    gf128_t *gamma    = NULL;
    gf128_t *C_tensor = NULL;
    gf128_t *Q_ext    = NULL;
    gf128_t *Q_wit    = NULL;

    if (!q_planes || !cur_tape || !aes_in || !aes_out) {
        free(q_planes); free(cur_tape); free(aes_in); free(aes_out);
        return -1;
    }

    int valid = 0;
    aes128_ctx_t aes_ctxs[4];
    size_t plane_offsets[TZK2_MAX_TAU];
    tcom_stream_t tcom_stream;
    {
        size_t poff = 0;
        for (uint32_t i = 0; i < prof.tau; i++) {
            plane_offsets[i] = poff;
            poff += prof.depths[i];
        }
        tcom_stream_init(&tcom_stream, &prof, salt);
    }

    {
        uint32_t d_top = u32_msb(L_tot);
        int is_pow2 = ((L_tot & (L_tot - 1U)) == 0U);
        uint32_t split_pow2 = is_pow2 ? L_tot : (1U << (d_top + 1U));
        bavc_dfs_node_t dfs_stack[24];
        uint8_t com_tmp[TZK2_COM_LEN];
        uint8_t batch_seeds[4][TZK2_SEED_LEN];
        uint32_t batch_rep[4];
        uint32_t batch_leaf[4];
        size_t batch_cnt = 0;
#if defined(__x86_64__) && defined(__AES__)
        __m128i salt_m_vleaf = _mm_loadu_si128((const __m128i *)salt);
#endif

        for (int pass = 0; pass < 2; pass++) {
            if (!bavc_subtree_in_pass(1U, L_tot, d_top, split_pow2, is_pow2, pass)) {
                continue;
            }
            size_t sp = 0;
            dfs_stack[sp].node = 1U;
            dfs_stack[sp].has_seed = 0U;
            sp++;

            while (sp > 0U) {
                sp--;
                bavc_dfs_node_t item = dfs_stack[sp];
                uint32_t u = item.node;

                if (!item.has_seed) {
                    if (u32_bsearch(hidden_anc, n_hidden, u, NULL)) {
                        if (u >= L_tot) {
                            /* Flush pending batch before absorbing hidden leaf commitment */
                            for (size_t lane = 0; lane < batch_cnt; lane++) {
                                uint32_t ri = batch_rep[lane];
                                uint32_t lj = batch_leaf[lane];
                                bavc_leaf_commit_and_tape_ctx(
                                    &aes_ctxs[0], batch_seeds[lane], salt, ri, lj, tape_bytes,
                                    com_tmp, cur_tape, aes_in, aes_out
                                );
                                tcom_stream_absorb32(&tcom_stream, ri, com_tmp);
                                uint32_t diff = lj ^ delta_indices[ri];
                                uint8_t *q_i = q_planes + plane_offsets[ri] * tape_bytes;
                                uint32_t depth = prof.depths[ri];
                                for (uint32_t b = 0; b < depth; b++) {
                                    if (((diff >> b) & 1U) != 0U) {
                                        xor_bytes(q_i + (size_t)b * tape_bytes, cur_tape, tape_bytes);
                                    }
                                }
                            }
                            batch_cnt = 0;

                            uint32_t rep_i = 0, leaf_j = 0;
                            bavc_pos_to_rep_leaf(&prof, u - L_tot, &rep_i, &leaf_j);
                            tcom_stream_absorb32(
                                &tcom_stream,
                                rep_i,
                                hid_coms_bytes + (size_t)rep_i * TZK2_COM_LEN
                            );
                        } else {
                            uint32_t right = 2U * u + 1U;
                            uint32_t left = 2U * u;
                            if (bavc_subtree_in_pass(right, L_tot, d_top, split_pow2, is_pow2, pass)) {
                                dfs_stack[sp].node = right;
                                dfs_stack[sp].has_seed = 0U;
                                sp++;
                            }
                            if (bavc_subtree_in_pass(left, L_tot, d_top, split_pow2, is_pow2, pass)) {
                                dfs_stack[sp].node = left;
                                dfs_stack[sp].has_seed = 0U;
                                sp++;
                            }
                        }
                        continue;
                    }
                    size_t rev_idx = 0;
                    if (!u32_bsearch(revealed, n_revealed, u, &rev_idx)) {
                        goto done;
                    }
                    dfs_stack[sp].node = u;
                    memcpy(
                        dfs_stack[sp].seed,
                        bavc_nodes_bytes + rev_idx * TZK2_SEED_LEN,
                        TZK2_SEED_LEN
                    );
                    dfs_stack[sp].has_seed = 1U;
                    sp++;
                    continue;
                }

                if (u >= L_tot) {
                    uint32_t rep_i = 0, leaf_j = 0;
                    bavc_pos_to_rep_leaf(&prof, u - L_tot, &rep_i, &leaf_j);
                    memcpy(batch_seeds[batch_cnt], item.seed, TZK2_SEED_LEN);
                    batch_rep[batch_cnt] = rep_i;
                    batch_leaf[batch_cnt] = leaf_j;
                    batch_cnt++;

                    if (batch_cnt == 4U) {
#if defined(__x86_64__) && defined(__AES__)
                        aes128_set_key4(
                            aes_ctxs, batch_seeds[0], batch_seeds[1], batch_seeds[2], batch_seeds[3]
                        );
                        for (size_t lane = 0; lane < 4U; lane++) {
                            uint32_t ri = batch_rep[lane];
                            uint32_t lj = batch_leaf[lane];
                            bavc_leaf_eval_prekey_aesni(
                                &aes_ctxs[lane], salt_m_vleaf, ri, lj, tape_bytes, com_tmp, cur_tape
                            );
                            tcom_stream_absorb32(&tcom_stream, ri, com_tmp);
                            uint32_t diff = lj ^ delta_indices[ri];
                            uint8_t *q_i = q_planes + plane_offsets[ri] * tape_bytes;
                            uint32_t depth = prof.depths[ri];
                            for (uint32_t b = 0; b < depth; b++) {
                                if (((diff >> b) & 1U) != 0U) {
                                    xor_bytes(q_i + (size_t)b * tape_bytes, cur_tape, tape_bytes);
                                }
                            }
                        }
#else
                        for (size_t lane = 0; lane < 4U; lane++) {
                            uint32_t ri = batch_rep[lane];
                            uint32_t lj = batch_leaf[lane];
                            bavc_leaf_commit_and_tape_ctx(
                                &aes_ctxs[0], batch_seeds[lane], salt, ri, lj, tape_bytes,
                                com_tmp, cur_tape, aes_in, aes_out
                            );
                            tcom_stream_absorb32(&tcom_stream, ri, com_tmp);
                            uint32_t diff = lj ^ delta_indices[ri];
                            uint8_t *q_i = q_planes + plane_offsets[ri] * tape_bytes;
                            uint32_t depth = prof.depths[ri];
                            for (uint32_t b = 0; b < depth; b++) {
                                if (((diff >> b) & 1U) != 0U) {
                                    xor_bytes(q_i + (size_t)b * tape_bytes, cur_tape, tape_bytes);
                                }
                            }
                        }
#endif
                        batch_cnt = 0;
                    }
                } else {
                    uint8_t left_s[TZK2_SEED_LEN], right_s[TZK2_SEED_LEN];
                    bavc_expand_node_ctx(&aes_ctxs[0], item.seed, salt, u, left_s, right_s);
                    uint32_t right = 2U * u + 1U;
                    uint32_t left = 2U * u;
                    if (bavc_subtree_in_pass(right, L_tot, d_top, split_pow2, is_pow2, pass)) {
                        dfs_stack[sp].node = right;
                        memcpy(dfs_stack[sp].seed, right_s, TZK2_SEED_LEN);
                        dfs_stack[sp].has_seed = 1U;
                        sp++;
                    }
                    if (bavc_subtree_in_pass(left, L_tot, d_top, split_pow2, is_pow2, pass)) {
                        dfs_stack[sp].node = left;
                        memcpy(dfs_stack[sp].seed, left_s, TZK2_SEED_LEN);
                        dfs_stack[sp].has_seed = 1U;
                        sp++;
                    }
                }
            }
        }

        for (size_t lane = 0; lane < batch_cnt; lane++) {
            uint32_t ri = batch_rep[lane];
            uint32_t lj = batch_leaf[lane];
            bavc_leaf_commit_and_tape_ctx(
                &aes_ctxs[0], batch_seeds[lane], salt, ri, lj, tape_bytes,
                com_tmp, cur_tape, aes_in, aes_out
            );
            tcom_stream_absorb32(&tcom_stream, ri, com_tmp);
            uint32_t diff = lj ^ delta_indices[ri];
            uint8_t *q_i = q_planes + plane_offsets[ri] * tape_bytes;
            uint32_t depth = prof.depths[ri];
            for (uint32_t b = 0; b < depth; b++) {
                if (((diff >> b) & 1U) != 0U) {
                    xor_bytes(q_i + (size_t)b * tape_bytes, cur_tape, tape_bytes);
                }
            }
        }
    }

    for (uint32_t i = 1U; i < prof.tau; i++) {
        const uint8_t *corr_i = corrs_bytes + (size_t)(i - 1U) * tape_bytes;
        uint8_t *q_i = q_planes + plane_offsets[i] * tape_bytes;
        uint32_t hid = delta_indices[i];
        uint32_t depth = prof.depths[i];
        for (uint32_t b = 0; b < depth; b++) {
            if (((hid >> b) & 1U) != 0U) {
                xor_bytes(q_i + (size_t)b * tape_bytes, corr_i, tape_bytes);
            }
        }
    }

    uint8_t tree_com_hashes[TZK2_MAX_TAU * 32U];
    tcom_stream_finalize(&tcom_stream, tree_com_hashes);

    uint8_t com_root[32];
    {
        shake256_ctx_t ctx;
        shake256_init(&ctx);
        absorb_label_v(&ctx, "TRSD-ZK2-CROOT", 14, version);
        shake256_absorb(&ctx, tree_com_hashes, (size_t)prof.tau * 32U);
        shake256_finalize(&ctx);
        shake256_squeeze(&ctx, com_root, 32);
    }

    uint8_t inst_hash[32];
    compute_instance_digest(n, R, m, seed_a, y_nibbles, inst_hash);

    /* 5. Recompute H1 */
    uint8_t h1[32];
    {
        shake256_ctx_t ctx;
        shake256_init(&ctx);
        absorb_label_v(&ctx, "TRSD-ZK2-H1", 11, version);
        shake256_absorb(&ctx, inst_hash, 32);
        shake256_absorb(&ctx, msg, msg_len);
        shake256_absorb(&ctx, salt, 16);
        shake256_absorb(&ctx, com_root, 32);
        shake256_absorb(&ctx, corrs_bytes, corr_len);
        shake256_absorb(&ctx, d_bytes, wit_bytes);
        shake256_finalize(&ctx);
        shake256_squeeze(&ctx, h1, 32);
    }

    /* 5b. TZK3 VOLE consistency check: V~_p = H(q_p) XOR delta_p * u~, h_V = SHAKE(V~) */
    uint8_t h_v[32];
    if (version == 3U) {
        uint8_t *v_tilde = (uint8_t *)malloc(128U * TZK3_CHECK_BYTES);
        if (!v_tilde) {
            valid = -1;
            goto done;
        }
        vole_check_hash(h1, 4U * L_vole, q_planes, tape_bytes, 128U, v_tilde);
        for (size_t pl = 0; pl < 128U; pl++) {
            uint64_t bit = (pl < 64U) ? ((delta.lo >> pl) & 1ULL) : ((delta.hi >> (pl - 64U)) & 1ULL);
            uint8_t mask = (uint8_t)(0U - (uint8_t)bit);
            for (size_t j = 0; j < TZK3_CHECK_BYTES; j++) {
                v_tilde[pl * TZK3_CHECK_BYTES + j] ^= (uint8_t)(u_tilde[j] & mask);
            }
        }
        shake256_ctx_t ctx;
        shake256_init(&ctx);
        shake256_absorb(&ctx, (const uint8_t *)"TRSD-ZK3-HV", 11);
        shake256_absorb(&ctx, v_tilde, 128U * TZK3_CHECK_BYTES);
        shake256_finalize(&ctx);
        shake256_squeeze(&ctx, h_v, 32);
        free(v_tilde);
    }

    /* Assemble Q_ext and immediately release q_planes / BAVC scratch to keep peak RAM < 32 KB */
    Q_ext = (gf128_t *)malloc(L_ext * sizeof(gf128_t));
    if (!Q_ext) {
        valid = -1;
        goto done;
    }
    assemble_ext_vector_ct(q_planes, tape_bytes, L_vole, Q_ext);
    free(q_planes); q_planes = NULL;
    free(cur_tape); cur_tape = NULL;
    free(aes_in);   aes_in = NULL;
    free(aes_out);  aes_out = NULL;

    gamma    = (gf128_t *)malloc((size_t)m * sizeof(gf128_t));
    C_tensor = (gf128_t *)malloc(n3 * sizeof(gf128_t));
    Q_wit    = (gf128_t *)malloc(L * sizeof(gf128_t));
    if (!gamma || !C_tensor || !Q_wit) {
        valid = -1;
        goto done;
    }

    /* 5c. gamma -> fold A & y */
    derive_gamma(h1, m, gamma);
    gf128_t y_tilde;
    if (fold_public_tensor(n, m, seed_a, y_nibbles, gamma, C_tensor, &y_tilde) != 0) {
        valid = -1;
        goto done;
    }

    /* 6. Assemble Q_wit, Q*_0, Q*_1 and check H2 */
    gf128_t d_e1 = delta;
    gf128_t d_e2 = gf128_mul(delta, GF16_E2);
    gf128_t d_e4 = gf128_mul(delta, GF16_E4);
    gf128_t d_e8 = gf128_mul(delta, GF16_E8);
    for (size_t t = 0; t < L; t++) {
        uint8_t dnib = (uint8_t)((d_bytes[t >> 1] >> ((t & 1U) * 4U)) & 0x0FU);
        Q_wit[t] = gf128_xor(Q_ext[t], ct_gf128_mul_gf16_basis(d_e1, d_e2, d_e4, d_e8, dnib));
    }

    gf128_t Q_star0 = { 0ULL, 0ULL };
    gf128_t Q_star1 = { 0ULL, 0ULL };
    for (unsigned int s = 0; s < 32U; s++) {
        Q_star0 = gf128_xor(Q_star0, gf128_mul_z_pow(Q_ext[L + (size_t)s], s));
        Q_star1 = gf128_xor(Q_star1, gf128_mul_z_pow(Q_ext[L + 32U + (size_t)s], s));
    }

    gf128_t fc_q = verifier_fc_q(C_tensor, n, R, Q_wit);
    gf128_t delta2 = gf128_mul(delta, delta);
    gf128_t delta3 = gf128_mul(delta2, delta);
    gf128_t a1_tilde = gf128_load_le(A1_b);
    gf128_t a2_tilde = gf128_load_le(A2_b);

    gf128_t a0_hat = fc_q;
    a0_hat = gf128_xor(a0_hat, gf128_mul(y_tilde, delta3));
    a0_hat = gf128_xor(a0_hat, Q_star0);
    a0_hat = gf128_xor(a0_hat, gf128_mul(Q_star1, delta));
    a0_hat = gf128_xor(a0_hat, gf128_mul(a1_tilde, delta));
    a0_hat = gf128_xor(a0_hat, gf128_mul(a2_tilde, delta2));

    uint8_t a0_b[16];
    gf128_store_le(a0_b, a0_hat);

    uint8_t h2_check[32];
    {
        shake256_ctx_t ctx;
        shake256_init(&ctx);
        absorb_label_v(&ctx, "TRSD-ZK2-H2", 11, version);
        shake256_absorb(&ctx, h1, 32);
        if (version == 3U) {
            shake256_absorb(&ctx, u_tilde, TZK3_CHECK_BYTES);
            shake256_absorb(&ctx, h_v, 32);
        }
        shake256_absorb(&ctx, a0_b, 16);
        shake256_absorb(&ctx, A1_b, 16);
        shake256_absorb(&ctx, A2_b, 16);
        shake256_finalize(&ctx);
        shake256_squeeze(&ctx, h2_check, 32);
    }

    uint8_t diff = 0;
    for (int i = 0; i < 32; i++) {
        diff |= (uint8_t)(h2_check[i] ^ h2[i]);
    }
    valid = (diff == 0U) ? 1 : 0;

done:
    free(q_planes); free(cur_tape); free(aes_in); free(aes_out);
    free(gamma); free(C_tensor); free(Q_ext); free(Q_wit);
    return valid;
}

int trsd_tzk2_verify(
    int n, int R, int m,
    const uint8_t *seed_a,
    const uint8_t *y_nibbles,
    const uint8_t *msg, size_t msg_len,
    const uint8_t *proof, size_t proof_len
) {
    return tzk_verify_impl(2U, n, R, m, seed_a, y_nibbles, msg, msg_len, proof, proof_len);
}

/* TZK3 verifier (profiles 21-23). Returns 1 valid, 0 invalid, negative on allocation error. */
int trsd_tzk3_verify(
    int n, int R, int m,
    const uint8_t *seed_a,
    const uint8_t *y_nibbles,
    const uint8_t *msg, size_t msg_len,
    const uint8_t *proof, size_t proof_len
) {
    return tzk_verify_impl(3U, n, R, m, seed_a, y_nibbles, msg, msg_len, proof, proof_len);
}

/* ========================================================================= */
/* 7. Constant-time TRSD-SIG-v1 API (n=8, q=16, R=16, m=360) & dudect audit  */
/* ========================================================================= */

/* Branchless, table-free GF(16) = F_2[x]/(x^4 + x + 1) multiplication */
static inline uint8_t ct_gf16_mul(uint8_t a, uint8_t b) {
    uint64_t acc = 0ULL;
    uint64_t aa = (uint64_t)(a & 0x0FU);
    for (unsigned int i = 0; i < 4U; i++) {
        uint64_t m = ct_mask64_bit((uint64_t)((b >> i) & 1U));
        acc ^= aa & m;
        uint64_t hi = ct_mask64_bit((aa >> 3) & 1ULL);
        aa = ((aa << 1) ^ (0x13ULL & hi)) & 0x0FULL;
    }
    return (uint8_t)(acc & 0x0FU);
}

/* Branchless check that all 48 vectors of 8 GF(16) nibbles (4 bytes each) are nonzero */
static inline int ct_check_48_nonzero_vectors(const uint8_t w_packed[192]) {
    uint64_t all_ok = 1ULL;
    for (size_t v = 0; v < 48U; v++) {
        uint64_t x = (uint64_t)w_packed[4U * v]
                   | ((uint64_t)w_packed[4U * v + 1U] << 8)
                   | ((uint64_t)w_packed[4U * v + 2U] << 16)
                   | ((uint64_t)w_packed[4U * v + 3U] << 24);
        uint64_t nz = (x | (uint64_t)(-(int64_t)x)) >> 63;
        all_ok &= ct_mask64_bit(nz) & 1ULL;
    }
    return (int)(all_ok & 1ULL);
}

/*
 * Constant-time (branchless, table-free) expansion of T(W) and measurement
 * y = A(seed_a) * vec(T(W)) for the fixed TRSD-SIG-v1 parameters (8, 16, 16, 360).
 * Returns 1 if all 48 witness vectors are nonzero, 0 otherwise.
 */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
int trsd_sig_v1_public_from_packed(
    const uint8_t seed_a[32],
    const uint8_t w_packed[192],
    uint8_t y_packed_out[180]
) {
    int nz_ok = ct_check_48_nonzero_vectors(w_packed);

    uint8_t w_nib[384];
    for (size_t i = 0; i < 192U; i++) {
        w_nib[2U * i]      = (uint8_t)(w_packed[i] & 0x0FU);
        w_nib[2U * i + 1U] = (uint8_t)((w_packed[i] >> 4) & 0x0FU);
    }

    uint8_t T[512];
    memset(T, 0, sizeof(T));
    for (size_t term = 0; term < 16U; term++) {
        const uint8_t *u = w_nib + term * 24U;
        const uint8_t *v = u + 8U;
        const uint8_t *w = u + 16U;
        for (size_t i = 0; i < 8U; i++) {
            uint8_t ui = u[i];
            for (size_t j = 0; j < 8U; j++) {
                uint8_t uv = ct_gf16_mul(ui, v[j]);
                size_t base = i * 64U + j * 8U;
                for (size_t k = 0; k < 8U; k++) {
                    T[base + k] ^= ct_gf16_mul(uv, w[k]);
                }
            }
        }
    }

    uint8_t prefix[50];
    memcpy(prefix, "TRSD-v0.2-A\0", 12);
    store_be16(prefix + 12, 16U);
    store_be16(prefix + 14, 8U);
    store_be16(prefix + 16, 360U);
    memcpy(prefix + 18, seed_a, 32);

    uint8_t y_nib[360];
    size_t l = 0;
#if defined(__x86_64__) && defined(__AVX2__)
    uint8_t rows4[4][256];
    for (; l + 4U <= 360U; l += 4U) {
        shake256x4_expand_rows(prefix, (uint16_t)l, 256U, rows4[0], rows4[1], rows4[2], rows4[3]);
        for (size_t lane = 0; lane < 4U; lane++) {
            uint8_t acc = 0U;
            const uint8_t *rb = rows4[lane];
            for (size_t bi = 0; bi < 256U; bi++) {
                uint8_t b = rb[bi];
                acc ^= ct_gf16_mul(T[2U * bi], (uint8_t)(b & 0x0FU));
                acc ^= ct_gf16_mul(T[2U * bi + 1U], (uint8_t)((b >> 4) & 0x0FU));
            }
            y_nib[l + lane] = acc;
        }
    }
#endif
    uint8_t row_buf[256];
    for (; l < 360U; l++) {
        uint8_t row_be[2];
        store_be16(row_be, (uint16_t)l);
        shake256_ctx_t ctx;
        shake256_init(&ctx);
        shake256_absorb(&ctx, prefix, 50);
        shake256_absorb(&ctx, row_be, 2);
        shake256_finalize(&ctx);
        shake256_squeeze(&ctx, row_buf, 256U);

        uint8_t acc = 0U;
        for (size_t bi = 0; bi < 256U; bi++) {
            uint8_t b = row_buf[bi];
            acc ^= ct_gf16_mul(T[2U * bi], (uint8_t)(b & 0x0FU));
            acc ^= ct_gf16_mul(T[2U * bi + 1U], (uint8_t)((b >> 4) & 0x0FU));
        }
        y_nib[l] = acc;
    }

    for (size_t i = 0; i < 180U; i++) {
        y_packed_out[i] = (uint8_t)((y_nib[2U * i] & 0x0FU) | ((y_nib[2U * i + 1U] & 0x0FU) << 4));
    }

    ct_memzero(w_nib, sizeof(w_nib));
    ct_memzero(T, sizeof(T));
    ct_memzero(y_nib, sizeof(y_nib));
    return nz_ok;
}

int trsd_sig_v1_keygen(
    const uint8_t seed_a[32],
    const uint8_t w_packed[192],
    uint8_t pk_out[212]
) {
    memcpy(pk_out, seed_a, 32);
    return trsd_sig_v1_public_from_packed(seed_a, w_packed, pk_out + 32);
}

static size_t sig_v1_expected_len(int profile_id) {
    if (profile_id == 11) return 4841U;
    if (profile_id == 12) return 4361U;
    if (profile_id == 13) return 3849U;
    return 0U;
}

static void store_be64(uint8_t *p, uint64_t v) {
    p[0] = (uint8_t)(v >> 56);
    p[1] = (uint8_t)(v >> 48);
    p[2] = (uint8_t)(v >> 40);
    p[3] = (uint8_t)(v >> 32);
    p[4] = (uint8_t)(v >> 24);
    p[5] = (uint8_t)(v >> 16);
    p[6] = (uint8_t)(v >> 8);
    p[7] = (uint8_t)(v);
}

static uint8_t *sig_v1_build_bound(
    int profile_id, const uint8_t pk[212], const uint8_t *msg, size_t msg_len, size_t *bound_len_out
) {
    size_t blen = 233U + msg_len;
    uint8_t *buf = (uint8_t *)malloc(blen);
    if (!buf) {
        return NULL;
    }
    memcpy(buf, "TRSD-SIG-v1\0", 12);
    buf[12] = (uint8_t)profile_id;
    memcpy(buf + 13, pk, 212);
    store_be64(buf + 225, (uint64_t)msg_len);
    if (msg_len > 0U) {
        memcpy(buf + 233, msg, msg_len);
    }
    *bound_len_out = blen;
    return buf;
}

int trsd_sig_v1_verify(
    int profile_id,
    const uint8_t pk[212],
    const uint8_t *msg, size_t msg_len,
    const uint8_t *proof, size_t proof_len
) {
    size_t exp_len = sig_v1_expected_len(profile_id);
    if (exp_len == 0U || proof_len != exp_len) {
        return 0;
    }
    if (memcmp(proof, "TZK2", 4) != 0 || proof[4] != (uint8_t)profile_id) {
        return 0;
    }
    uint8_t y_nib[360];
    for (size_t i = 0; i < 180U; i++) {
        y_nib[2U * i]      = (uint8_t)(pk[32U + i] & 0x0FU);
        y_nib[2U * i + 1U] = (uint8_t)((pk[32U + i] >> 4) & 0x0FU);
    }
    size_t blen = 0;
    uint8_t *bound = sig_v1_build_bound(profile_id, pk, msg, msg_len, &blen);
    if (!bound) {
        return 0;
    }
    int ok = trsd_tzk2_verify(8, 16, 360, pk, y_nib, bound, blen, proof, proof_len);
    free(bound);
    return (ok == 1) ? 1 : 0;
}

int trsd_sig_v1_sign(
    int profile_id,
    const uint8_t pk[212],
    const uint8_t w_packed[192],
    const uint8_t *msg, size_t msg_len,
    const uint8_t salt[16],
    uint8_t *proof_out, size_t proof_cap, size_t *proof_len_out
) {
    size_t exp_len = sig_v1_expected_len(profile_id);
    if (exp_len == 0U || proof_cap < exp_len) {
        return -1;
    }

    uint8_t y_check[180];
    int nz_ok = trsd_sig_v1_public_from_packed(pk, w_packed, y_check);
    int pk_ok = ct_memcmp_eq(y_check, pk + 32, 180U);
    ct_memzero(y_check, sizeof(y_check));
    {
        /* Key-validity bit only: a valid key always takes the same path. */
        int key_ok = nz_ok & pk_ok;
        CT_DECLASSIFY(&key_ok, sizeof(key_ok));
        nz_ok = key_ok;
        pk_ok = key_ok;
    }
    if ((nz_ok & pk_ok) == 0) {
        return -7;
    }

    uint8_t y_nib[360];
    uint8_t w_nib[384];
    for (size_t i = 0; i < 180U; i++) {
        y_nib[2U * i]      = (uint8_t)(pk[32U + i] & 0x0FU);
        y_nib[2U * i + 1U] = (uint8_t)((pk[32U + i] >> 4) & 0x0FU);
    }
    for (size_t i = 0; i < 192U; i++) {
        w_nib[2U * i]      = (uint8_t)(w_packed[i] & 0x0FU);
        w_nib[2U * i + 1U] = (uint8_t)((w_packed[i] >> 4) & 0x0FU);
    }

    size_t blen = 0;
    uint8_t *bound = sig_v1_build_bound(profile_id, pk, msg, msg_len, &blen);
    if (!bound) {
        ct_memzero(w_nib, sizeof(w_nib));
        return -3;
    }

    int rc = trsd_tzk2_prove(
        8, 16, 360, pk, y_nib, w_nib, bound, blen, profile_id, salt,
        proof_out, proof_cap, proof_len_out
    );
    ct_memzero(w_nib, sizeof(w_nib));

    if (rc == 0) {
        int v_ok = trsd_tzk2_verify(8, 16, 360, pk, y_nib, bound, blen, proof_out, *proof_len_out);
        if (v_ok != 1) {
            ct_memzero(proof_out, exp_len);
            rc = -8;
        }
    }
    free(bound);
    return rc;
}

/* Test hook for verifying ctr <= max_ctr exhaustion returns -6 cleanly */
int trsd_tzk2_grind_limit_check(
    const uint8_t h2[32], int profile_id, uint32_t max_ctr, uint32_t *ctr_out
) {
    tzk2_profile_t prof;
    if (get_profile(profile_id, &prof) != 0) {
        return -1;
    }
    uint32_t delta_indices[TZK2_MAX_TAU];
    uint32_t revealed[256];
    size_t n_revealed = 0;
    return tzk2_grind_chal_bounded(h2, &prof, max_ctr, ctr_out, delta_indices, revealed, &n_revealed);
}

/* Isolated constant-time primitives & cycle timer for dudect / Welch's t-test audit */
static inline uint64_t read_cycle_counter(void) {
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t lo, hi;
    __asm__ __volatile__("lfence\n\trdtsc" : "=a"(lo), "=d"(hi) :: "memory");
    return ((uint64_t)hi << 32) | (uint64_t)lo;
#elif defined(__aarch64__)
    uint64_t val;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(val) :: "memory");
    return val;
#else
    return 0ULL;
#endif
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void trsd_tzk2_audit_deg3_ct(
    const uint8_t *C_bytes,
    const uint8_t w_packed[192],
    const uint8_t *V_bytes,
    uint8_t out_48[48]
) {
    gf128_t C[512];
    gf128_t V[384];
    uint8_t w_nib[384];
    for (size_t i = 0; i < 512U; i++) {
        C[i] = gf128_load_le(C_bytes + i * 16U);
    }
    for (size_t i = 0; i < 384U; i++) {
        V[i] = gf128_load_le(V_bytes + i * 16U);
    }
    for (size_t i = 0; i < 192U; i++) {
        w_nib[2U * i]      = (uint8_t)(w_packed[i] & 0x0FU);
        w_nib[2U * i + 1U] = (uint8_t)((w_packed[i] >> 4) & 0x0FU);
    }
    gf128_t A0, A1, A2;
    (void)prover_deg3_coeffs_ct(C, 8, 16, w_nib, V, &A0, &A1, &A2);
    gf128_store_le(out_48, A0);
    gf128_store_le(out_48 + 16, A1);
    gf128_store_le(out_48 + 32, A2);
    ct_memzero(w_nib, sizeof(w_nib));
    ct_memzero(V, sizeof(V));
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void trsd_tzk2_audit_aes128_ct(const uint8_t key[16], const uint8_t pt[16], uint8_t ct[16]) {
    trsd_tzk2_aes128_block(key, pt, ct);
}

/*
 * Interleaved dudect timing collector:
 *   mode 0: aes128_block(key=sec, pt=pub[0..15])
 *   mode 1: prover_deg3_coeffs_ct(C=pub[0..8191], w_packed=sec[0..191], V=pub[8192..14335])
 *   mode 2: trsd_sig_v1_public_from_packed(seed_a=pub[0..31], w_packed=sec[0..191])
 */
void trsd_tzk2_dudect_measure(
    int mode,
    const uint8_t *pub_in,
    const uint8_t *sec_a,
    const uint8_t *sec_b,
    size_t pairs,
    uint64_t *times_a,
    uint64_t *times_b,
    uint8_t sink_out[16]
) {
    uint8_t tmp[180];
    uint8_t sec_buf[192];
    uint8_t w_nib_buf[384];
    uint8_t acc = 0;
    gf128_t *C_buf = NULL;
    gf128_t *V_buf = NULL;
    uint8_t w_nib_a[384], w_nib_b[384];

    if (mode == 1) {
        C_buf = (gf128_t *)malloc(512U * sizeof(gf128_t));
        V_buf = (gf128_t *)malloc(384U * sizeof(gf128_t));
        if (!C_buf || !V_buf) {
            free(C_buf);
            free(V_buf);
            return;
        }
        for (size_t i = 0; i < 512U; i++) {
            C_buf[i] = gf128_load_le(pub_in + i * 16U);
        }
        for (size_t i = 0; i < 384U; i++) {
            V_buf[i] = gf128_load_le(pub_in + 8192U + i * 16U);
        }
        for (size_t i = 0; i < 192U; i++) {
            w_nib_a[2U * i]      = (uint8_t)(sec_a[i] & 0x0FU);
            w_nib_a[2U * i + 1U] = (uint8_t)((sec_a[i] >> 4) & 0x0FU);
            w_nib_b[2U * i]      = (uint8_t)(sec_b[i] & 0x0FU);
            w_nib_b[2U * i + 1U] = (uint8_t)((sec_b[i] >> 4) & 0x0FU);
        }
    }

    uint64_t rng_state = 0x9E3779B97F4A7C15ULL ^ (uint64_t)mode ^ ((uint64_t)pairs << 16);
    for (size_t p = 0; p < pairs; p++) {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        int first_b = (int)(rng_state & 1ULL);
        for (int step = 0; step < 2; step++) {
            int is_b = first_b ^ step;
            if (mode == 0) {
                memcpy(sec_buf, is_b ? sec_b : sec_a, 16U);
                uint64_t t0 = read_cycle_counter();
                trsd_tzk2_audit_aes128_ct(sec_buf, pub_in, tmp);
                uint64_t t1 = read_cycle_counter();
                acc ^= tmp[0];
                if (is_b) { times_b[p] = t1 - t0; } else { times_a[p] = t1 - t0; }
            } else if (mode == 1) {
                memcpy(w_nib_buf, is_b ? w_nib_b : w_nib_a, 384U);
                uint64_t t0 = read_cycle_counter();
                gf128_t A0, A1, A2;
                (void)prover_deg3_coeffs_ct(C_buf, 8, 16, w_nib_buf, V_buf, &A0, &A1, &A2);
                uint64_t t1 = read_cycle_counter();
                acc ^= (uint8_t)(A0.lo ^ A1.lo ^ A2.lo);
                if (is_b) { times_b[p] = t1 - t0; } else { times_a[p] = t1 - t0; }
            } else if (mode == 2) {
                memcpy(sec_buf, is_b ? sec_b : sec_a, 192U);
                uint64_t t0 = read_cycle_counter();
                int r = trsd_sig_v1_public_from_packed(pub_in, sec_buf, tmp);
                uint64_t t1 = read_cycle_counter();
                acc ^= (uint8_t)(r ^ tmp[0]);
                if (is_b) { times_b[p] = t1 - t0; } else { times_a[p] = t1 - t0; }
            }
        }
    }

    sink_out[0] = acc;
    ct_memzero(tmp, sizeof(tmp));
    ct_memzero(sec_buf, sizeof(sec_buf));
    ct_memzero(w_nib_buf, sizeof(w_nib_buf));
    ct_memzero(w_nib_a, sizeof(w_nib_a));
    ct_memzero(w_nib_b, sizeof(w_nib_b));
    free(C_buf);
    free(V_buf);
}

