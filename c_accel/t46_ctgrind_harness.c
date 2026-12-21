/*
 * T46: ctgrind harness for TRSD-SIG-v1 (Valgrind memcheck taint analysis).
 *
 * Input file layout: pk[212] | w_packed[192] | salt[16] | msg (rest).
 * Build (see experiments/t46_sidechannel_audit.py):
 *   gcc -O2 -g -std=gnu99 -DTRSD_CTGRIND c_accel/t46_ctgrind_harness.c -o harness
 * Run:
 *   valgrind --error-exitcode=99 --track-origins=yes ./harness <keygen|sign|verify> <profile_id> <file>
 *
 * The secret w_packed is marked UNDEFINED. Any conditional jump or memory address that
 * depends on it is reported by memcheck. Public outputs are declassified explicitly.
 * `-7` return of Sign (key-validity flag) is declassified: it reveals only whether the key
 * is well formed, which is not a secret of a valid key.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <valgrind/memcheck.h>
#include "trsd_tzk2.c"

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s keygen|sign|verify profile file\n", argv[0]);
        return 2;
    }
    int profile = atoi(argv[2]);
    FILE *f = fopen(argv[3], "rb");
    if (!f) return 2;
    static uint8_t buf[212 + 192 + 16 + 4096];
    size_t got = fread(buf, 1, sizeof(buf), f);
    fclose(f);
    if (got < 212 + 192 + 16) return 2;
    uint8_t pk[212], w[192], salt[16];
    memcpy(pk, buf, 212);
    memcpy(w, buf + 212, 192);
    memcpy(salt, buf + 212 + 192, 16);
    const uint8_t *msg = buf + 212 + 192 + 16;
    size_t msg_len = got - (212 + 192 + 16);

    /* Secret: the packed witness. */
    VALGRIND_MAKE_MEM_UNDEFINED(w, sizeof(w));

    if (strcmp(argv[1], "keygen") == 0) {
        uint8_t out[212];
        int rc = trsd_sig_v1_keygen(pk, w, out);
        VALGRIND_MAKE_MEM_DEFINED(&rc, sizeof(rc)); /* all-factors-nonzero flag */
        VALGRIND_MAKE_MEM_DEFINED(out, sizeof(out));/* public key */
        printf("keygen rc=%d pk_match=%d\n", rc, memcmp(out, pk, 212) == 0);
        return 0;
    }
    if (strcmp(argv[1], "sign") == 0) {
        static uint8_t proof[8192];
        size_t plen = 0;
        int rc = trsd_sig_v1_sign(profile, pk, w, msg, msg_len, salt, proof, sizeof(proof), &plen);
        VALGRIND_MAKE_MEM_DEFINED(&rc, sizeof(rc));
        printf("sign rc=%d len=%zu\n", rc, plen);
        return rc == 0 ? 0 : 1;
    }
    if (strcmp(argv[1], "verify") == 0) {
        /* Verify takes no secret; included as a control that memcheck stays silent. */
        static uint8_t proof[8192];
        size_t plen = 0;
        VALGRIND_MAKE_MEM_DEFINED(w, sizeof(w));
        int rc = trsd_sig_v1_sign(profile, pk, w, msg, msg_len, salt, proof, sizeof(proof), &plen);
        int ok = trsd_sig_v1_verify(profile, pk, msg, msg_len, proof, plen);
        printf("verify rc=%d ok=%d\n", rc, ok);
        return ok == 1 ? 0 : 1;
    }
    return 2;
}
