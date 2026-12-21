"""T45: симулятор подписи TZK2 без свидетеля W (Обязательство 2, структурная проверка).

Симулятор получает только (seed_A, y, M) и программируемый оракул CHAL. Он
выбирает Delta заранее, строит дерево BAVC, берёт d и (A1~, A2~) равномерными,
вычисляет A0^ по формуле верификатора и задаёт CHAL(h2, ctr) = Delta.
Реальный хеш запрограммировать нельзя, поэтому проверка идёт с подменой
_check_delta_bavc_from_ctr в модуле src.trsd_zk_v2 (см. tests/test_t45_*.py).
"""
from __future__ import annotations

import hashlib
import os
import random
from typing import Dict, Tuple

import src.trsd_zk_v2 as Z


def _sample_delta(prof, rng: random.Random):
    """Delta из условного распределения реального Prove: равномерно при len(revealed) <= T_open."""
    mask = (1 << prof.total_tree_bits) - 1
    while True:
        delta_int = rng.getrandbits(prof.total_tree_bits) & mask
        idx = Z._unpack_delta_indices(delta_int, prof)
        rev = Z.bavc_opening_indices(prof, idx)
        if len(rev) <= prof.t_open:
            return delta_int, idx, rev


def simulate(n, R, m, seed_a, y, message, profile, rng: random.Random):
    """Возвращает (proof, table) где table = {(h2, ctr): (delta_int, indices, revealed)}."""
    prof = Z.TZK2_PROFILES_BY_NAME[profile]
    L = 3 * R * n
    L_ext = L + 64
    tape_bytes = (L_ext + 1) // 2
    salt = rng.randbytes(16)
    salt_w = Z._U32_4_BE.unpack(salt)
    root = rng.randbytes(Z.SEED_LEN)  # равномерный root_seed (шаг гибрида)
    L_tot = prof.total_leaves
    nodes = Z._bavc_build_one_tree(root, L_tot, salt)
    # Delta выбирается ДО построения ответов
    delta_int, d_idx, revealed = _sample_delta(prof, rng)

    u_trees, v_planes, coms, th = [], [], [], bytearray()
    for i, depth in enumerate(prof.depths):
        u_i, v_i, ci = 0, [0] * depth, []
        h = hashlib.shake_256(b"TRSD-ZK2-TCOM" + salt + bytes((i,)))
        for j in range(1 << depth):
            pos = Z.bavc_leaf_pos(prof, i, j)
            com, tape = Z._bavc_leaf_commit_and_tape(nodes[L_tot + pos], salt_w, i, j, tape_bytes)
            ci.append(com)
            h.update(com)
            u_i ^= tape
            jj, b = j, 0
            while jj:
                if jj & 1:
                    v_i[b] ^= tape
                jj >>= 1
                b += 1
        coms.append(ci)
        th.extend(h.digest(32))
        u_trees.append(u_i)
        v_planes.extend(v_i)
    com_root = hashlib.shake_256(b"TRSD-ZK2-CROOT" + bytes(th)).digest(32)
    u0 = u_trees[0]
    corrs = b"".join((u0 ^ u_trees[i]).to_bytes(tape_bytes, "little") for i in range(1, prof.tau))
    d_bytes = rng.randbytes((L + 1) // 2)  # d равномерно, W не используется
    inst = Z._instance_digest(n, R, m, seed_a, y)
    h1 = hashlib.shake_256(b"TRSD-ZK2-H1" + inst + message + salt + com_root + corrs + d_bytes).digest(32)
    gamma = Z._derive_gamma(h1, m)
    C, y_tilde = Z._fold_public_tensor(n, m, seed_a, y, gamma)

    # q-значения ровно как у верификатора (скрытые листья по Delta)
    q_planes = []
    for i, depth in enumerate(prof.depths):
        hid = d_idx[i]
        q_i = [0] * depth
        for j in range(1 << depth):
            if j == hid:
                continue
            pos = Z.bavc_leaf_pos(prof, i, j)
            _, tape = Z._bavc_leaf_commit_and_tape(nodes[L_tot + pos], salt_w, i, j, tape_bytes)
            diff, b = j ^ hid, 0
            while diff:
                if diff & 1:
                    q_i[b] ^= tape
                diff >>= 1
                b += 1
        if i > 0:
            corr_i = int.from_bytes(corrs[(i - 1) * tape_bytes : i * tape_bytes], "little")
            for b in range(depth):
                if (hid >> b) & 1:
                    q_i[b] ^= corr_i
        q_planes.extend(q_i)
    Q_ext = Z._assemble_ext_vector(q_planes, L_ext)
    dn = Z._unpack_nibbles(d_bytes, L)
    tbl = Z._gf16_mul_table_for(delta_int)
    Q_wit = [Q_ext[t] ^ tbl[dn[t]] for t in range(L)]
    Qs0 = Qs1 = 0
    for s in range(32):
        Qs0 ^= Z._gf2_128_mul_z_pow(Q_ext[L + s], s)
        Qs1 ^= Z._gf2_128_mul_z_pow(Q_ext[L + 32 + s], s)
    fc_q = 0
    for a in range(R):
        off = a * 3 * n
        fc_q ^= Z._eval_trilinear_ext(C, n, Q_wit[off:off + n], Q_wit[off + n:off + 2 * n], Q_wit[off + 2 * n:off + 3 * n])
    a1 = rng.getrandbits(128)  # A1~, A2~ равномерны (маскируются u*, v*)
    a2 = rng.getrandbits(128)
    d2 = Z.gf2_128_mul(delta_int, delta_int)
    d3 = Z.gf2_128_mul(d2, delta_int)
    a0 = (fc_q ^ Z.gf2_128_mul(y_tilde, d3) ^ Qs0 ^ Z.gf2_128_mul(Qs1, delta_int)
          ^ Z.gf2_128_mul(a1, delta_int) ^ Z.gf2_128_mul(a2, d2))
    a0b, a1b, a2b = (v.to_bytes(16, "little") for v in (a0, a1, a2))
    h2 = hashlib.shake_256(b"TRSD-ZK2-H2" + h1 + a0b + a1b + a2b).digest(32)
    # ctr из геометрического распределения реального Prove (оценка 1/p ~ 1329 для fast)
    ctr = min(int(rng.expovariate(1 / 1329)), 0xFFFFFFFF)
    opening = b"".join(nodes[u] for u in revealed) + b"\x00" * ((prof.t_open - len(revealed)) * Z.SEED_LEN)
    hid_coms = b"".join(coms[i][d_idx[i]] for i in range(prof.tau))
    header = Z.TZK2_HEADER_STRUCT.pack(Z.TZK2_MAGIC, prof.profile_id, salt, ctr, a1b, a2b, h2)
    proof = header + d_bytes + corrs + opening + hid_coms
    return proof, {(h2, ctr): (delta_int, d_idx, revealed)}


class ProgrammedChal:
    """Контекст: подменяет _check_delta_bavc_from_ctr таблицей (h2,ctr)->Delta."""

    def __init__(self, table: Dict[Tuple[bytes, int], tuple]):
        self.table = table

    def __enter__(self):
        self._orig = Z._check_delta_bavc_from_ctr
        tbl = self.table

        def patched(h2, ctr, prof):
            return tbl.get((h2, ctr))

        Z._check_delta_bavc_from_ctr = patched
        return self

    def __exit__(self, *exc):
        Z._check_delta_bavc_from_ctr = self._orig
