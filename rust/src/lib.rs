//! Public-input `#![no_std]` TRSD-SIG-v1 verifier for the fixed T32 parameter set.
//! Zero heap allocations, no signing, no secret material, no calls into Python/C.
#![no_std]
#![forbid(unsafe_code)]

use aes::{
    cipher::{BlockEncrypt, KeyInit},
    Aes128,
};
use sha3::{
    digest::{ExtendableOutput, Update, XofReader},
    Shake256,
};

const MAX_TAU: usize = 12;
const MAX_HID_ANC: usize = 224;
const MAX_REVEALED: usize = 192;
const MAX_DFS_STACK: usize = 24;

fn shake<const N: usize>(parts: &[&[u8]]) -> [u8; N] {
    let mut state = Shake256::default();
    for part in parts {
        state.update(part);
    }
    let mut out = [0u8; N];
    state.finalize_xof().read(&mut out);
    out
}

fn le(bytes: &[u8]) -> u128 {
    u128::from_le_bytes(bytes[..16].try_into().unwrap())
}

fn nibble(bytes: &[u8], i: usize) -> usize {
    ((bytes[i / 2] >> (4 * (i % 2))) & 15) as usize
}

// Polynomial basis, Z^128 = Z^7 + Z^2 + Z + 1.
fn mul(mut x: u128, mut y: u128) -> u128 {
    let mut result = 0u128;
    while y != 0 {
        if y & 1 != 0 {
            result ^= x;
        }
        x = (x << 1) ^ ((x >> 127) * 0x87);
        y >>= 1;
    }
    result
}

// Products of x with the 16 embedded GF(16) elements.
fn table(x: u128) -> [u128; 16] {
    const ALPHA: u128 = 0x8b49849339334e30987a355cbf0c842b;
    let mut t = [0u128; 16];
    let mut b = x;
    for width in [1, 2, 4, 8] {
        for j in 0..width {
            t[width + j] = t[j] ^ b;
        }
        b = mul(b, ALPHA);
    }
    t
}

struct Profile {
    depths: &'static [usize],
    slots: usize,
}

impl Profile {
    fn new(id: u8) -> Option<Self> {
        let depths: &'static [usize] = match id {
            11 => &[11, 11, 11, 11, 11, 11, 11, 11, 10, 10, 10, 10],
            12 => &[13, 13, 13, 13, 13, 13, 13, 13, 12, 12],
            13 => &[16; 8],
            _ => return None,
        };
        Some(Self {
            depths,
            slots: if id == 11 { 107 } else { 109 },
        })
    }

    // Only the first eight repetitions have a second half.
    fn pos(&self, i: usize, j: usize) -> usize {
        let split = 1usize << (self.depths[0] - 1);
        j.min(split) * self.depths.len() + j.saturating_sub(split) * 8 + i
    }

    // Exact inverse bijection pos -> (rep_i, leaf_j), monotone in leaf_j per rep_i.
    fn pos_to_rep_leaf(&self, pos: usize) -> (usize, usize) {
        let tau = self.depths.len();
        let split = 1usize << (self.depths[0] - 1);
        let first_block = split * tau;
        if self.depths[0] == self.depths[tau - 1] || pos < first_block {
            (pos % tau, pos / tau)
        } else {
            let rem = pos - first_block;
            (rem % 8, split + rem / 8)
        }
    }
}

fn block(aes: &Aes128, salt: u128, domain: u8, rep: usize, idx: usize, ctr: usize) -> u128 {
    let tweak = salt
        ^ ((domain as u128) << 120)
        ^ ((rep as u128) << 112)
        ^ ((idx as u128) << 80)
        ^ ((ctr as u128) << 64);
    let mut input = aes::Block::from(tweak.to_be_bytes());
    aes.encrypt_block(&mut input);
    let encrypted = u128::from_be_bytes(input.into());
    if domain == 3 {
        encrypted
    } else {
        encrypted ^ tweak
    }
}

fn subtree_in_pass(u: usize, count: usize, d_top: u32, split_pow2: usize, pass: u8) -> bool {
    if count.is_power_of_two() {
        return pass == 1;
    }
    if u >= count {
        if pass == 0 {
            u < split_pow2
        } else {
            u >= split_pow2
        }
    } else {
        let h = d_top - (usize::BITS - 1 - u.leading_zeros());
        let lo = u << h;
        let hi = ((u + 1) << h) - 1;
        if pass == 0 {
            hi >= count
        } else {
            lo < count
        }
    }
}

#[derive(Clone, Copy)]
struct DfsItem {
    node: usize,
    seed: u128,
    has_seed: bool,
}

/// Stream One-Tree BAVC reconstruction using an iterative two-pass DFS stack (< 32 KB total RAM,
/// 0 bytes heap) and incremental per-repetition SHAKE-256 `TCOM` contexts.
fn reconstruct_streaming(
    p: &Profile,
    delta: u128,
    salt_bytes: &[u8],
    corr: &[u8],
    nodes: &[u8],
    commitments: &[u8],
    q_out: &mut [u128; 448],
) -> Option<[u8; 32]> {
    let salt = u128::from_be_bytes(salt_bytes.try_into().ok()?);
    let tau = p.depths.len();
    let mut count = 0usize;
    let mut plane_offsets = [0usize; MAX_TAU];
    let mut indices = [0usize; MAX_TAU];
    let mut offset = 0usize;
    for i in 0..tau {
        let depth = p.depths[i];
        plane_offsets[i] = offset;
        indices[i] = ((delta >> offset) as usize) & ((1usize << depth) - 1);
        offset += depth;
        count += 1usize << depth;
    }

    // Collect all unique hidden ancestors (at most tau * 17 <= 204 entries) in ascending order.
    let mut hidden_anc = [0usize; MAX_HID_ANC];
    let mut n_hid = 0usize;
    for i in 0..tau {
        let mut u = count + p.pos(i, indices[i]);
        while u != 0 {
            if !hidden_anc[..n_hid].contains(&u) {
                if n_hid >= MAX_HID_ANC {
                    return None;
                }
                hidden_anc[n_hid] = u;
                n_hid += 1;
            }
            u /= 2;
        }
    }
    // Insertion sort hidden_anc[..n_hid] ascending.
    for i in 1..n_hid {
        let key = hidden_anc[i];
        let mut j = i;
        while j > 0 && hidden_anc[j - 1] > key {
            hidden_anc[j] = hidden_anc[j - 1];
            j -= 1;
        }
        hidden_anc[j] = key;
    }

    // Canonical heap-order list of disclosed subtree roots (strictly ascending).
    let mut rev_ids = [0usize; MAX_REVEALED];
    let mut rev_seeds = [0u128; MAX_REVEALED];
    let mut n_rev = 0usize;
    let mut used = 0usize;
    for idx in 0..n_hid {
        let u = hidden_anc[idx];
        if u >= count {
            break;
        }
        for v in [2 * u, 2 * u + 1] {
            if hidden_anc[..n_hid].binary_search(&v).is_err() {
                let slice = nodes.get(used..used + 16)?;
                if n_rev >= MAX_REVEALED {
                    return None;
                }
                rev_ids[n_rev] = v;
                rev_seeds[n_rev] = u128::from_be_bytes(slice.try_into().ok()?);
                n_rev += 1;
                used += 16;
            }
        }
    }
    if nodes[used..].iter().any(|&b| b != 0) {
        return None;
    }

    // Incremental TCOM SHAKE-256 contexts (12 * ~208 B) and bit-planes (128 * 224 B = 28 KB).
    let mut tcom_ctx: [Shake256; MAX_TAU] = core::array::from_fn(|i| {
        let mut s = Shake256::default();
        s.update(b"TRSD-ZK2-TCOM");
        s.update(salt_bytes);
        s.update(&[i as u8]);
        s
    });
    let mut planes = [[0u128; 14]; 128];

    // Two-pass iterative DFS visits leaves u = count..2*count-1 (pos = 0..count-1)
    // in strictly ascending order, so each repetition's leaf_j is visited in 0, 1, ..., 2^{k_i}-1.
    let d_top = usize::BITS - 1 - count.leading_zeros();
    let split_pow2 = if count.is_power_of_two() {
        count
    } else {
        1usize << (d_top + 1)
    };
    let mut stack = [DfsItem {
        node: 0,
        seed: 0,
        has_seed: false,
    }; MAX_DFS_STACK];

    for pass in 0u8..2u8 {
        if !subtree_in_pass(1, count, d_top, split_pow2, pass) {
            continue;
        }
        let mut sp = 0usize;
        stack[sp] = DfsItem {
            node: 1,
            seed: 0,
            has_seed: false,
        };
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let item = stack[sp];
            let u = item.node;

            if !item.has_seed {
                if hidden_anc[..n_hid].binary_search(&u).is_ok() {
                    if u >= count {
                        // Hidden leaf: absorb commitment from proof.
                        let (rep_i, _leaf_j) = p.pos_to_rep_leaf(u - count);
                        tcom_ctx[rep_i].update(&commitments[32 * rep_i..32 * rep_i + 32]);
                    } else {
                        // Hidden internal node: descend right then left (LIFO -> visits left first).
                        let right = 2 * u + 1;
                        let left = 2 * u;
                        if subtree_in_pass(right, count, d_top, split_pow2, pass) {
                            stack[sp] = DfsItem {
                                node: right,
                                seed: 0,
                                has_seed: false,
                            };
                            sp += 1;
                        }
                        if subtree_in_pass(left, count, d_top, split_pow2, pass) {
                            stack[sp] = DfsItem {
                                node: left,
                                seed: 0,
                                has_seed: false,
                            };
                            sp += 1;
                        }
                    }
                    continue;
                }
                // Revealed subtree root: fetch disclosed seed via binary search.
                let rev_pos = rev_ids[..n_rev].binary_search(&u).ok()?;
                let seed = rev_seeds[rev_pos];
                stack[sp] = DfsItem {
                    node: u,
                    seed,
                    has_seed: true,
                };
                sp += 1;
                continue;
            }

            if u >= count {
                // Known leaf: evaluate commitment + tape and fold into bit-planes immediately.
                let (rep_i, leaf_j) = p.pos_to_rep_leaf(u - count);
                let aes = Aes128::new(&item.seed.to_be_bytes().into());
                for c in 0..2 {
                    tcom_ctx[rep_i].update(&block(&aes, salt, 2, rep_i, leaf_j, c).to_be_bytes());
                }
                let tape: [u128; 14] =
                    core::array::from_fn(|c| block(&aes, salt, 3, rep_i, leaf_j, c));
                let diff = leaf_j ^ indices[rep_i];
                let base_plane = plane_offsets[rep_i];
                let depth = p.depths[rep_i];
                for b in 0..depth {
                    if (diff >> b) & 1 != 0 {
                        let plane = &mut planes[base_plane + b];
                        for w in 0..14 {
                            plane[w] ^= tape[w];
                        }
                    }
                }
            } else {
                // Known internal node: expand children with AES-128 MMO and push right then left.
                let aes = Aes128::new(&item.seed.to_be_bytes().into());
                let right = 2 * u + 1;
                let left = 2 * u;
                if subtree_in_pass(right, count, d_top, split_pow2, pass) {
                    let s_r = block(&aes, salt, 1, 0, u, 1);
                    stack[sp] = DfsItem {
                        node: right,
                        seed: s_r,
                        has_seed: true,
                    };
                    sp += 1;
                }
                if subtree_in_pass(left, count, d_top, split_pow2, pass) {
                    let s_l = block(&aes, salt, 1, 0, u, 0);
                    stack[sp] = DfsItem {
                        node: left,
                        seed: s_l,
                        has_seed: true,
                    };
                    sp += 1;
                }
            }
        }
    }

    let mut hashes = [0u8; MAX_TAU * 32];
    for i in 0..tau {
        tcom_ctx[i]
            .clone()
            .finalize_xof()
            .read(&mut hashes[32 * i..32 * i + 32]);
    }
    let root = shake::<32>(&[b"TRSD-ZK2-CROOT", &hashes[..32 * tau]]);

    *q_out = [0u128; 448];
    let mut bit = 0usize;
    for i in 0..tau {
        let hid = indices[i];
        let depth = p.depths[i];
        let base_plane = plane_offsets[i];
        for b in 0..depth {
            let plane = &planes[base_plane + b];
            let products = table(1u128 << bit);
            bit += 1;
            let apply_corr = i > 0 && ((hid >> b) & 1 != 0);
            for (t, value) in q_out.iter_mut().enumerate() {
                let byte = plane[t / 32].to_be_bytes()[(t / 2) % 16];
                let mut v = ((byte >> (4 * (t % 2))) & 15) as usize;
                if apply_corr {
                    v ^= nibble(corr, (i - 1) * 448 + t);
                }
                *value ^= products[v];
            }
        }
    }
    Some(root)
}

// Fold the public measurements, then evaluate the 16 trilinear terms.
fn folded(pk: &[u8], h1: &[u8], q: &[u128], delta: u128) -> u128 {
    let gamma = shake::<5760>(&[b"TRSD-ZK-GAMMA", h1]);
    let mut tensor = [0u128; 512];
    let mut y = 0u128;
    for r in 0..360 {
        let row = shake::<256>(&[
            b"TRSD-v0.2-A\0\0\x10\0\x08\x01\x68",
            &pk[..32],
            &(r as u16).to_be_bytes(),
        ]);
        let products = table(le(&gamma[16 * r..]));
        y ^= products[nibble(&pk[32..], r)];
        for (t, coefficient) in tensor.iter_mut().enumerate() {
            *coefficient ^= products[nibble(&row, t)];
        }
    }
    let mut result = mul(y, mul(delta, mul(delta, delta)));
    for term in q[..384].chunks_exact(24) {
        for i in 0..8 {
            for j in 0..8 {
                let uv = mul(term[i], term[8 + j]);
                for k in 0..8 {
                    result ^= mul(tensor[64 * i + 8 * j + k], mul(uv, term[16 + k]));
                }
            }
        }
    }
    result
}

fn weighted(values: &[u128]) -> u128 {
    values.iter().rev().fold(0, |acc, &x| mul(acc, 2) ^ x)
}

/// Verify an original message under a caller-selected T32 profile (11, 12 or 13).
/// The 212-byte public key is seed_A followed by packed measurements.
pub fn verify(id: u8, pk: &[u8], message: &[u8], proof: &[u8]) -> bool {
    let Some(p) = Profile::new(id) else {
        return false;
    };
    let tau = p.depths.len();
    let node_start = 281 + 224 * (tau - 1);
    let com_start = node_start + 16 * p.slots;
    if pk.len() != 212
        || proof.len() != com_start + 32 * tau
        || &proof[..4] != b"TZK2"
        || proof[4] != id
    {
        return false;
    }
    let salt = &proof[5..21];
    let h2 = &proof[57..89];
    let raw = shake::<18>(&[b"TRSD-ZK2-CHAL", h2, &proof[21..25]]);
    if raw[17] & 15 != 0 {
        return false;
    }
    let delta = le(&raw);
    let d = &proof[89..281];
    let corr = &proof[281..node_start];
    let mut q = [0u128; 448];
    let Some(root) = reconstruct_streaming(
        &p,
        delta,
        salt,
        corr,
        &proof[node_start..com_start],
        &proof[com_start..],
        &mut q,
    ) else {
        return false;
    };

    let instance = shake::<32>(&[b"TRSD-ZK-INST\0\x08\0\x10\x01\x68", pk]);
    // Feed the T32 binding directly to SHAKE, without allocating a message copy.
    let h1 = shake::<32>(&[
        b"TRSD-ZK2-H1",
        &instance,
        b"TRSD-SIG-v1\0",
        &[id],
        pk,
        &(message.len() as u64).to_be_bytes(),
        message,
        salt,
        &root,
        corr,
        d,
    ]);
    let products = table(delta);
    for t in 0..384 {
        q[t] ^= products[nibble(d, t)];
    }
    let a0 = folded(pk, &h1, &q, delta)
        ^ weighted(&q[384..416])
        ^ mul(weighted(&q[416..]) ^ le(&proof[25..41]), delta)
        ^ mul(le(&proof[41..57]), mul(delta, delta));
    let expected = shake::<32>(&[b"TRSD-ZK2-H2", &h1, &a0.to_le_bytes(), &proof[25..57]]);
    expected.as_slice() == h2
}
