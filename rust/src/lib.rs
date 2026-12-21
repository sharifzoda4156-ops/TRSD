//! Public-input TRSD-SIG-v1 verifier for the fixed T32 parameter set.
//! No signing, secret material or calls into the Python/C implementations.
#![forbid(unsafe_code)]

use aes::{Aes128, cipher::{BlockEncrypt, KeyInit}};
use sha3::{Shake256, digest::{Update, ExtendableOutput, XofReader}};

fn shake<const N: usize>(parts: &[&[u8]]) -> [u8; N] {
    let mut state = Shake256::default();
    for part in parts {
        state.update(part);
    }
    let mut out = [0; N];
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
    let mut result = 0;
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
    let mut t = [0; 16];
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
            11 => &[11,11,11,11,11,11,11,11,10,10,10,10],
            12 => &[13,13,13,13,13,13,13,13,12,12],
            13 => &[16; 8],
            _ => return None,
        };
        Some(Self { depths, slots: if id == 11 { 107 } else { 109 } })
    }

    // Only the first eight repetitions have a second half.
    fn pos(&self, i: usize, j: usize) -> usize {
        let split = 1 << (self.depths[0] - 1);
        j.min(split) * self.depths.len() + j.saturating_sub(split) * 8 + i
    }
}

fn block(aes: &Aes128, salt: u128, domain: u8, rep: usize, idx: usize, ctr: usize) -> u128 {
    let tweak = salt ^ ((domain as u128) << 120) ^ ((rep as u128) << 112)
        ^ ((idx as u128) << 80) ^ ((ctr as u128) << 64);
    let mut input = aes::Block::from(tweak.to_be_bytes());
    aes.encrypt_block(&mut input);
    let encrypted = u128::from_be_bytes(input.into());
    if domain == 3 { encrypted } else { encrypted ^ tweak }
}

struct Opening {
    root: [u8; 32],
    q: [u128; 448],
}

fn reconstruct(p: &Profile, delta: u128, salt_bytes: &[u8], corr: &[u8],
               nodes: &[u8], commitments: &[u8]) -> Option<Opening> {
    let salt = u128::from_be_bytes(salt_bytes.try_into().ok()?);
    let count: usize = p.depths.iter().map(|&d| 1usize << d).sum();
    let mut hidden = vec![false; 2 * count];
    let mut indices = Vec::new();
    let mut offset = 0usize;
    for (i, &depth) in p.depths.iter().enumerate() {
        let j = ((delta >> offset) as usize) & ((1 << depth) - 1);
        offset += depth;
        indices.push(j);
        let mut u = count + p.pos(i, j);
        while u != 0 {
            hidden[u] = true;
            u /= 2;
        }
    }

    // Heap order gives the canonical order of the disclosed subtree roots.
    let mut seeds = vec![0u128; 2 * count];
    let mut used = 0;
    for u in 1..count {
        if hidden[u] {
            for v in [2*u, 2*u+1] {
                if !hidden[v] {
                    seeds[v] = u128::from_be_bytes(nodes.get(used..used+16)?.try_into().ok()?);
                    used += 16;
                }
            }
        } else {
            let aes = Aes128::new(&seeds[u].to_be_bytes().into());
            for c in 0..2 {
                seeds[2*u+c] = block(&aes, salt, 1, 0, u, c);
            }
        }
    }
    if nodes[used..].iter().any(|&b| b != 0) {
        return None;
    }

    let mut hashes = Vec::new();
    let mut q = [0; 448];
    let mut bit = 0;
    for (i, &depth) in p.depths.iter().enumerate() {
        let hid = indices[i];
        let mut planes = vec![[0u128; 14]; depth];
        let mut stream = Vec::with_capacity(32 << depth);
        for j in 0..(1 << depth) {
            if j == hid {
                stream.extend_from_slice(&commitments[32*i..32*i+32]);
                continue;
            }
            let seed = seeds[count + p.pos(i, j)];
            let aes = Aes128::new(&seed.to_be_bytes().into());
            for c in 0..2 {
                stream.extend_from_slice(&block(&aes, salt, 2, i, j, c).to_be_bytes());
            }
            let tape: [u128; 14] = std::array::from_fn(|c| block(&aes, salt, 3, i, j, c));
            for (b, plane) in planes.iter_mut().enumerate() {
                if ((j ^ hid) >> b) & 1 != 0 {
                    for (dst, src) in plane.iter_mut().zip(&tape) {
                        *dst ^= *src;
                    }
                }
            }
        }
        hashes.extend_from_slice(&shake::<32>(&[b"TRSD-ZK2-TCOM", salt_bytes, &[i as u8], &stream]));
        for (b, plane) in planes.iter().enumerate() {
            let products = table(1u128 << bit);
            bit += 1;
            for (t, value) in q.iter_mut().enumerate() {
                let byte = plane[t / 32].to_be_bytes()[(t / 2) % 16];
                let mut v = ((byte >> (4 * (t % 2))) & 15) as usize;
                if i > 0 && (hid >> b) & 1 != 0 {
                    v ^= nibble(corr, (i - 1) * 448 + t);
                }
                *value ^= products[v];
            }
        }
    }
    Some(Opening { root: shake(&[b"TRSD-ZK2-CROOT", &hashes]), q })
}

// Fold the public measurements, then evaluate the 16 trilinear terms.
fn folded(pk: &[u8], h1: &[u8], q: &[u128], delta: u128) -> u128 {
    let gamma = shake::<5760>(&[b"TRSD-ZK-GAMMA", h1]);
    let mut tensor = [0; 512];
    let mut y = 0;
    for r in 0..360 {
        let row = shake::<256>(&[b"TRSD-v0.2-A\0\0\x10\0\x08\x01\x68",
                                 &pk[..32], &(r as u16).to_be_bytes()]);
        let products = table(le(&gamma[16*r..]));
        y ^= products[nibble(&pk[32..], r)];
        for (t, coefficient) in tensor.iter_mut().enumerate() {
            *coefficient ^= products[nibble(&row, t)];
        }
    }
    let mut result = mul(y, mul(delta, mul(delta, delta)));
    for term in q[..384].chunks_exact(24) {
        for i in 0..8 {
            for j in 0..8 {
                let uv = mul(term[i], term[8+j]);
                for k in 0..8 {
                    result ^= mul(tensor[64*i + 8*j + k], mul(uv, term[16+k]));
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
    let Some(p) = Profile::new(id) else { return false };
    let tau = p.depths.len();
    let node_start = 281 + 224 * (tau - 1);
    let com_start = node_start + 16 * p.slots;
    if pk.len() != 212 || proof.len() != com_start + 32 * tau
        || &proof[..4] != b"TZK2" || proof[4] != id {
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
    let Some(Opening { root, mut q }) = reconstruct(
        &p, delta, salt, corr, &proof[node_start..com_start], &proof[com_start..]
    ) else { return false };

    let instance = shake::<32>(&[b"TRSD-ZK-INST\0\x08\0\x10\x01\x68", pk]);
    // Feed the T32 binding directly to SHAKE, without allocating a message copy.
    let h1 = shake::<32>(&[b"TRSD-ZK2-H1", &instance, b"TRSD-SIG-v1\0", &[id],
                           pk, &(message.len() as u64).to_be_bytes(), message,
                           salt, &root, corr, d]);
    let products = table(delta);
    for t in 0..384 {
        q[t] ^= products[nibble(d, t)];
    }
    let a0 = folded(pk, &h1, &q, delta) ^ weighted(&q[384..416])
        ^ mul(weighted(&q[416..]) ^ le(&proof[25..41]), delta)
        ^ mul(le(&proof[41..57]), mul(delta, delta));
    let expected = shake::<32>(&[b"TRSD-ZK2-H2", &h1, &a0.to_le_bytes(), &proof[25..57]]);
    expected.as_slice() == h2
}
