use trsd_verify::{verify, verify_v2};

#[test]
fn t47_tzk3_public_vectors() {
    let data: serde_json::Value =
        serde_json::from_str(include_str!("../../results/t47_vectors.json")).unwrap();
    let bytes = |v: &serde_json::Value| hex::decode(v.as_str().unwrap()).unwrap();
    let pk = bytes(&data["pk"]);
    let rows = data["vectors"].as_array().unwrap();
    assert_eq!(rows.len(), 3);
    for (row, id) in rows.iter().zip(21u8..=23) {
        assert_eq!(row["id"].as_u64(), Some(id as u64));
        let mut msg = bytes(&row["message"]);
        let mut proof = bytes(&row["proof"]);
        assert!(verify_v2(id, &pk, &msg, &proof), "profile {id}");
        // TZK3 proofs are not TRSD-SIG-v1 signatures and profiles are not interchangeable.
        assert!(!verify(id, &pk, &msg, &proof));
        assert!(!verify(id - 10, &pk, &msg, &proof));
        assert!(!verify_v2(if id == 21 { 22 } else { 21 }, &pk, &msg, &proof));
        assert!(!verify_v2(id, &pk, &msg, &proof[1..]));
        // header, u_tilde, d, corrections (incl. hiding block) and last commitment byte
        for index in [3, 25, 89, 106, 107, 299, 299 + 241, proof.len() - 1] {
            proof[index] ^= 1;
            assert!(!verify_v2(id, &pk, &msg, &proof), "profile {id}, byte {index}");
            proof[index] ^= 1;
        }
        msg.push(0);
        assert!(!verify_v2(id, &pk, &msg, &proof));
    }
}
