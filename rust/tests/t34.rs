use trsd_verify::verify;

#[test]
fn t34_public_vectors() {
    let data: serde_json::Value =
        serde_json::from_str(include_str!("../../results/t34_vectors.json")).unwrap();
    let bytes = |v: &serde_json::Value| hex::decode(v.as_str().unwrap()).unwrap();
    let pk = bytes(&data["pk"]);
    let rows = data["vectors"].as_array().unwrap();
    assert_eq!(rows.len(), 3);
    for (row, id) in rows.iter().zip(11u8..=13) {
        assert_eq!(row["id"].as_u64(), Some(id as u64));
        let mut msg = bytes(&row["message"]);
        let mut proof = bytes(&row["proof"]);
        assert!(verify(id, &pk, &msg, &proof), "profile {id}");
        assert!(!verify(0, &pk, &msg, &proof));
        assert!(!verify(if id == 11 { 12 } else { 11 }, &pk, &msg, &proof));
        assert!(!verify(id, &pk[..211], &msg, &proof));
        assert!(!verify(id, &pk, &msg, &proof[1..]));
        proof.push(0);
        assert!(!verify(id, &pk, &msg, &proof));
        proof.pop();
        let mut other = pk.clone();
        other[32] ^= 1;
        assert!(!verify(id, &other, &msg, &proof));
        for index in [3, 25, 89, 281, proof.len()-1] {
            proof[index] ^= 1;
            assert!(!verify(id, &pk, &msg, &proof), "profile {id}, byte {index}");
            proof[index] ^= 1;
        }
        msg.push(0);
        assert!(!verify(id, &pk, &msg, &proof));
    }
}
