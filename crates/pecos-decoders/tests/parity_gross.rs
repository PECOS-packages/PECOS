//! Real circuit-level gross-code shots must satisfy each decoder's own model.
#![cfg(all(feature = "ldpc", feature = "relay-bp"))]
use pecos_decoders::{DecodeModel, DecoderSpec};
#[test]
fn gross_code_sampled_shots_are_in_span() {
    let specs = ["relay_bp", "min_sum_bp", "bp_osd", "bp_lsd", "belief_find"];
    for name in specs {
        let dem = include_str!("../../pecos-bp/tests/data/gross_144_12_12.dem");
        let mut decoder = DecoderSpec::parse(name)
            .unwrap()
            .build(&DecodeModel::SingleDem(dem.into()))
            .unwrap();
        let start = std::time::Instant::now();
        let mut count = 0;
        for shot in include_str!("../../pecos-bp/tests/data/gross_144_12_12_shots.txt").lines() {
            let syndrome: Vec<_> = shot
                .split_whitespace()
                .next()
                .unwrap()
                .bytes()
                .map(|b| b - b'0')
                .collect();
            decoder
                .decode_obs(&syndrome)
                .unwrap_or_else(|e| panic!("{name} shot {count}: {e}"));
            count += 1;
        }
        assert_eq!(count, 100);
        eprintln!("gross {name}: {:?}", start.elapsed());
    }
}
