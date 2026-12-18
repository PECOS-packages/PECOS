// Copyright 2026 The PECOS Developers
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "experimental-conditional-retirement")]

use pecos_trellis::{
    ConditionalLogicalRetirementDecision, ObsMask, SparseDem, TrellisConfig,
    TrellisStreamingDecoder,
};

// Literal expected bits captured before changing the sorted binary walk.
const EVIDENCE: u64 = 0x3c89_8000_0000_0000;
const CLASS_MASSES: [u64; 2] = [0xbfba_f8e8_210a_4156, 0xc002_6bb1_bbb5_5515];
const GAP: u64 = 0x4001_93ea_7aad_030a;

macro_rules! check_common {
    ($value:expr) => {{
        let value = &$value;
        assert_eq!(value.selected_class.words(), &[0]);
        assert_eq!(value.log_evidence_before.to_bits(), EVIDENCE);
        assert_eq!(value.runner_up_gap.map(f64::to_bits), Some(GAP));
        assert_eq!(value.states_before, 8);
        assert_eq!(value.class_log_masses.len(), 2);
        for (index, (mass, bits)) in value.class_log_masses.iter().zip(CLASS_MASSES).enumerate() {
            assert_eq!(mass.logical.words(), &[index as u64]);
            assert_eq!(mass.log_mass.to_bits(), bits);
        }
    }};
}

macro_rules! check_retired {
    ($value:expr) => {{
        let value = &$value;
        check_common!(value);
        assert_eq!(value.log_evidence_after.to_bits(), CLASS_MASSES[0]);
        assert_eq!(value.states_after, 4);
        assert_eq!(value.removed_states, 4);
        assert_eq!(value.progress.columns_processed, 3);
        assert_eq!(value.progress.newly_committed, [(0, false)]);
        assert_eq!(value.progress.committed.words(), &[0]);
        assert_eq!(value.progress.committed_mask.words(), &[1]);
    }};
}

#[test]
fn retirement_class_folds_match_original_bits() {
    let dem = SparseDem::from_dem_str("error(0.1) L0\nerror(0.2) L1\nerror(0.3) L2\n").unwrap();
    for linear in [false, true] {
        let mut stream = TrellisStreamingDecoder::from_sparse_dem(
            &dem,
            TrellisConfig {
                k: 64,
                delta: 100.0,
                incremental_score: true,
                column_order: Some(vec![0, 1, 2]),
                merge_indistinguishable: false,
                ..TrellisConfig::default()
            },
        )
        .unwrap();
        stream.advance_prediction().unwrap();
        let mut mask = ObsMask::new();
        mask.set(0);
        if linear {
            let preview = stream
                .preview_completed_linear_class(&[mask.clone()])
                .unwrap();
            check_common!(preview);
            assert_eq!(preview.selected_log_mass.to_bits(), CLASS_MASSES[0]);
            assert_eq!(preview.selected_state_count, 4);
            // The linear API exposes unconditional retirement only.
            check_retired!(stream.retire_completed_linear_class(&[mask]).unwrap());
        } else {
            let preview = stream.preview_completed_logical_class(&[0]).unwrap();
            check_common!(preview);
            assert_eq!(preview.selected_log_mass.to_bits(), CLASS_MASSES[0]);
            assert_eq!(preview.selected_state_count, 4);
            // 0.9 separates ascending-key and first-installation-order folds.
            let ConditionalLogicalRetirementDecision::Retired(retired) = stream
                .try_retire_completed_logical_class(&[0], 0.9)
                .unwrap()
            else {
                panic!("key-ordered class mass passes the 0.9 threshold")
            };
            check_retired!(retired);
        }
    }
}
