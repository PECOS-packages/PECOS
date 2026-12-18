// Copyright 2026 The PECOS Developers
// SPDX-License-Identifier: Apache-2.0

use pecos_trellis::{SparseDem, TrellisConfig, TrellisDecoder, TrellisResult, TrellisStatus};

#[derive(Debug, PartialEq, Eq)]
struct Bits {
    predicted: Vec<u64>,
    evidence: u64,
    gap: Option<u64>,
    masses: Vec<(Vec<u64>, u64)>,
    dropped: Option<u64>,
    peak: usize,
    columns: usize,
    transitions: u64,
    dropped_states: u64,
    bp_seconds: u64,
    bp_runs: u32,
    rungs: u32,
    status: TrellisStatus,
}

impl From<TrellisResult> for Bits {
    fn from(result: TrellisResult) -> Self {
        let TrellisResult {
            predicted,
            log_evidence,
            runner_up_gap,
            logical_masses,
            dropped_log_mass,
            peak_retained_states,
            processed_columns,
            transitions,
            dropped_states,
            bp_seconds,
            bp_runs,
            escalation_rungs_used,
            status,
        } = result;
        Self {
            predicted: predicted.words().to_vec(),
            evidence: log_evidence.to_bits(),
            gap: runner_up_gap.map(f64::to_bits),
            masses: logical_masses
                .into_iter()
                .map(|m| (m.logical.words().to_vec(), m.log_mass.to_bits()))
                .collect(),
            dropped: dropped_log_mass.map(f64::to_bits),
            peak: peak_retained_states,
            columns: processed_columns,
            transitions,
            dropped_states,
            bp_seconds: bp_seconds.to_bits(),
            bp_runs,
            rungs: escalation_rungs_used,
            status,
        }
    }
}

// Each syndrome XORs the detector supports of these zero-based mechanism indices.
// The cases were selected by comparing public result bits under carried-score mutations.

#[derive(Clone, Copy)]
enum Order {
    Reverse,
    Deadline,
}

struct Case {
    name: &'static str,
    source: &'static str,
    k: usize,
    delta: f64,
    alpha: f64,
    order: Order,
    fired: &'static [usize],
}

const D3: &str =
    include_str!("../../../examples/surface_code_circuits/surface_code_d3_z_pecos.dem");
const D5: &str = include_str!("../../../examples/surface_code_circuits/surface_code_d5_z_stim.dem");

fn cases() -> [Case; 4] {
    [
        Case {
            name: "d5z-stim/order=2/k=32/delta=12/seed=55",
            source: D5,
            k: 32,
            delta: 12.0,
            alpha: 0.5,
            order: Order::Deadline,
            fired: &[182, 732, 672, 284, 837, 64, 175, 584, 663, 590, 223, 823],
        },
        Case {
            name: "d5z-stim/order=1/k=7/delta=12/seed=59",
            source: D5,
            k: 7,
            delta: 12.0,
            alpha: 0.5,
            order: Order::Reverse,
            fired: &[
                244, 196, 101, 647, 633, 814, 24, 824, 618, 708, 325, 818, 755, 628, 91, 752,
            ],
        },
        Case {
            name: "d3z-pecos/order=1/k=32/delta=100/seed=53",
            source: D3,
            k: 32,
            delta: 100.0,
            alpha: 1.0,
            order: Order::Reverse,
            fired: &[119, 78, 187, 174, 159, 131, 194, 28, 65, 170],
        },
        Case {
            name: "d5z-stim/order=2/k=3/delta=100/seed=61",
            source: D5,
            k: 3,
            delta: 100.0,
            alpha: 1.0,
            order: Order::Deadline,
            fired: &[722, 791, 615],
        },
    ]
}
// Literal expected bits captured from unmodified origin/dev (bdb844ddc).
fn expected() -> [Bits; 4] {
    [
        Bits {
            predicted: vec![0x0],
            evidence: 0xc04a_a758_3dc3_05c9,
            gap: Some(0x401e_730e_1505_5058),
            masses: vec![
                (vec![0x0], 0xc04a_a768_6f44_09e1),
                (vec![0x1], 0xc04e_75ca_31e4_b3ec),
            ],
            dropped: Some(0xc011_bb2d_79a3_63e7),
            peak: 0x20,
            columns: 0x35f,
            transitions: 0xbbf8,
            dropped_states: 0x54ec,
            bp_seconds: 0x0,
            bp_runs: 0x0,
            rungs: 0x0,
            status: TrellisStatus::Pruned {
                k_capped: true,
                delta_pruned: true,
            },
        },
        Bits {
            predicted: vec![0x0],
            evidence: 0xc055_dd50_6fa5_e550,
            gap: None,
            masses: vec![(vec![0x0], 0xc055_dd50_6fa5_e550)],
            dropped: Some(0xbffe_64be_dc8a_39f9),
            peak: 0x7,
            columns: 0x35f,
            transitions: 0x2dec,
            dropped_states: 0x1501,
            bp_seconds: 0x0,
            bp_runs: 0x0,
            rungs: 0x0,
            status: TrellisStatus::Pruned {
                k_capped: true,
                delta_pruned: true,
            },
        },
        Bits {
            predicted: vec![0x1],
            evidence: 0xc03f_6fe2_1ca6_d8b0,
            gap: Some(0x3fbf_7652_a2ec_6600),
            masses: vec![
                (vec![0x1], 0xc040_090a_599c_baba),
                (vec![0x0], 0xc040_18c5_82ee_30ed),
            ],
            dropped: Some(0xbf6e_c8f0_7c4a_f348),
            peak: 0x20,
            columns: 0xdd,
            transitions: 0x3520,
            dropped_states: 0x153e,
            bp_seconds: 0x0,
            bp_runs: 0x0,
            rungs: 0x0,
            status: TrellisStatus::Pruned {
                k_capped: true,
                delta_pruned: false,
            },
        },
        Bits {
            predicted: vec![0x0],
            evidence: 0xc037_9929_5236_c102,
            gap: Some(0x4041_fcef_7554_d113),
            masses: vec![
                (vec![0x0], 0xc037_9929_5236_c102),
                (vec![0x1], 0xc04d_c984_1e70_3194),
            ],
            dropped: Some(0xbf8c_20b8_e0a6_3d32),
            peak: 0x3,
            columns: 0x35f,
            transitions: 0x1434,
            dropped_states: 0x930,
            bp_seconds: 0x0,
            bp_runs: 0x0,
            rungs: 0x0,
            status: TrellisStatus::Pruned {
                k_capped: true,
                delta_pruned: false,
            },
        },
    ]
}

#[test]
fn carried_pruned_surface_results_match_original_bits() {
    for (case, expected) in cases().into_iter().zip(expected()) {
        let dem = SparseDem::from_dem_str(case.source).unwrap();
        let order = match case.order {
            Order::Reverse => (0..dem.mechanisms.len()).rev().collect(),
            Order::Deadline => pecos_trellis::deadline_column_order(&dem).unwrap(),
        };
        let mut decoder = TrellisDecoder::from_sparse_dem(
            &dem,
            TrellisConfig {
                k: case.k,
                delta: case.delta,
                score_alpha: case.alpha,
                column_order: Some(order),
                incremental_score: true,
                dropped_mass: true,
                ..TrellisConfig::default()
            },
        )
        .unwrap();
        let mut syndrome = vec![0; dem.num_detectors];
        for &index in case.fired {
            for &detector in &dem.mechanisms[index].1 {
                syndrome[detector as usize] ^= 1;
            }
        }
        let actual = Bits::from(decoder.decode(&syndrome).unwrap());
        assert_eq!(actual, expected, "case={}", case.name);
    }
}
