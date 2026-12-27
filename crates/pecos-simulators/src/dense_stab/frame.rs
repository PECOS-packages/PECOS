// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! The Pauli frame in coordinates of the current paired generators.
//! A bit means the pending Pauli anticommutes with that generator.
//! Conjugating both by the same Clifford preserves every bit.
use super::{CliffordGateable, DenseStab, MeasurementResult, QubitId, Rng, SeedableRng};
use core::fmt::Debug;
use pecos_core::gate_type::GateType;
use pecos_random::rng_ext::RngProbabilityExt;

mod product;
mod read;

pub(crate) struct Pending {
    stab: Vec<u64>,
    destab: Vec<u64>,
    dirty: bool,
}

fn accumulate(mask: &mut [u64], x: &[u64], z: &[u64], q: usize, kind: GateType) {
    let base = q * mask.len();
    for j in 0..mask.len() {
        let flip = match kind {
            GateType::X => z[base + j],
            GateType::Y => x[base + j] ^ z[base + j],
            _ => x[base + j],
        };
        mask[j] ^= flip;
    }
}

fn drain(signs: &mut [u64], mask: &mut [u64]) {
    for j in 0..mask.len() {
        signs[j] ^= mask[j];
        mask[j] = 0;
    }
}

impl<R: Rng> DenseStab<R> {
    pub(crate) fn empty_frame(&self) -> Pending {
        Pending {
            stab: vec![0; self.words_per_col],
            destab: vec![0; self.words_per_col],
            dirty: false,
        }
    }

    pub(crate) fn defer(&self, frame: &mut Pending, kind: GateType, qubits: &[QubitId]) {
        for &id in qubits {
            let q = id.index();
            accumulate(&mut frame.stab, &self.stab_col_x, &self.stab_col_z, q, kind);
            accumulate(
                &mut frame.destab,
                &self.destab_col_x,
                &self.destab_col_z,
                q,
                kind,
            );
        }
        frame.dirty |= !qubits.is_empty();
    }

    pub(crate) fn flush_frame(&mut self, frame: &mut Pending) {
        if frame.dirty {
            drain(&mut self.stab_signs_minus, &mut frame.stab);
            drain(&mut self.destab_signs_minus, &mut frame.destab);
            frame.dirty = false;
        }
    }
}

impl<R: SeedableRng + Rng + Debug> DenseStab<R> {
    fn measure_framed(&mut self, frame: &mut Pending, q: usize) -> MeasurementResult {
        if !frame.dirty {
            return self.sample_z(q);
        }
        let deterministic = self.deterministic_meas(q);
        let w = self.words_per_col;
        let base = q * w;
        let sx = &self.stab_col_x[base..base + w];
        let dx = &self.destab_col_x[base..base + w];
        let flip = read::parity(&frame.stab, dx) ^ read::parity(&frame.destab, sx);
        let fixed = deterministic.is_some();
        let raw = if let Some(result) = deterministic {
            result.outcome
        } else {
            let p = self.measurement_pivot(q);
            read::rebase(&mut frame.stab, &mut frame.destab, sx, dx, p, flip);
            // Couple to eager execution. Sample the logical bit, then
            // choose the matching branch of the uncorrected tableau.
            let outcome = self.rng.coin_flip() ^ flip;
            self.collapse_at(q, p, outcome);
            outcome
        };
        MeasurementResult {
            outcome: raw ^ flip,
            is_deterministic: fixed,
        }
    }
}

impl<R: SeedableRng + Rng + Debug + Clone> DenseStab<R> {
    pub(crate) fn read_framed(
        &mut self,
        frame: &mut Pending,
        kind: GateType,
        qubits: &[QubitId],
    ) -> Vec<MeasurementResult> {
        if matches!(kind, GateType::MX) {
            self.h(qubits);
        }
        let mut results = Vec::with_capacity(qubits.len());
        for &q in qubits {
            results.push(self.measure_framed(frame, q.index()));
        }
        if matches!(
            kind,
            GateType::MPZ | GateType::PZ | GateType::PX | GateType::QAlloc
        ) {
            // Reset uses the logical outcomes. Finish the entire batch
            // before queuing corrections, just as in CliffordGateable::mpz.
            let corrections: Vec<_> = qubits
                .iter()
                .zip(results.iter())
                .filter(|(_, r)| r.outcome)
                .map(|(&q, _)| q)
                .collect();
            self.defer(frame, GateType::X, &corrections);
        }
        if matches!(kind, GateType::MX | GateType::PX) {
            self.h(qubits);
        }
        if matches!(kind, GateType::PX | GateType::PZ | GateType::QAlloc) {
            results.clear();
        }
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CliffordGateable, StabilizerTableauSimulator};

    #[test]
    fn deterministic_product_uses_all_selected_mask_words_without_flushing() {
        // Z on t is the product of three stabilizers across three words.
        let mut sim = DenseStab::new(129);
        let [a, b, t] = [0, 64, 128].map(QubitId);
        sim.cx(&[(a, t)]).cx(&[(b, t)]);
        let raw = sim.full_tableau();
        let mut frame = sim.empty_frame();
        for (q, expected) in [(t, true), (a, true), (b, true), (t, false)] {
            sim.defer(&mut frame, GateType::X, &[q]);
            let r = sim.measure_framed(&mut frame, t.index());
            assert!(r.is_deterministic);
            assert_eq!(r.outcome, expected);
            assert_eq!(sim.full_tableau(), raw);
        }
        sim.flush_frame(&mut frame);
        let mut reference = DenseStab::new(129);
        reference.cx(&[(a, t)]).cx(&[(b, t)]).x(&[a, b]);
        assert_eq!(sim.full_tableau(), reference.full_tableau());
    }

    #[test]
    fn random_collapse_leaves_the_raw_bell_pair_on_the_opposite_branch() {
        let [a, b] = [64, 128].map(QubitId);
        for kind in [GateType::MZ, GateType::MX] {
            let mut sim = DenseStab::with_seed(129, 42);
            sim.h(&[a]).cx(&[(a, b)]);
            let mut reference = sim.clone();
            let mut frame = sim.empty_frame();
            // Y anticommutes with either observable. It also changes
            // the old stabilizer sign that moves into a dual row.
            sim.defer(&mut frame, GateType::Y, &[b]);
            let r = sim.read_framed(&mut frame, kind, &[b]);
            assert!(!r[0].is_deterministic);
            let logical = r[0].outcome;
            let mut raw = sim.clone();
            let probe = if kind == GateType::MZ {
                raw.mz(&[a, b])
            } else {
                raw.mx(&[a, b])
            };
            assert!(
                probe
                    .iter()
                    .all(|m| m.is_deterministic && m.outcome != logical)
            );
            let again = sim.read_framed(&mut frame, kind, &[b, a]);
            assert!(again.iter().all(|m| m.is_deterministic));
            assert_eq!(again[0].outcome, logical);
            assert_ne!(again[1].outcome, logical);
            sim.flush_frame(&mut frame);
            reference.y(&[b]);
            let eager = if kind == GateType::MZ {
                reference.mz(&[b])
            } else {
                reference.mx(&[b])
            };
            assert_eq!(eager[0].outcome, logical);
            assert_eq!(sim.full_tableau(), reference.full_tableau());
        }
    }

    #[test]
    fn trivial_reset_preserves_the_clean_read_path() {
        let mut sim = DenseStab::new(65);
        let mut frame = sim.empty_frame();
        let qs = [QubitId(0), QubitId(64)];
        let results = sim.read_framed(&mut frame, GateType::MPZ, &qs);
        assert!(results.iter().all(|m| m.is_deterministic && !m.outcome));
        assert!(!frame.dirty);
    }

    #[test]
    fn resets_keep_their_corrections_in_the_frame() {
        let q = QubitId(0);
        for kind in [GateType::PZ, GateType::QAlloc, GateType::PX, GateType::MPZ] {
            let mut sim = DenseStab::new(2);
            sim.x(&[q]);
            let mut frame = sim.empty_frame();
            sim.defer(&mut frame, GateType::Z, &[q]);
            let r = sim.read_framed(&mut frame, kind, &[q]);
            if kind == GateType::MPZ {
                assert!(r[0].is_deterministic && r[0].outcome);
            } else {
                assert!(r.is_empty());
            }
            // Raw |1> (or |->) and logical |0> (or |+>) must differ.
            let mut raw = sim.clone();
            let (basis, probe) = if kind == GateType::PX {
                (GateType::MX, raw.mx(&[q]))
            } else {
                (GateType::MZ, raw.mz(&[q]))
            };
            assert!(probe[0].is_deterministic && probe[0].outcome);
            let logical = sim.read_framed(&mut frame, basis, &[q]);
            assert!(logical[0].is_deterministic && !logical[0].outcome);
        }
    }

    #[test]
    fn pending_corrections_do_not_mutate_the_simulator_until_flush() {
        let mut sim = DenseStab::new(65);
        let q = QubitId(64);
        let p = QubitId(0);
        let mut frame = sim.empty_frame();
        let initial = sim.full_tableau();
        sim.defer(&mut frame, GateType::Y, &[q]);
        assert_eq!(sim.full_tableau(), initial);
        assert_eq!(frame.stab, [0, 1]);
        assert_eq!(frame.destab, [0, 1]);

        let mut reference = sim.clone();
        reference.y(&[q]).cx(&[(q, p)]).h(&[q]);
        sim.cx(&[(q, p)]).h(&[q]);
        sim.flush_frame(&mut frame);
        assert_eq!(sim.full_tableau(), reference.full_tableau());
        assert!(!frame.dirty);
        assert_eq!(frame.stab, [0, 0]);
        assert_eq!(frame.destab, [0, 0]);
        sim.flush_frame(&mut frame);
        assert_eq!(sim.full_tableau(), reference.full_tableau());
    }
}
