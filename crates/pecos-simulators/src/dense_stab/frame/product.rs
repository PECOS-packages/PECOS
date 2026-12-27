// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Joint measurements using one in-place parity accumulator.
use super::{
    CliffordGateable, Debug, DenseStab, GateType, MeasurementResult, Pending, QubitId, Rng,
    SeedableRng,
};
use crate::dense_stab::phase::Kind;
use pecos_core::{Pauli, PauliString, QuarterPhase};

mod syndrome;

#[derive(Clone, Copy)]
enum Pulse {
    H(QubitId),
    Phase(QubitId),
    Parity(QubitId, QubitId),
}

// The first non-identity factor supplies the accumulator. Each later
// wire contributes exactly one bit, without a separate measurement.
fn gather(terms: &[(Pauli, QubitId)]) -> Vec<Pulse> {
    let pivot = terms[0].1;
    let mut gates = Vec::new();
    for (j, &(axis, q)) in terms.iter().enumerate() {
        if matches!(axis, Pauli::Y) {
            gates.push(Pulse::Phase(q));
        }
        if matches!(axis, Pauli::X | Pauli::Y) {
            gates.push(Pulse::H(q));
        }
        if j != 0 {
            gates.push(Pulse::Parity(q, pivot));
        }
    }
    gates
}

impl<R: SeedableRng + Rng + Debug + Clone> DenseStab<R> {
    fn product_gate(&mut self, pulse: Pulse, back: bool) {
        match pulse {
            Pulse::Phase(q) => {
                let op = if back { Kind::S } else { Kind::Sdg };
                self.apply_phase(q.index(), q.index(), op);
            }
            Pulse::H(q) => {
                self.h(&[q]);
            }
            Pulse::Parity(c, t) => {
                self.cx(&[(c, t)]);
            }
        }
    }

    fn product_read(
        &mut self,
        frame: &mut Pending,
        terms: &[(Pauli, QubitId)],
        negative: bool,
    ) -> MeasurementResult {
        if terms.is_empty() {
            return MeasurementResult {
                outcome: negative,
                is_deterministic: true,
            };
        }
        let gates = gather(terms);
        for &gate in &gates {
            self.product_gate(gate, false);
        }
        let r = self.measure_framed(frame, terms[0].1.index());
        let mut j = gates.len();
        while j > 0 {
            j -= 1;
            self.product_gate(gates[j], true);
        }
        MeasurementResult {
            outcome: r.outcome ^ negative,
            is_deterministic: r.is_deterministic,
        }
    }

    fn defer_product(&self, frame: &mut Pending, correction: &PauliString) {
        for &(axis, q) in correction.paulis() {
            let kind = match axis {
                Pauli::X => GateType::X,
                Pauli::Y => GateType::Y,
                Pauli::Z => GateType::Z,
                Pauli::I => continue,
            };
            self.defer(frame, kind, &[q]);
        }
    }

    fn check_observable(&self, observable: &PauliString) -> Result<(), String> {
        observable
            .validate_width(self.num_qubits)
            .map_err(|e| e.to_string())?;
        if matches!(
            observable.phase(),
            QuarterPhase::PlusI | QuarterPhase::MinusI
        ) {
            return Err("Pauli measurement requires a Hermitian observable".into());
        }
        Ok(())
    }

    /// Measure one signed Pauli product, preserving coherence within each eigenspace.
    ///
    /// The result is false for eigenvalue +1 and true for -1. The two signed
    /// identities are deterministic. This uses one joint measurement, even
    /// for a product of many factors. No ancilla is needed.
    ///
    /// ```
    /// use pecos_core::{PauliString, QubitId};
    /// use pecos_simulators::{CliffordGateable, DenseStab};
    ///
    /// let mut sim = DenseStab::new(2);
    /// sim.h(&[QubitId(0)]).cx(&[(QubitId(0), QubitId(1))]);
    /// let yy = sim.measure_pauli_product(&PauliString::ys(&[0, 1])).unwrap();
    /// assert!(yy.is_deterministic && yy.outcome);
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects imaginary phases and out-of-range factors before changing the state.
    pub fn measure_pauli_product(
        &mut self,
        observable: &PauliString,
    ) -> Result<MeasurementResult, String> {
        self.check_observable(observable)?;
        let mut frame = self.empty_frame();
        // A clean frame stays clean through every gate and the read.
        Ok(self.product_read(
            &mut frame,
            observable.paulis(),
            matches!(observable.phase(), QuarterPhase::MinusOne),
        ))
    }

    /// Apply a Pauli correction and measure signed products in slice order.
    ///
    /// The correction remains in the frame across all checks, including
    /// noncommuting ones, and is applied to the tableau on return. Its global
    /// phase has no effect. An empty check list still applies the correction.
    /// Each outcome has the convention of [`Self::measure_pauli_product`].
    ///
    /// # Errors
    ///
    /// An out-of-range factor or a non-Hermitian check rejects the whole
    /// batch before any changes to the tableau or RNG.
    pub fn measure_pauli_products_with_frame(
        &mut self,
        correction: &PauliString,
        checks: &[PauliString],
    ) -> Result<Vec<MeasurementResult>, String> {
        correction
            .validate_width(self.num_qubits)
            .map_err(|e| e.to_string())?;
        for check in checks {
            self.check_observable(check)?;
        }
        let mut frame = self.empty_frame();
        self.defer_product(&mut frame, correction);
        let mut results = Vec::with_capacity(checks.len());
        for check in checks {
            let negative = matches!(check.phase(), QuarterPhase::MinusOne);
            results.push(self.product_read(&mut frame, check.paulis(), negative));
        }
        self.flush_frame(&mut frame);
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StabilizerTableauSimulator;

    #[test]
    fn raw_parity_collapses_on_the_opposite_branch_before_flush() {
        let [a, b] = [QubitId(0), QubitId(128)];
        let mut sim = DenseStab::with_seed(129, 57);
        sim.h(&[a, b]);
        let mut frame = sim.empty_frame();
        sim.defer(&mut frame, GateType::Y, &[b]);
        let zz = PauliString::zs(&[0, 128]);
        let xx = PauliString::xs(&[0, 128]);
        let first = sim.product_read(&mut frame, zz.paulis(), false);
        assert!(!first.is_deterministic);
        let raw = sim.full_tableau();
        for (check, expected) in [(&zz, first.outcome), (&xx, true)] {
            let uncorrected = sim.clone().measure_pauli_product(check).unwrap();
            assert!(uncorrected.is_deterministic && uncorrected.outcome != expected);
            let logical = sim.product_read(&mut frame, check.paulis(), false);
            assert!(logical.is_deterministic && logical.outcome == expected);
            assert_eq!(sim.full_tableau(), raw);
        }
        sim.flush_frame(&mut frame);
        assert_eq!(
            sim.measure_pauli_product(&zz).unwrap().outcome,
            first.outcome
        );
        assert!(sim.measure_pauli_product(&xx).unwrap().outcome);
    }
}
