// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Serial controlled-Pauli syndrome extraction with a reusable ancilla.
use super::{
    Debug, DenseStab, GateType, Kind, MeasurementResult, Pauli, PauliString, Pending, Pulse,
    QuarterPhase, QubitId, Rng, SeedableRng,
};

impl<R: SeedableRng + Rng + Debug + Clone> DenseStab<R> {
    fn ancilla_is_zero(&mut self, q: usize) -> bool {
        match self.deterministic_meas(q) {
            Some(result) => !result.outcome,
            None => false,
        }
    }

    fn controlled_factor(&mut self, a: QubitId, q: QubitId, axis: Pauli) {
        match axis {
            Pauli::X => self.product_gate(Pulse::Parity(a, q), false),
            Pauli::Y => {
                // S X S† = Y, including the relative phase of the control.
                self.product_gate(Pulse::Phase(q), false);
                self.product_gate(Pulse::Parity(a, q), false);
                self.product_gate(Pulse::Phase(q), true);
            }
            Pauli::Z => self.apply_phase(a.index(), q.index(), Kind::Cz),
            Pauli::I => {}
        }
    }

    fn syndrome_read(
        &mut self,
        frame: &mut Pending,
        a: QubitId,
        check: &PauliString,
    ) -> MeasurementResult {
        self.product_gate(Pulse::H(a), false);
        // Distinct sites. Descending order builds the sparse tensor product
        // from the right, just as in the direct measurement specification.
        for &(axis, q) in check.paulis().iter().rev() {
            self.controlled_factor(a, q, axis);
        }
        self.product_gate(Pulse::H(a), true);
        let bit = self.measure_framed(frame, a.index());
        // Reset from the logical ancilla bit before applying the check sign.
        if bit.outcome {
            self.defer(frame, GateType::X, &[a]);
        }
        MeasurementResult {
            outcome: bit.outcome ^ matches!(check.phase(), QuarterPhase::MinusOne),
            is_deterministic: bit.is_deterministic,
        }
    }

    fn syndrome_round(
        &mut self,
        frame: &mut Pending,
        a: QubitId,
        checks: &[PauliString],
        correction: &PauliString,
    ) -> Vec<MeasurementResult> {
        self.defer_product(frame, correction);
        let mut results = Vec::with_capacity(checks.len());
        for check in checks {
            results.push(self.syndrome_read(frame, a, check));
        }
        results
    }

    /// Extract ordered signed Pauli checks using one reusable ancilla.
    ///
    /// Each entry in `corrections` starts a round by applying that Pauli to
    /// the data, up to global phase. Use `PauliString::identity()` for an
    /// uncorrected round. Data corrections and ancilla resets share one
    /// pending frame, applied to the tableau on return.
    ///
    /// Results are indexed by round, then check. A true bit denotes the
    /// −1 eigenspace. The ancilla must start in |0⟩ and finishes in |0⟩.
    /// Noncommuting checks are measured in slice order. With no checks,
    /// corrections still take effect. With no corrections there are no rounds.
    ///
    /// ```
    /// use pecos_core::{PauliString, QubitId};
    /// use pecos_simulators::DenseStab;
    ///
    /// let mut sim = DenseStab::new(4);
    /// let checks = [PauliString::zs(&[0, 1]), PauliString::zs(&[1, 2])];
    /// let rounds = [PauliString::x(1), PauliString::identity(), PauliString::x(1)];
    /// let log = sim.extract_syndrome_rounds(QubitId(3), &checks, &rounds).unwrap();
    /// assert!(log[0][0].outcome && log[1][1].outcome);
    /// assert!(log[2].iter().all(|bit| !bit.outcome));
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects out-of-range qubits, non-Hermitian checks, use of the ancilla
    /// as data, or an ancilla outside |0⟩ before changing the state or RNG.
    pub fn extract_syndrome_rounds(
        &mut self,
        ancilla: QubitId,
        checks: &[PauliString],
        corrections: &[PauliString],
    ) -> Result<Vec<Vec<MeasurementResult>>, String> {
        if ancilla.index() >= self.num_qubits {
            return Err("Syndrome ancilla is out of range".into());
        }
        for check in checks {
            self.check_observable(check)?;
        }
        for correction in corrections {
            correction
                .validate_width(self.num_qubits)
                .map_err(|e| e.to_string())?;
        }
        if checks
            .iter()
            .chain(corrections)
            .any(|p| p.get(ancilla.index()) != Pauli::I)
        {
            return Err("Syndrome ancilla overlaps a check or correction".into());
        }
        if !self.ancilla_is_zero(ancilla.index()) {
            return Err("Syndrome ancilla must start in |0⟩".into());
        }
        let mut frame = self.empty_frame();
        let mut log = Vec::with_capacity(corrections.len());
        for correction in corrections {
            log.push(self.syndrome_round(&mut frame, ancilla, checks, correction));
        }
        self.flush_frame(&mut frame);
        Ok(log)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CliffordGateable;

    #[test]
    fn pending_reset_and_data_correction_survive_between_rounds() {
        let [q, a] = [QubitId(0), QubitId(1)];
        let mut sim = DenseStab::with_seed(2, 42);
        sim.x(&[q]);
        let mut frame = sim.empty_frame();
        let checks = [PauliString::z(0)];
        let id = PauliString::identity();
        let first = sim.syndrome_round(&mut frame, a, &checks, &id);
        assert!(first[0].is_deterministic && first[0].outcome);
        // Raw ancilla is still one. The pending reset makes it logically zero.
        assert!(sim.clone().mz(&[a])[0].outcome);
        let second = sim.syndrome_round(&mut frame, a, &checks, &id);
        assert!(second[0].is_deterministic && second[0].outcome);
        let third = sim.syndrome_round(&mut frame, a, &checks, &PauliString::x(0));
        assert!(third[0].is_deterministic && !third[0].outcome);
        // Both qubits need the frame at this point.
        assert!(
            sim.clone()
                .mz(&[q, a])
                .iter()
                .all(|b| b.is_deterministic && b.outcome)
        );
        sim.flush_frame(&mut frame);
        assert!(
            sim.mz(&[q, a])
                .iter()
                .all(|b| b.is_deterministic && !b.outcome)
        );
    }
}
