// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Apply a realized fault history to the ideal syndrome executor.
use super::phase::Kind;
use super::syndrome_faults::{self as kernel, Site, SyndromeEffect, SyndromeFaults};
use super::{Debug, DenseStab, MeasurementResult, Pauli, PauliString, QubitId, Rng, SeedableRng};
use pecos_core::QuarterPhase;

impl SyndromeEffect {
    /// Reduce one fault history to signed syndrome flips and a final data Pauli.
    ///
    /// The schedule is identical to [`DenseStab::extract_syndrome_rounds`].
    /// Supply one row per round and one [`SyndromeFaults`] per check.
    /// The effect is independent of the input state, the measurement
    /// outcomes and any fixed sequence of Pauli corrections.
    ///
    /// # Errors
    ///
    /// Rejects invalid check signs, operands or fault locations, including
    /// a check acting on the ancilla or a row of the wrong length.
    /// Returns an error if the register of `n` Pauli labels cannot be reserved.
    pub fn compile(
        n: usize,
        ancilla: QubitId,
        checks: &[PauliString],
        faults: &[Vec<SyndromeFaults>],
    ) -> Result<Self, String> {
        if ancilla.index() >= n {
            return Err("Syndrome ancilla is out of range".into());
        }
        for check in checks {
            check.validate_width(n).map_err(|e| e.to_string())?;
            if check.get(ancilla.index()) != Pauli::I
                || matches!(check.phase(), QuarterPhase::PlusI | QuarterPhase::MinusI)
            {
                return Err("Syndrome checks must be Hermitian data operators".into());
            }
        }
        let plans = kernel::schedules(checks);
        for row in faults {
            if row.len() != checks.len() {
                return Err("Expected one fault history per check".into());
            }
            for (b, w) in row.iter().zip(&plans) {
                if b.paulis.len() > w.len() + 1 {
                    return Err("Pauli fault is past the closing Hadamard".into());
                }
                for fault in &b.paulis {
                    fault.validate_width(n).map_err(|e| e.to_string())?;
                }
            }
        }
        let mut residual = Vec::new();
        residual
            .try_reserve_exact(n)
            .map_err(|_| format!("Cannot allocate a syndrome register of width {n}"))?;
        Ok(kernel::compile_valid(
            n, ancilla, checks, &plans, faults, residual,
        ))
    }

    /// Pauli to apply to the ideal final state, up to global phase.
    #[must_use]
    pub fn data_error(&self) -> PauliString {
        let axes: Vec<_> = self.residual.iter().copied().map(kernel::axis).collect();
        PauliString::from_paulis(&axes)
    }
}

impl<R: SeedableRng + Rng + Debug + Clone> DenseStab<R> {
    fn apply_residual(&mut self, residual: &[Site]) {
        for (q, &site) in residual.iter().enumerate() {
            match kernel::axis(site) {
                Pauli::X => self.apply_phase(q, q, Kind::X),
                Pauli::Y => self.apply_phase(q, q, Kind::Y),
                Pauli::Z => self.apply_phase(q, q, Kind::Z),
                Pauli::I => {}
            }
        }
    }

    /// Extract repeated syndromes with specified circuit faults.
    ///
    /// One [`SyndromeFaults`] describes each round/check pair. Measurement
    /// errors affect the record only. An imperfect reset can be represented
    /// by an X in the next check's input slot. The last reset is ideal.
    ///
    /// The random stream selects the ideal branches. The returned bits and
    /// final state are those branches with the [`SyndromeEffect`] applied.
    /// This preserves their joint probabilities. A simulator drawing raw
    /// noisy bits directly may choose different branches for the same seed.
    /// Determinism is conditional on the supplied history.
    ///
    /// ```
    /// use pecos_core::{PauliString, QubitId};
    /// use pecos_simulators::{DenseStab, SyndromeFaults};
    ///
    /// let mut sim = DenseStab::new(3);
    /// let zz = PauliString::zs(&[0, 1]);
    /// let rounds = [PauliString::identity(), PauliString::identity()];
    /// let fault = SyndromeFaults { paulis: vec![PauliString::x(0)], readout_flip: true };
    /// let noise = [vec![fault], vec![SyndromeFaults::default()]];
    /// let bits = sim.extract_noisy_syndrome_rounds(QubitId(2), &[zz], &rounds, &noise).unwrap();
    /// assert!(!bits[0][0].outcome); // readout masks the first detection
    /// assert!(bits[1][0].outcome);  // the data error persists
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects invalid inputs to [`SyndromeEffect::compile`] or
    /// [`Self::extract_syndrome_rounds`] and mismatched round counts
    /// before changing the state or consuming randomness.
    pub fn extract_noisy_syndrome_rounds(
        &mut self,
        ancilla: QubitId,
        checks: &[PauliString],
        corrections: &[PauliString],
        faults: &[Vec<SyndromeFaults>],
    ) -> Result<Vec<Vec<MeasurementResult>>, String> {
        if faults.len() != corrections.len() {
            return Err("Expected one fault row per syndrome round".into());
        }
        let effect = SyndromeEffect::compile(self.num_qubits, ancilla, checks, faults)?;
        let mut log = self.extract_syndrome_rounds(ancilla, checks, corrections)?;
        kernel::flip_log(&mut log, &effect.flips);
        self.apply_residual(&effect.residual);
        Ok(log)
    }
}
