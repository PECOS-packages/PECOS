// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file
// except in compliance with the License. You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the
// License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
// express or implied. See the License for the specific language governing permissions and
// limitations under the License.

//! Count fresh ancillas needed by a sequence of Mast operations.

use super::{Mast, clifford_rz, merge_pending_rz};
use crate::{ArbitraryRotationGateable, CliffordGateable, MeasurementResult, QuantumSimulator};
use pecos_core::{Angle64, QubitId};

/// A snapshot of Mast's rotation buffer for predicting injection costs.
/// Measurements return placeholders. Only use this for sequences whose
/// injection cost is independent of measurement outcomes.
///
/// A replay must not include [`QuantumSimulator::reset`]. It restores Mast's full
/// capacity, invalidating comparisons with the snapshot's remaining injections.
pub struct MastInjectionCounter {
    num_data_qubits: usize,
    merge_rz: bool,
    pending_rz: Vec<Option<Angle64>>,
    injections: usize,
}

impl Mast {
    /// Start counting additional injections from the current pending rotations.
    /// Replay the proposed gates on this counter and compare
    /// [`MastInjectionCounter::injections`] with [`Self::remaining_injections`].
    /// Do not replay [`QuantumSimulator::reset`]. The comparison uses the
    /// remaining capacity at snapshot time. Take a fresh snapshot after reset.
    #[must_use]
    pub fn injection_counter(&self) -> MastInjectionCounter {
        MastInjectionCounter {
            num_data_qubits: self.num_data_qubits,
            merge_rz: self.merge_rz,
            // Mast ignores even live pending slots while merging is disabled.
            pending_rz: if self.merge_rz {
                self.pending_rz.clone()
            } else {
                Vec::new()
            },
            injections: 0,
        }
    }
}

impl MastInjectionCounter {
    /// Number of injections since the snapshot or the last reset.
    #[must_use]
    pub fn injections(&self) -> usize {
        self.injections
    }

    /// Whether the snapshot defers and merges non-Clifford RZ rotations.
    #[must_use]
    pub fn merge_rz(&self) -> bool {
        self.merge_rz
    }

    fn flush_pending_rz(&mut self, q: usize) {
        if self.merge_rz
            && let Some(theta) = self.pending_rz[q].take()
            && clifford_rz(theta).is_none()
        {
            self.injections += 1;
        }
    }

    /// Count and clear pending rotations as [`Mast::flush`] would.
    pub fn flush(&mut self) {
        if self.merge_rz {
            for q in 0..self.pending_rz.len() {
                self.flush_pending_rz(q);
            }
        }
    }
}

impl QuantumSimulator for MastInjectionCounter {
    fn reset(&mut self) -> &mut Self {
        self.pending_rz.fill(None);
        self.injections = 0;
        self
    }

    fn num_qubits(&self) -> usize {
        self.num_data_qubits
    }
}

impl CliffordGateable for MastInjectionCounter {
    fn supports_measurement_feedback(&self) -> bool {
        false
    }

    fn validate_qubits(&self, qubits: &[QubitId]) {
        crate::qubit_validation::check_qubits(qubits, self.num_qubits(), "MastInjectionCounter");
    }

    fn sz(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self
    }

    fn h(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        for q in qubits {
            self.flush_pending_rz(q.index());
        }
        self
    }

    fn cx(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_operand_pairs(self, pairs, "CX");
        for (control, target) in pairs {
            self.flush_pending_rz(control.index());
            self.flush_pending_rz(target.index());
        }
        self
    }

    fn cz(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_operand_pairs(self, pairs, "CZ");
        self
    }

    fn mz(&mut self, qubits: &[QubitId]) -> Vec<MeasurementResult> {
        self.validate_qubits(qubits);
        // PZ, PX and Selene reset conditionally apply X only to the just-flushed
        // qubit. Neither outcome can change the injection cost of that branch.
        qubits
            .iter()
            .map(|q| {
                self.flush_pending_rz(q.index());
                MeasurementResult {
                    outcome: false,
                    is_deterministic: false,
                }
            })
            .collect()
    }
}

impl ArbitraryRotationGateable for MastInjectionCounter {
    fn rx(&mut self, theta: Angle64, qubits: &[QubitId]) -> &mut Self {
        self.h(qubits).rz(theta, qubits).h(qubits)
    }

    fn rz(&mut self, theta: Angle64, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        if self.merge_rz {
            for q in qubits {
                // Only Clifford rotations are applied immediately when merging.
                merge_pending_rz(&mut self.pending_rz[q.index()], theta);
            }
        } else if clifford_rz(theta).is_none() {
            self.injections += qubits.len();
        }
        self
    }

    fn u(
        &mut self,
        _theta: Angle64,
        _phi: Angle64,
        _lambda: Angle64,
        qubits: &[QubitId],
    ) -> &mut Self {
        self.validate_qubits(qubits);
        // U decomposes even the pending rotation without an injection.
        if self.merge_rz {
            for q in qubits {
                self.pending_rz[q.index()] = None;
            }
        }
        self
    }

    fn rzz(&mut self, theta: Angle64, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_operand_pairs(self, pairs, "RZZ");
        for &(q0, q1) in pairs {
            self.cx(&[(q0, q1)]).rz(theta, &[q1]).cx(&[(q0, q1)]);
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn starting_state(merge: bool, pending: usize, deferred: bool) -> Mast {
        let mut mast = Mast::with_seed(2, 16, 42);
        if deferred {
            mast.t(&[QubitId(1)]);
            assert!(!mast.deferred.is_empty());
        }
        // Set the buffer before selecting the mode so even switching merging
        // off with live pending rotations is covered.
        mast = mast.with_merge_rz(true);
        mast.t(&[QubitId(0), QubitId(1)][..pending]);
        mast.with_merge_rz(merge)
    }

    #[test]
    fn counter_matches_mast_for_every_boundary_gate() {
        let q = &[QubitId(0)];
        let pair = &[(QubitId(0), QubitId(1))];
        for merge in [false, true] {
            for pending in 0..=2 {
                for deferred in [false, true] {
                    macro_rules! check {
                        ($($gate:tt)+) => {{
                            let mut mast = starting_state(merge, pending, deferred);
                            let mut counter = mast.injection_counter();
                            let before = mast.num_ancillas_used();
                            counter.$($gate)+;
                            mast.$($gate)+;
                            let context = format!("{} merge={merge} pending={pending} deferred={deferred}", stringify!($($gate)+));
                            assert_eq!(counter.injections(), mast.num_ancillas_used() - before, "{context}");
                            if merge {
                                assert_eq!(counter.pending_rz, mast.pending_rz, "{context}");
                            } else {
                                assert!(counter.pending_rz.is_empty(), "{context}");
                            }
                        }};
                    }
                    check!(identity(q));
                    check!(x(q));
                    check!(y(q));
                    check!(z(q));
                    check!(h(q));
                    check!(f(q));
                    check!(fdg(q));
                    check!(sx(q));
                    check!(sxdg(q));
                    check!(sy(q));
                    check!(sydg(q));
                    check!(sz(q));
                    check!(szdg(q));
                    check!(t(q));
                    check!(tdg(q));
                    check!(mz(q));
                    // The binding prepares +X by preparing zero then applying H.
                    check!(pz(q));
                    check!(pz(q).h(q));
                    check!(cx(pair));
                    check!(cy(pair));
                    check!(cz(pair));
                    check!(sxx(pair));
                    check!(sxxdg(pair));
                    check!(syy(pair));
                    check!(syydg(pair));
                    check!(szz(pair));
                    check!(szzdg(pair));
                    check!(swap(pair));
                    check!(flush());
                    for angle in [
                        Angle64::ZERO,
                        Angle64::QUARTER_TURN,
                        Angle64::HALF_TURN,
                        Angle64::THREE_QUARTERS_TURN,
                        pecos_core::radians!(0.37),
                        Angle64::QUARTER_TURN / 2u64, // T + T = S
                    ] {
                        check!(rx(angle, q));
                        check!(ry(angle, q));
                        check!(rz(angle, q));
                        check!(rzz(angle, pair));
                        check!(u(angle, angle, angle, q));
                        for phi in [angle, -angle, Angle64::ZERO] {
                            check!(rxyxy2q(angle, phi, pair));
                            check!(rz(-phi, q).rx(angle, q).rz(phi, q));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn counter_matches_mast_when_mpz_corrects_outcome_one() {
        let q = &[QubitId(0)];
        for merge in [false, true] {
            let mut saw_one = false;
            for seed in 0..64 {
                let mut mast = Mast::with_seed(1, 4, seed).with_merge_rz(merge);
                mast.h(q).t(q);
                let before = mast.num_ancillas_used();
                let mut counter = mast.injection_counter();
                let predicted = counter.mpz(q);
                let measured = mast.mpz(q);
                assert!(!predicted[0].outcome);
                assert_eq!(counter.injections(), mast.num_ancillas_used() - before);
                if merge {
                    assert_eq!(counter.pending_rz, mast.pending_rz);
                }
                if measured[0].outcome {
                    saw_one = true;
                    assert!(!mast.mz(q)[0].outcome);
                    break;
                }
            }
            assert!(
                saw_one,
                "mpz never applied its X correction with merge={merge}"
            );
        }
    }

    #[test]
    fn counter_reset_clears_injections_and_pending_rotations() {
        let q = &[QubitId(0)];
        let mast = Mast::with_seed(1, 4, 42).with_merge_rz(true);
        let mut counter = mast.injection_counter();
        counter.t(q).h(q).t(q);
        assert_eq!(counter.injections(), 1);
        assert!(counter.pending_rz[0].is_some());

        counter.reset();
        assert_eq!(counter.injections(), 0);
        assert!(counter.pending_rz.iter().all(Option::is_none));
        counter.t(q);
        assert_eq!(counter.injections(), 0);
        counter.flush();
        assert_eq!(counter.injections(), 1);
    }

    #[test]
    fn counter_tracks_cumulative_injections() {
        let a = &[QubitId(0)];
        let b = &[QubitId(1)];
        let pair = &[(a[0], b[0])];
        let theta = pecos_core::radians!(0.37);
        for merge in [false, true] {
            let mut mast = Mast::with_seed(2, 24, 42).with_merge_rz(merge);
            let mut counter = mast.injection_counter();
            assert_eq!(counter.num_qubits(), mast.num_qubits());
            macro_rules! step {
                ($($gate:tt)+) => {{
                    counter.$($gate)+;
                    mast.$($gate)+;
                    assert_eq!(counter.injections(), mast.num_ancillas_used(), "{}", stringify!($($gate)+));
                    if merge {
                        assert_eq!(counter.pending_rz, mast.pending_rz);
                    }
                }};
            }
            step!(t(a));
            step!(sz(a));
            step!(t(b));
            step!(cz(pair));
            step!(tdg(a));
            step!(rx(theta, b));
            step!(rxyxy2q(theta, theta, pair));
            step!(u(theta, theta, theta, a));
            step!(szz(pair));
            step!(t(a));
            step!(mz(&[a[0], b[0]]));
            step!(rz(theta, b));
            step!(flush());
            step!(t(a));
        }
    }

    #[test]
    fn a_rejected_rzz_batch_counts_no_injection() {
        use crate::clifford_test_utils::assert_rejects_qubit;
        for merge in [false, true] {
            let mut counter = Mast::with_seed(4, 4, 42)
                .with_merge_rz(merge)
                .injection_counter();
            assert_rejects_qubit("MastInjectionCounter", "rzz", (4, 4), || {
                let angle = Angle64::QUARTER_TURN / 3u64;
                let pairs = [(QubitId(0), QubitId(1)), (QubitId(2), QubitId(4))];
                counter.rzz(angle, &pairs);
            });
            counter.flush();
            assert_eq!(counter.injections(), 0);
        }
    }
}
