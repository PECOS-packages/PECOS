// Copyright 2024 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
// in compliance with the License.You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under
// the License.

use crate::CliffordGateable;
use pecos_core::{Angle64, QubitId};
use smallvec::SmallVec;

/// Stack-allocated qubit buffer for small batches (up to 8 qubits).
type QubitBuf = SmallVec<[QubitId; 8]>;

/// A trait for implementing arbitrary rotation gates on a quantum system.
///
/// This trait extends [`CliffordGateable`] and provides methods for applying
/// single-qubit and two-qubit rotations and `CH`, `CS`, `CSdg`, `CCX` and `CCZ` composites.
///
/// # Slice-based API
/// Methods take slices of qubits, pairs or triples, allowing single and batch operations:
///
/// - Single-qubit gates: `sim.rx(theta, &[QubitId(0)])` or batch: `sim.rx(theta, &[q0, q1, q2])`
/// - Two-qubit gates: `sim.rzz(theta, &[(q0, q1)])` or batch: `sim.rzz(theta, &[(q0, q1), (q2, q3)])`
///
/// # Note
/// Most of the methods in this trait have default implementations. However, the
/// following methods are the minimum methods that must be implemented to utilize the trait:
/// - `rx`: Rotation around the X-axis.
/// - `rz`: Rotation around the Z-axis.
/// - `rzz`: Two-qubit rotation around the ZZ-axis.
///
/// # Batched-target precondition
///
/// Like [`CliffordGateable`], these methods do not check that a batch is free
/// of repeated qubits: a batch must not repeat a qubit, including across all
/// pairs or triples of a batch.
/// The result of a batch that breaks this rule is not defined. Callers that
/// need the check can use [`try_apply_any_gate`](crate::try_apply_any_gate), which
/// validates the command and checks simulator capacity before dispatch.
pub trait ArbitraryRotationGateable: CliffordGateable {
    /// Applies controlled-H to each (control, target) pair:
    /// CH = |0><0| tensor I + |1><1| tensor H.
    ///
    /// Exact, including global phase, when this simulator's primitive gates
    /// and `apply_global_phase` are exact; otherwise exact up to a global phase.
    ///
    /// # Parameters
    /// - `pairs`: Operands in control, target order.
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    /// # Panics
    /// Panics before applying gates if an element repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn ch(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "CH");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        for &(a, b) in pairs {
            self.ry(Angle64::from_turn_ratio(1, 8), &[b]);
            self.cx(&[(a, b)]);
            // Angle64 stores [0, 2pi). Exactness requires ry to interpret this
            // angle as signed (to_radians_signed); halving unsigned 7pi/4
            // instead produces -CH, differing by a global phase.
            self.ry(-Angle64::from_turn_ratio(1, 8), &[b]);
        }
        self
    }

    /// Applies controlled-S to each (control, target) pair: CS = diag(1, 1, 1, i)
    /// in the basis |control, target>.
    ///
    /// Exact, including global phase, when this simulator's primitive gates
    /// and `apply_global_phase` are exact; otherwise exact up to a global phase.
    ///
    /// # Parameters
    /// - `pairs`: Operands in control, target order.
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    /// # Panics
    /// Panics before applying gates if an element repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn cs(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "CS");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        for &(a, b) in pairs {
            self.t(&[a, b]);
            self.cx(&[(a, b)]);
            self.tdg(&[b]);
            self.cx(&[(a, b)]);
        }
        self
    }

    /// Applies controlled-S-dagger to each (control, target) pair:
    /// `CSdg` = diag(1, 1, 1, -i) in the basis |control, target>.
    ///
    /// Exact, including global phase, when this simulator's primitive gates
    /// and `apply_global_phase` are exact; otherwise exact up to a global phase.
    ///
    /// # Parameters
    /// - `pairs`: Operands in control, target order.
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    /// # Panics
    /// Panics before applying gates if an element repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn csdg(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "CSDG");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        for &(a, b) in pairs {
            self.tdg(&[a, b]);
            self.cx(&[(a, b)]);
            self.t(&[b]);
            self.cx(&[(a, b)]);
        }
        self
    }

    /// Applies Toffoli to each (control, control, target) triple: CCX flips the
    /// target when both controls are 1.
    ///
    /// Exact, including global phase, when this simulator's primitive gates
    /// and `apply_global_phase` are exact; otherwise exact up to a global phase.
    ///
    /// # Parameters
    /// - `triples`: Operands in control, control, target order.
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    /// # Panics
    /// Panics before applying gates if an element repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn ccx(&mut self, triples: &[(QubitId, QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_triples(triples, "CCX");
        for &(a, b, c) in triples {
            self.validate_qubits(&[a, b, c]);
        }
        for &(c0, c1, target) in triples {
            self.h(&[target]);
            self.cx(&[(c1, target)]);
            self.tdg(&[target]);
            self.cx(&[(c0, target)]);
            self.t(&[target]);
            self.cx(&[(c1, target)]);
            self.tdg(&[target]);
            self.cx(&[(c0, target)]);
            self.t(&[c1]);
            self.t(&[target]);
            self.cx(&[(c0, c1)]);
            self.h(&[target]);
            self.t(&[c0]);
            self.tdg(&[c1]);
            self.cx(&[(c0, c1)]);
        }
        self
    }

    /// Applies controlled-controlled-Z to each (control, control, target)
    /// triple: CCZ = diag(1, ..., 1, -1).
    ///
    /// Exact, including global phase, when this simulator's primitive gates
    /// and `apply_global_phase` are exact; otherwise exact up to a global phase.
    ///
    /// # Parameters
    /// - `triples`: Operands in control, control, target order.
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    /// # Panics
    /// Panics before applying gates if an element repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn ccz(&mut self, triples: &[(QubitId, QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_triples(triples, "CCZ");
        for &(a, b, c) in triples {
            self.validate_qubits(&[a, b, c]);
        }
        for &(c0, c1, target) in triples {
            self.h(&[target]);
            self.ccx(&[(c0, c1, target)]);
            self.h(&[target]);
        }
        self
    }

    /// Applies a rotation around the X-axis by an angle `theta`.
    ///
    /// Gate RX(theta) = exp(-i theta X/2) = cos(theta/2) I - i*sin(theta/2) X
    ///
    /// RX(theta) = [[cos(theta/2), -i*sin(theta/2)],
    ///              [-i*sin(theta/2), cos(theta/2)]]
    ///
    /// # Parameters
    /// - `theta`: The rotation angle.
    /// - `qubits`: The target qubit indices.
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    fn rx(&mut self, theta: Angle64, qubits: &[QubitId]) -> &mut Self;

    /// Applies a rotation around the Y-axis by an angle `theta`.
    ///
    /// Gate RY(theta) = exp(-i theta Y/2) = cos(theta/2) I - i*sin(theta/2) Y
    ///
    /// RY(theta) = [[cos(theta/2), -sin(theta/2)],
    ///              [sin(theta/2), cos(theta/2)]]
    ///
    /// By default, this is implemented in terms of `szdg`, `rx`, and `sz` gates:
    /// RY(theta) = S * RX(theta) * S^dagger
    ///
    /// # Parameters
    /// - `theta`: The rotation angle.
    /// - `qubits`: The target qubit indices.
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn ry(&mut self, theta: Angle64, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.szdg(qubits).rx(theta, qubits).sz(qubits)
    }

    /// Applies a rotation around the Z-axis by an angle `theta`.
    ///
    /// Gate RZ(theta) = exp(-i theta Z/2) = cos(theta/2) I - i*sin(theta/2) Z
    ///
    /// RZ(theta) = [[cos(theta/2)-i*sin(theta/2), 0],
    ///              [0, cos(theta/2)+i*sin(theta/2)]]
    ///
    /// This is the symmetric rotation convention. The phase gate
    /// `P(theta) = U(0, 0, theta) = diag(1, exp(i*theta))` is related by
    /// `RZ(theta) = exp(-i*theta/2) P(theta)`; the scalar is significant to
    /// amplitude-carrying representations.
    ///
    /// # Parameters
    /// - `theta`: The rotation angle.
    /// - `qubits`: The target qubit indices.
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    fn rz(&mut self, theta: Angle64, qubits: &[QubitId]) -> &mut Self;

    /// Applies a general single-qubit unitary U(theta, phi, lambda) gate.
    ///
    /// `U1_3` = [[cos(theta/2), -e^(i*lambda)sin(theta/2)],
    ///           [e^(i*phi)sin(theta/2), e^(i(lambda+phi))cos(theta/2)]]
    ///
    /// Its exact relationship to the symmetric rotation family is
    /// `U(theta, phi, lambda) = exp(i*(phi+lambda)/2) * RZ(phi) * RY(theta) * RZ(lambda)`.
    /// The default decomposition carries that scalar through
    /// [`Self::apply_global_phase`].
    ///
    /// # Parameters
    /// - `theta`: The rotation angle around the Y-axis.
    /// - `phi`: The first Z-axis rotation angle.
    /// - `lambda`: The second Z-axis rotation angle.
    /// - `qubits`: The target qubit indices.
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn u(
        &mut self,
        theta: Angle64,
        phi: Angle64,
        lambda: Angle64,
        qubits: &[QubitId],
    ) -> &mut Self {
        self.validate_qubits(qubits);
        // Use the signed principal values independently. Adding the fixed-point
        // angles before halving can wrap at 2*pi and lose a compensating pi.
        let phase = lambda.signed_half() + phi.signed_half();
        self.rz(lambda, qubits)
            .ry(theta, qubits)
            .rz(phi, qubits)
            .apply_global_phase(phase, qubits)
    }

    /// Rotate by theta about P(phi) tensor P(phi), where P(phi) = cos(phi) X + sin(phi) Y.
    ///
    /// RXYXY2Q = (Rz(phi) tensor Rz(phi)) Rxx(theta) (Rz(-phi) tensor Rz(-phi)).
    /// At phi = pi, the principal-value convention gives both inverse Z
    /// rotations the same sign. Each ion contributes a minus sign, so the
    /// two-qubit global phase still cancels.
    ///
    /// # Panics
    /// Panics before applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn rxyxy2q(&mut self, theta: Angle64, phi: Angle64, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "RXYXY2Q");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        // These basis changes implement one RXYXY2Q gate inside the simulator.
        // Noise models still see a single two-qubit gate.
        for &(q0, q1) in pairs {
            self.rz(-phi, &[q0, q1]);
            self.rxx(theta, &[(q0, q1)]);
            self.rz(phi, &[q0, q1]);
        }
        self
    }

    /// Applies an X-Y plane rotation gate with a specified angle and axis.
    ///
    /// `RXY1Q(theta, phi) = exp(-i*theta*(cos(phi) X + sin(phi) Y)/2)`, with matrix
    /// `[[cos(theta/2), -i*exp(-i*phi)*sin(theta/2)],
    ///   [-i*exp(i*phi)*sin(theta/2), cos(theta/2)]]`.
    ///
    /// The default uses `z = pi/2 - phi` and the decomposition
    /// `RZ(z)`, `RY(theta)`, `RZ(-z)`. The two Z rotations cancel exactly
    /// unless the stored `z` is [`Angle64::HALF_TURN`]: then `-z` is also
    /// stored as `pi`, leaving a scalar `-1` per target qubit. That residue is
    /// delivered through [`Self::apply_global_phase`].
    ///
    /// # Parameters
    /// - `theta`: The rotation angle.
    /// - `phi`: The axis angle.
    /// - `qubits`: The target qubit indices.
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn rxy1q(&mut self, theta: Angle64, phi: Angle64, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        let z = -phi + Angle64::QUARTER_TURN;
        self.rz(z, qubits).ry(theta, qubits).rz(-z, qubits);
        if z == Angle64::HALF_TURN {
            self.apply_global_phase(Angle64::HALF_TURN, qubits)
        } else {
            self
        }
    }

    /// Applies the conventional T gate, `diag(1, exp(i*pi/4))`.
    ///
    /// This differs from `RZ(pi/4)` by the global phase `exp(i*pi/8)`.
    ///
    /// # Parameters
    /// - `qubits`: The target qubit indices.
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn t(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.rz(Angle64::QUARTER_TURN / 2u64, qubits)
            .apply_global_phase(Angle64::QUARTER_TURN / 4u64, qubits)
    }

    /// Applies the conventional T-dagger gate, `diag(1, exp(-i*pi/4))`.
    ///
    /// This differs from `RZ(-pi/4)` by the global phase `exp(-i*pi/8)`.
    ///
    /// # Parameters
    /// - `qubits`: The target qubit indices.
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn tdg(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.rz(-(Angle64::QUARTER_TURN / 2u64), qubits)
            .apply_global_phase(-(Angle64::QUARTER_TURN / 4u64), qubits)
    }

    /// Applies a two-qubit XX rotation gate.
    ///
    /// Apply RXX(theta) = exp(-i theta XX/2) gate
    ///
    /// By default, this is implemented in terms of Hadamard (`h`) and ZZ rotation (`rzz`) gates.
    ///
    /// # Parameters
    /// - `theta`: The rotation angle.
    /// - `pairs`: Pairs of qubit indices: `[(q0, q1), (q2, q3), ...]`
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    /// # Panics
    /// The default implementation panics if both operands name the same qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn rxx(&mut self, theta: Angle64, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "RXX");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        let q1s: QubitBuf = pairs.iter().map(|&(q1, _)| q1).collect();
        let q2s: QubitBuf = pairs.iter().map(|&(_, q2)| q2).collect();
        self.h(&q1s).h(&q2s).rzz(theta, pairs).h(&q1s).h(&q2s)
    }

    /// Apply RYY(theta) = exp(-i theta YY/2) gate, which implements evolution under the YY coupling
    /// between two qubits.
    ///
    /// The YY coupling generates entanglement between qubits through the Y tensor Y interaction.
    /// For example, RYY(pi/2) transforms basis states as follows:
    /// - |00> -> (|00> - i|11>)/sqrt(2)
    /// - |11> -> (|11> - i|00>)/sqrt(2)
    /// - |01> -> (|01> + i|10>)/sqrt(2)
    /// - |10> -> (|10> + i|01>)/sqrt(2)
    ///
    /// By default, this is implemented in terms of SX and ZZ rotation (`rzz`) gates.
    ///
    /// # Parameters
    /// - `theta`: The rotation angle.
    /// - `pairs`: Pairs of qubit indices: `[(q0, q1), (q2, q3), ...]`
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    /// # Panics
    /// The default implementation panics if both operands name the same qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn ryy(&mut self, theta: Angle64, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "RYY");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        let q1s: QubitBuf = pairs.iter().map(|&(q1, _)| q1).collect();
        let q2s: QubitBuf = pairs.iter().map(|&(_, q2)| q2).collect();
        self.sx(&q1s)
            .sx(&q2s)
            .rzz(theta, pairs)
            .sxdg(&q1s)
            .sxdg(&q2s)
    }

    /// Apply RZZ(theta) = exp(-i theta ZZ/2) gate, implementing evolution under the ZZ coupling
    /// between two qubits.
    ///
    /// The ZZ coupling represents a phase interaction between qubits that is diagonal in the
    /// computational basis. It is a key component in many quantum algorithms and appears naturally
    /// in various physical implementations. The operation adds a theta/2 phase when the qubits have
    /// the same value, and -theta/2 phase when they differ.
    ///
    /// The action on basis states is:
    /// - |00> -> exp(-i*theta/2)|00>
    /// - |11> -> exp(-i*theta/2)|11>
    /// - |01> -> exp(i*theta/2)|01>
    /// - |10> -> exp(i*theta/2)|10>
    ///
    /// The matrix:
    /// ```text
    /// RZZ(theta) = [[e^(-i*theta/2),     0,          0,          0        ],
    ///               [0,          e^(i*theta/2),      0,          0        ],
    ///               [0,             0,       e^(i*theta/2),      0        ],
    ///               [0,             0,          0,       e^(-i*theta/2)   ]]
    /// ```
    ///
    /// # Parameters
    /// - `theta`: The rotation angle.
    /// - `pairs`: Pairs of qubit indices: `[(q0, q1), (q2, q3), ...]`
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    /// # Panics
    /// Pairs must name two distinct qubits. The simulators in this crate panic before
    /// applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    fn rzz(&mut self, theta: Angle64, pairs: &[(QubitId, QubitId)]) -> &mut Self;

    /// Applies a composite rotation gate using RXX, RYY, and RZZ gates.
    ///
    /// # Parameters
    /// - `theta`: The rotation angle for the RXX gate.
    /// - `phi`: The rotation angle for the RYY gate.
    /// - `lambda`: The rotation angle for the RZZ gate.
    /// - `pairs`: Pairs of qubit indices: `[(q0, q1), (q2, q3), ...]`
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    ///
    /// # Panics
    /// Panics before applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn rxxryyrzz(
        &mut self,
        theta: Angle64,
        phi: Angle64,
        lambda: Angle64,
        pairs: &[(QubitId, QubitId)],
    ) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "RXXRYYRZZ");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        self.rxx(theta, pairs).ryy(phi, pairs).rzz(lambda, pairs)
    }

    /// Applies a general 2-qubit unitary via KAK decomposition:
    /// U = (U3(before[0]) x U3(before[1])) * RXXRYYRZZ(interaction) * (U3(after[0]) x U3(after[1]))
    ///
    /// # Parameters
    /// - `before`: U3(theta, phi, lambda) parameters for each qubit, applied after the interaction
    /// - `interaction`: [alpha, beta, gamma] for RXXRYYRZZ
    /// - `after`: U3(theta, phi, lambda) parameters for each qubit, applied before the interaction
    /// - `pairs`: Pairs of qubit indices: `[(q0, q1), (q2, q3), ...]`
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    /// # Panics
    /// Panics before applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn u2q(
        &mut self,
        before: [[Angle64; 3]; 2],
        interaction: [Angle64; 3],
        after: [[Angle64; 3]; 2],
        pairs: &[(QubitId, QubitId)],
    ) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "U2Q");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }

        for &(q0, q1) in pairs {
            let q0s = &[q0];
            let q1s = &[q1];
            // Apply after (right-most) single-qubit gates first
            self.u(after[0][0], after[0][1], after[0][2], q0s);
            self.u(after[1][0], after[1][1], after[1][2], q1s);
            // Interaction
            self.rxxryyrzz(interaction[0], interaction[1], interaction[2], &[(q0, q1)]);
            // Apply before (left-most) single-qubit gates last
            self.u(before[0][0], before[0][1], before[0][2], q0s);
            self.u(before[1][0], before[1][1], before[1][2], q1s);
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MeasurementResult, QuantumSimulator};

    #[derive(Default)]
    struct RecordingSimulator {
        rz_calls: Vec<(Angle64, Vec<QubitId>)>,
        global_phase_calls: Vec<(Angle64, Vec<QubitId>)>,
    }

    impl QuantumSimulator for RecordingSimulator {
        fn reset(&mut self) -> &mut Self {
            self
        }

        fn num_qubits(&self) -> usize {
            3
        }
    }

    impl CliffordGateable for RecordingSimulator {
        fn apply_global_phase(&mut self, phase: Angle64, qubits: &[QubitId]) -> &mut Self {
            self.global_phase_calls.push((phase, qubits.to_vec()));
            self
        }

        fn sz(&mut self, _qubits: &[QubitId]) -> &mut Self {
            self
        }

        fn h(&mut self, _qubits: &[QubitId]) -> &mut Self {
            self
        }

        fn cx(&mut self, _pairs: &[(QubitId, QubitId)]) -> &mut Self {
            self
        }

        fn mz(&mut self, qubits: &[QubitId]) -> Vec<MeasurementResult> {
            qubits
                .iter()
                .map(|_| MeasurementResult {
                    outcome: false,
                    is_deterministic: true,
                })
                .collect()
        }
    }

    impl ArbitraryRotationGateable for RecordingSimulator {
        fn rx(&mut self, _theta: Angle64, _qubits: &[QubitId]) -> &mut Self {
            self
        }

        fn rz(&mut self, theta: Angle64, qubits: &[QubitId]) -> &mut Self {
            self.rz_calls.push((theta, qubits.to_vec()));
            self
        }

        fn rzz(&mut self, _theta: Angle64, _pairs: &[(QubitId, QubitId)]) -> &mut Self {
            self
        }
    }

    #[test]
    fn default_t_and_tdg_each_emit_one_rz_call() {
        let targets = [QubitId(0), QubitId(2)];
        let mut recorder = RecordingSimulator::default();

        recorder.t(&targets);
        assert_eq!(
            recorder.rz_calls,
            vec![(Angle64::QUARTER_TURN / 2u64, targets.to_vec())]
        );

        recorder.rz_calls.clear();
        recorder.tdg(&targets);
        assert_eq!(
            recorder.rz_calls,
            vec![(-(Angle64::QUARTER_TURN / 2u64), targets.to_vec())]
        );
    }

    fn assert_default_u_phase_gate(
        lambda: Angle64,
        expected_half_phase: Angle64,
        expected_diagonal: num_complex::Complex32,
    ) {
        use crate::StateVecSoA32;
        use num_complex::Complex32;

        let target = [QubitId(0)];
        let mut sim = StateVecSoA32::new(1);
        sim.u(Angle64::ZERO, Angle64::ZERO, lambda, &target);
        let zero_column = [sim.get_amplitude(0), sim.get_amplitude(1)];
        assert!((zero_column[0] - Complex32::new(1.0, 0.0)).norm() < 2e-6);
        assert!(zero_column[1].norm() < 2e-6);

        sim.reset().x(&target);
        sim.u(Angle64::ZERO, Angle64::ZERO, lambda, &target);
        let one_column = [sim.get_amplitude(0), sim.get_amplitude(1)];
        assert!(one_column[0].norm() < 2e-6);
        assert!((one_column[1] - expected_diagonal).norm() < 2e-6);

        // Even the zero-angle case must route through the scalar hook. This is
        // the mutation witness distinguishing the exact default decomposition
        // from the old phase-inexact three-rotation implementation.
        let mut recorder = RecordingSimulator::default();
        recorder.u(Angle64::ZERO, Angle64::ZERO, lambda, &target);
        assert_eq!(recorder.global_phase_calls.len(), 1);
        let (actual_phase, actual_targets) = &recorder.global_phase_calls[0];
        assert!(actual_phase.abs_diff_eq(
            &expected_half_phase,
            Angle64::try_epsilon_from_radians(1e-14).unwrap()
        ));
        assert_eq!(actual_targets, &target);
    }

    #[test]
    fn default_u_odd_phase_halves_cancel_exactly() {
        let target = [QubitId(0)];
        for fraction in [1, 2, 3, 5, Angle64::HALF_TURN.fraction() - 1] {
            let angle = Angle64::new(fraction);
            let mut recorder = RecordingSimulator::default();
            recorder.u(Angle64::ZERO, angle, -angle, &target);
            assert_eq!(
                recorder.global_phase_calls,
                vec![(Angle64::ZERO, target.to_vec())]
            );
        }
    }

    #[test]
    fn default_u_000_is_exact_identity() {
        assert_default_u_phase_gate(
            Angle64::ZERO,
            Angle64::ZERO,
            num_complex::Complex32::new(1.0, 0.0),
        );
    }

    #[test]
    fn default_u_00_pi_over_4_is_exact_t() {
        assert_default_u_phase_gate(
            Angle64::QUARTER_TURN / 2u64,
            Angle64::QUARTER_TURN / 4u64,
            num_complex::Complex32::new(
                std::f32::consts::FRAC_1_SQRT_2,
                std::f32::consts::FRAC_1_SQRT_2,
            ),
        );
    }

    #[test]
    fn default_u_00_pi_over_2_is_exact_sz() {
        assert_default_u_phase_gate(
            Angle64::QUARTER_TURN,
            Angle64::QUARTER_TURN / 2u64,
            num_complex::Complex32::new(0.0, 1.0),
        );
    }

    #[test]
    fn default_u_00_pi_is_exact_z() {
        assert_default_u_phase_gate(
            Angle64::HALF_TURN,
            Angle64::QUARTER_TURN,
            num_complex::Complex32::new(-1.0, 0.0),
        );
    }

    #[test]
    fn default_u_matches_documented_matrix() {
        use crate::StateVecSoA32;
        use num_complex::Complex64;

        let theta = pecos_core::radians!(0.73);
        let phi = pecos_core::radians!(-0.41);
        let lambda = pecos_core::radians!(1.17);
        let theta_rad = theta.to_radians_signed();
        let phi_rad = phi.to_radians_signed();
        let lambda_rad = lambda.to_radians_signed();
        let c = (theta_rad / 2.0).cos();
        let s = (theta_rad / 2.0).sin();
        let expected_columns = [
            [Complex64::new(c, 0.0), Complex64::from_polar(s, phi_rad)],
            [
                -Complex64::from_polar(s, lambda_rad),
                Complex64::from_polar(c, lambda_rad + phi_rad),
            ],
        ];

        for (basis, expected) in expected_columns.iter().enumerate() {
            let target = [QubitId(0)];
            let mut sim = StateVecSoA32::new(1);
            if basis == 1 {
                sim.x(&target);
            }
            sim.u(theta, phi, lambda, &target);
            for (row, expected_entry) in expected.iter().enumerate() {
                let actual = sim.get_amplitude(row);
                let actual = Complex64::new(f64::from(actual.re), f64::from(actual.im));
                assert!(
                    (actual - expected_entry).norm() < 3e-6,
                    "column={basis}, row={row}: expected {expected_entry}, got {actual}"
                );
            }
        }
    }

    #[test]
    fn default_rxyxy2q_matches_matrix_exactly() {
        use crate::StateVecSoA32;
        use num_complex::Complex64;

        let angles = [
            Angle64::ZERO,
            pecos_core::radians!(0.73),
            pecos_core::radians!(-0.41),
            Angle64::QUARTER_TURN,
            Angle64::HALF_TURN,
            Angle64::THREE_QUARTERS_TURN,
        ];
        for theta in angles {
            for phi in angles {
                let c = (theta.to_radians_signed() / 2.0).cos();
                let s = (theta.to_radians_signed() / 2.0).sin();
                let minus_i_s = Complex64::new(0.0, -s);
                let phase = Complex64::from_polar(1.0, 2.0 * phi.to_radians_signed());
                let zero = Complex64::new(0.0, 0.0);
                let diagonal = Complex64::new(c, 0.0);
                // For RXYXY2Q, phi changes the coupling between |00> and |11>,
                // but leaves the |01> and |10> coupling alone. At phi = pi,
                // the principal-value Z rotations each introduce a minus
                // sign, so the signs from the two qubits should cancel.
                // We compare amplitudes directly so we can check that phase
                // cancellation as well as the relative phases of the entries.
                let columns = [
                    [diagonal, zero, zero, minus_i_s * phase],
                    [zero, diagonal, minus_i_s, zero],
                    [zero, minus_i_s, diagonal, zero],
                    [minus_i_s * phase.conj(), zero, zero, diagonal],
                ];
                for (basis, expected) in columns.iter().enumerate() {
                    let mut sim = StateVecSoA32::new(2);
                    for qubit in 0..2 {
                        if basis & (1 << qubit) != 0 {
                            sim.x(&[QubitId(qubit)]);
                        }
                    }
                    sim.rxyxy2q(theta, phi, &[(QubitId(0), QubitId(1))]);
                    for (row, expected_entry) in expected.iter().enumerate() {
                        let actual = sim.get_amplitude(row);
                        let actual = Complex64::new(f64::from(actual.re), f64::from(actual.im));
                        assert!(
                            (actual - expected_entry).norm() < 3e-6,
                            "theta={theta}, phi={phi}, column={basis}, row={row}: expected {expected_entry}, got {actual}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn default_rxyxy2q_batches_match_sequential_pairs() {
        use crate::StateVecSoA32;

        let theta = pecos_core::radians!(0.73);
        let phi = pecos_core::radians!(-0.41);
        // Include disjoint and reversed pairs, as well as an empty batch.
        // Qubit 4 is a spectator in every case. Overlapping pairs are outside
        // the batched-target precondition, so they are not covered.
        let batches: &[&[(QubitId, QubitId)]] =
            &[&[], &[(QubitId(2), QubitId(0)), (QubitId(1), QubitId(3))]];
        for pairs in batches {
            let mut batched = StateVecSoA32::new(5);
            let mut sequential = StateVecSoA32::new(5);
            for sim in [&mut batched, &mut sequential] {
                sim.h(&[QubitId(0), QubitId(3)])
                    .sz(&[QubitId(0)])
                    .x(&[QubitId(2), QubitId(4)])
                    .cx(&[(QubitId(0), QubitId(4))]);
            }
            batched.rxyxy2q(theta, phi, pairs);
            for &pair in *pairs {
                sequential.rxyxy2q(theta, phi, &[pair]);
            }
            for basis in 0..32 {
                assert!(
                    (batched.get_amplitude(basis) - sequential.get_amplitude(basis)).norm() < 3e-6,
                    "pairs={pairs:?}, basis={basis}"
                );
            }
        }
    }

    #[test]
    fn default_rxy1q_matches_documented_matrix_exactly() {
        use crate::StateVecSoA32;
        use num_complex::Complex64;

        let theta = pecos_core::radians!(0.73);
        let phi = pecos_core::radians!(0.31);
        let theta_rad = theta.to_radians_signed();
        let phi_rad = phi.to_radians_signed();
        let c = (theta_rad / 2.0).cos();
        let s = (theta_rad / 2.0).sin();
        let minus_i = Complex64::new(0.0, -1.0);
        let expected_columns = [
            [
                Complex64::new(c, 0.0),
                minus_i * Complex64::from_polar(s, phi_rad),
            ],
            [
                minus_i * Complex64::from_polar(s, -phi_rad),
                Complex64::new(c, 0.0),
            ],
        ];

        for (basis, expected) in expected_columns.iter().enumerate() {
            let target = [QubitId(0)];
            let mut sim = StateVecSoA32::new(1);
            if basis == 1 {
                sim.x(&target);
            }
            sim.rxy1q(theta, phi, &target);
            for (row, expected_entry) in expected.iter().enumerate() {
                let actual = sim.get_amplitude(row);
                let actual = Complex64::new(f64::from(actual.re), f64::from(actual.im));
                assert!(
                    (actual - expected_entry).norm() < 3e-6,
                    "column={basis}, row={row}: expected {expected_entry}, got {actual}"
                );
            }
        }
    }
}
