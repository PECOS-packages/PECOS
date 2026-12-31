// Copyright 2026 The PECOS Developers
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

//! Rotation gates restricted to Clifford angles.
//!
//! The [`CliffordRotation`] trait extends [`CliffordGateable`] with rotation
//! methods (`try_rz`, `try_rx`, etc.) that succeed only when the angle is a
//! Clifford angle (0, pi/2, pi, or 3pi/2).
//!
//! A blanket implementation is provided for every [`CliffordGateable`] type,
//! so stabilizer simulators get these methods for free.

use crate::CliffordGateable;
use pecos_core::gate_type::GateType;
use pecos_core::{Angle64, QubitId};

// Check the entire batch before angle admission or any decomposition prefix.
fn validate_pairs<T: CliffordGateable + ?Sized>(
    sim: &T,
    pairs: &[(QubitId, QubitId)],
    gate: &str,
) -> Result<(), String> {
    for &(a, b) in pairs {
        if a == b {
            return Err(format!(
                "{gate} requires distinct qubits; repeated qubit {} appears twice in a pair",
                a.index()
            ));
        }
        sim.validate_qubits(&[a, b]);
    }
    Ok(())
}

/// Pure admission for the rotation subset emitted by scheduled engines.
/// Uses the same fixed-point simplification and snapping policy as `CliffordRotation`.
/// Does not mutate a simulator or consume randomness. Unsupported kinds/arity reject.
#[must_use]
pub fn supports_clifford_rotation(kind: GateType, angles: &[Angle64]) -> bool {
    match (kind, angles) {
        (GateType::RZ | GateType::RX | GateType::RY, &[angle]) => {
            pecos_core::try_simplify_rotation_snapped(kind, angle).is_some()
        }
        (GateType::RZZ | GateType::RXX | GateType::RYY, &[angle]) => {
            simplify_two_qubit_clifford(kind, angle).is_some()
        }
        (GateType::RXY1Q, &[theta, phi]) => pecos_core::try_simplify_rxy1q(theta, phi).is_some(),
        (GateType::RXYXY2Q, &[theta, phi]) => {
            pecos_core::try_simplify_rotation_snapped(GateType::RXX, theta) == Some(GateType::I)
                || (simplify_two_qubit_clifford(GateType::RXX, theta).is_some()
                    && pecos_core::try_simplify_rotation_snapped(GateType::RZ, phi).is_some())
        }
        _ => false,
    }
}

/// Check angles without applying a gate or consuming randomness.
///
/// Unlike [`supports_clifford_rotation`], this includes composite rotations.
///
/// # Errors
/// Returns the same error as [`CliffordRotation`] for non-Clifford angles.
/// Unsupported gate kinds and incorrect angle counts also return an error.
pub fn check_clifford_rotation(kind: GateType, angles: &[Angle64]) -> Result<(), String> {
    let supported = match (kind, angles) {
        (GateType::U, &[theta, phi, lambda]) => simplify_u_clifford([theta, phi, lambda]).is_some(),
        (GateType::RXXRYYRZZ, &[alpha, beta, gamma]) => {
            simplify_rxxryyrzz_clifford([alpha, beta, gamma]).is_some()
        }
        (GateType::U2q, _) => match angles.as_chunks::<3>() {
            (&[b0, b1, interaction, a0, a1], []) => {
                simplify_u2q_clifford([b0, b1], interaction, [a0, a1]).is_some()
            }
            _ => false,
        },
        _ => supports_clifford_rotation(kind, angles),
    };
    if supported {
        Ok(())
    } else {
        Err(rotation_error(kind, angles))
    }
}

fn u2q_error() -> String {
    "U2q is not a Clifford rotation".to_owned()
}

fn rotation_error(kind: GateType, angles: &[Angle64]) -> String {
    match (kind, angles) {
        (
            GateType::RX
            | GateType::RY
            | GateType::RZ
            | GateType::RXX
            | GateType::RYY
            | GateType::RZZ,
            [angle],
        ) => {
            format!("{kind}({angle}) is not a Clifford rotation")
        }
        (GateType::RXY1Q, [theta, phi]) => {
            format!("RXY1Q(theta={theta}, phi={phi}) is not a Clifford rotation")
        }
        (GateType::RXYXY2Q, [theta, phi]) => {
            format!("RXYXY2Q(theta={theta}, phi={phi}) is not a supported Clifford rotation")
        }
        (GateType::U, [theta, phi, lambda]) => {
            format!("U(theta={theta}, phi={phi}, lambda={lambda}) is not a Clifford rotation")
        }
        (GateType::RXXRYYRZZ, [alpha, beta, gamma]) => {
            format!(
                "RXXRYYRZZ(alpha={alpha}, beta={beta}, gamma={gamma}) is not a Clifford rotation"
            )
        }
        (GateType::U2q, _) if angles.len() == kind.angle_arity() => u2q_error(),
        _ => format!(
            "Unsupported Clifford rotation {kind} with {} angles",
            angles.len()
        ),
    }
}

/// Rotation gates that only succeed at Clifford angles.
///
/// This trait sits between [`CliffordGateable`] (no angles at all) and
/// [`ArbitraryRotationGateable`](crate::ArbitraryRotationGateable) (any angle).
/// It lets callers pass rotation angles while getting a clear error when
/// the angle is not a Clifford angle that the stabilizer simulator can handle.
///
/// A blanket implementation is provided for all `CliffordGateable` types.
///
/// # Batched-target precondition
///
/// The `try_*` methods reject non-Clifford angles and a pair that names one
/// qubit twice, but they do not check that a batch is free of repeated qubits.
/// The [`CliffordGateable`] precondition applies: a batch must not repeat a
/// qubit, including across all pairs of a two-qubit batch. Use
/// [`try_apply_gate`](crate::try_apply_gate) to have a [`pecos_core::Gate`] checked
/// before dispatch.
///
/// # Example
/// ```
/// use pecos_simulators::sparse_stab::SparseStab;
/// use pecos_simulators::clifford_rotation::CliffordRotation;
/// use pecos_core::{Angle64, qid};
///
/// let mut sim = SparseStab::new(1);
/// // pi/2 rotation is a Clifford angle -- succeeds
/// assert!(sim.try_rz(Angle64::QUARTER_TURN, &qid(0)).is_ok());
/// // Arbitrary angle -- fails
/// assert!(sim.try_rz(pecos_core::radians!(0.123), &qid(0)).is_err());
/// ```
pub trait CliffordRotation: CliffordGateable {
    /// Try to apply RZ(angle). Succeeds for Clifford angles.
    ///
    /// # Errors
    /// Returns `Err` with a message if the angle is not a recognized Clifford angle.
    fn try_rz(&mut self, angle: Angle64, qubits: &[QubitId]) -> Result<&mut Self, String>;

    /// Try to apply RX(angle). Succeeds for Clifford angles.
    ///
    /// # Errors
    /// Returns `Err` with a message if the angle is not a recognized Clifford angle.
    fn try_rx(&mut self, angle: Angle64, qubits: &[QubitId]) -> Result<&mut Self, String>;

    /// Try to apply RY(angle). Succeeds for Clifford angles.
    ///
    /// # Errors
    /// Returns `Err` with a message if the angle is not a recognized Clifford angle.
    fn try_ry(&mut self, angle: Angle64, qubits: &[QubitId]) -> Result<&mut Self, String>;

    /// Try to apply RZZ(angle). Succeeds for Clifford angles and pi (Z+Z decomposition).
    ///
    /// # Errors
    /// Returns `Err` with a message if the angle is not a recognized Clifford angle.
    /// Returns `Err` before applying any gate if a pair repeats a qubit.
    ///
    /// # Panics
    /// Panics before applying any gate if the backend's bounds hook
    /// (`validate_qubits`) rejects an operand.
    fn try_rzz(
        &mut self,
        angle: Angle64,
        pairs: &[(QubitId, QubitId)],
    ) -> Result<&mut Self, String>;

    /// Try to apply RXX(angle). Succeeds for Clifford angles and pi (X+X decomposition).
    ///
    /// # Errors
    /// Returns `Err` with a message if the angle is not a recognized Clifford angle.
    /// Returns `Err` before applying any gate if a pair repeats a qubit.
    ///
    /// # Panics
    /// Panics before applying any gate if the backend's bounds hook
    /// (`validate_qubits`) rejects an operand.
    fn try_rxx(
        &mut self,
        angle: Angle64,
        pairs: &[(QubitId, QubitId)],
    ) -> Result<&mut Self, String>;

    /// Try to apply RYY(angle). Succeeds for Clifford angles and pi (Y+Y decomposition).
    ///
    /// # Errors
    /// Returns `Err` with a message if the angle is not a recognized Clifford angle.
    /// Returns `Err` before applying any gate if a pair repeats a qubit.
    ///
    /// # Panics
    /// Panics before applying any gate if the backend's bounds hook
    /// (`validate_qubits`) rejects an operand.
    fn try_ryy(
        &mut self,
        angle: Angle64,
        pairs: &[(QubitId, QubitId)],
    ) -> Result<&mut Self, String>;

    /// Apply RXYXY2Q when its Rz/Rxx decomposition consists of Clifford rotations.
    ///
    /// # Errors
    /// Returns an error before changing the state if an angle is unsupported.
    /// Returns `Err` before applying any gate if a pair repeats a qubit.
    ///
    /// # Panics
    /// Panics before applying any gate if the backend's bounds hook
    /// (`validate_qubits`) rejects an operand.
    fn try_rxyxy2q(
        &mut self,
        theta: Angle64,
        phi: Angle64,
        pairs: &[(QubitId, QubitId)],
    ) -> Result<&mut Self, String> {
        validate_pairs(self, pairs, "RXYXY2Q")?;
        // Snap before the zero check so a theta within the Clifford tolerance
        // of zero is the identity for any phi, as `try_rxx` would treat it.
        if pecos_core::try_simplify_rotation_snapped(GateType::RXX, theta) == Some(GateType::I) {
            return Ok(self);
        }
        check_clifford_rotation(GateType::RXYXY2Q, &[theta, phi])?;
        for &(q0, q1) in pairs {
            self.try_rz(-phi, &[q0, q1])?;
            self.try_rxx(theta, &[(q0, q1)])?;
            self.try_rz(phi, &[q0, q1])?;
        }
        Ok(self)
    }

    /// Try to apply RXY1Q(theta, phi). Succeeds when the combination maps to a
    /// named Clifford (identity, X, Y, SX, `SXdg`, SY, `SYdg`).
    ///
    /// # Errors
    /// Returns `Err` with a message if the angle combination is not a recognized Clifford.
    fn try_rxy1q(
        &mut self,
        theta: Angle64,
        phi: Angle64,
        qubits: &[QubitId],
    ) -> Result<&mut Self, String>;

    /// Try to apply U(theta, phi, lambda). Succeeds when the decomposition
    /// `RZ(phi) * RY(theta) * RZ(lambda)` consists entirely of Clifford gates.
    ///
    /// # Errors
    /// Returns `Err` with a message if any component is not a Clifford angle.
    fn try_u(
        &mut self,
        theta: Angle64,
        phi: Angle64,
        lambda: Angle64,
        qubits: &[QubitId],
    ) -> Result<&mut Self, String>;

    /// Try to apply RXXRYYRZZ(alpha, beta, gamma) = RXX(alpha) * RYY(beta) * RZZ(gamma).
    /// Succeeds when each component is a Clifford angle.
    ///
    /// # Errors
    /// Returns `Err` with a message if any component angle is not a Clifford angle.
    /// Returns `Err` before applying any gate if a pair repeats a qubit.
    ///
    /// # Panics
    /// Panics before applying any gate if the backend's bounds hook
    /// (`validate_qubits`) rejects an operand.
    fn try_rxxryyrzz(
        &mut self,
        alpha: Angle64,
        beta: Angle64,
        gamma: Angle64,
        pairs: &[(QubitId, QubitId)],
    ) -> Result<&mut Self, String>;

    /// Try to apply U2q(before, interaction, after). Succeeds when all component
    /// U3 gates and the interaction (RXXRYYRZZ) are Clifford.
    ///
    /// # Errors
    /// Returns `Err` with a message if any component is not a Clifford angle.
    /// Returns `Err` before applying any gate if a pair repeats a qubit.
    ///
    /// # Panics
    /// Panics before applying any gate if the backend's bounds hook
    /// (`validate_qubits`) rejects an operand.
    fn try_u2q(
        &mut self,
        before: [[Angle64; 3]; 2],
        interaction: [Angle64; 3],
        after: [[Angle64; 3]; 2],
        pairs: &[(QubitId, QubitId)],
    ) -> Result<&mut Self, String>;
}

impl<T: CliffordGateable> CliffordRotation for T {
    fn try_rz(&mut self, angle: Angle64, qubits: &[QubitId]) -> Result<&mut Self, String> {
        apply_rotation(self, GateType::RZ, angle, qubits)
    }

    fn try_rx(&mut self, angle: Angle64, qubits: &[QubitId]) -> Result<&mut Self, String> {
        apply_rotation(self, GateType::RX, angle, qubits)
    }

    fn try_ry(&mut self, angle: Angle64, qubits: &[QubitId]) -> Result<&mut Self, String> {
        apply_rotation(self, GateType::RY, angle, qubits)
    }

    fn try_rzz(
        &mut self,
        angle: Angle64,
        pairs: &[(QubitId, QubitId)],
    ) -> Result<&mut Self, String> {
        validate_pairs(self, pairs, "RZZ")?;
        apply_two_qubit_rotation(self, GateType::RZZ, angle, pairs)
    }

    fn try_rxx(
        &mut self,
        angle: Angle64,
        pairs: &[(QubitId, QubitId)],
    ) -> Result<&mut Self, String> {
        validate_pairs(self, pairs, "RXX")?;
        apply_two_qubit_rotation(self, GateType::RXX, angle, pairs)
    }

    fn try_ryy(
        &mut self,
        angle: Angle64,
        pairs: &[(QubitId, QubitId)],
    ) -> Result<&mut Self, String> {
        validate_pairs(self, pairs, "RYY")?;
        apply_two_qubit_rotation(self, GateType::RYY, angle, pairs)
    }

    fn try_rxy1q(
        &mut self,
        theta: Angle64,
        phi: Angle64,
        qubits: &[QubitId],
    ) -> Result<&mut Self, String> {
        match pecos_core::try_simplify_rxy1q(theta, phi) {
            Some(clifford) => {
                dispatch_single_qubit_clifford(self, clifford, qubits)?;
                Ok(self)
            }
            None => Err(rotation_error(GateType::RXY1Q, &[theta, phi])),
        }
    }

    fn try_u(
        &mut self,
        theta: Angle64,
        phi: Angle64,
        lambda: Angle64,
        qubits: &[QubitId],
    ) -> Result<&mut Self, String> {
        let error = || rotation_error(GateType::U, &[theta, phi, lambda]);
        let decomposition = simplify_u_clifford([theta, phi, lambda]).ok_or_else(error)?;

        dispatch_u_decomposition(self, decomposition, qubits).map_err(|_| error())?;
        Ok(self)
    }

    fn try_rxxryyrzz(
        &mut self,
        alpha: Angle64,
        beta: Angle64,
        gamma: Angle64,
        pairs: &[(QubitId, QubitId)],
    ) -> Result<&mut Self, String> {
        validate_pairs(self, pairs, "RXXRYYRZZ")?;
        let error = || rotation_error(GateType::RXXRYYRZZ, &[alpha, beta, gamma]);
        let decomposition = simplify_rxxryyrzz_clifford([alpha, beta, gamma]).ok_or_else(error)?;

        dispatch_rxxryyrzz_decomposition(self, decomposition, pairs).map_err(|_| error())?;
        Ok(self)
    }

    fn try_u2q(
        &mut self,
        before: [[Angle64; 3]; 2],
        interaction: [Angle64; 3],
        after: [[Angle64; 3]; 2],
        pairs: &[(QubitId, QubitId)],
    ) -> Result<&mut Self, String> {
        validate_pairs(self, pairs, "U2Q")?;
        let U2qDecomposition {
            before,
            interaction,
            after,
        } = simplify_u2q_clifford(before, interaction, after).ok_or_else(u2q_error)?;

        // U2q = (U3(before[0]) x U3(before[1])) * RXXRYYRZZ(interaction) * (U3(after[0]) x U3(after[1]))
        // Applied right-to-left: after first, then interaction, then before.
        for &(q0, q1) in pairs {
            dispatch_u_decomposition(self, after[0], &[q0]).map_err(|_| u2q_error())?;
            dispatch_u_decomposition(self, after[1], &[q1]).map_err(|_| u2q_error())?;
            dispatch_rxxryyrzz_decomposition(self, interaction, &[(q0, q1)])
                .map_err(|_| u2q_error())?;
            dispatch_u_decomposition(self, before[0], &[q0]).map_err(|_| u2q_error())?;
            dispatch_u_decomposition(self, before[1], &[q1]).map_err(|_| u2q_error())?;
        }
        Ok(self)
    }
}

struct U2qDecomposition {
    before: [[GateType; 3]; 2],
    interaction: [TwoQubitCliffordDecomposition; 3],
    after: [[GateType; 3]; 2],
}

fn simplify_u2q_clifford(
    before: [[Angle64; 3]; 2],
    interaction: [Angle64; 3],
    after: [[Angle64; 3]; 2],
) -> Option<U2qDecomposition> {
    Some(U2qDecomposition {
        after: [
            simplify_u_clifford(after[0])?,
            simplify_u_clifford(after[1])?,
        ],
        interaction: simplify_rxxryyrzz_clifford(interaction)?,
        before: [
            simplify_u_clifford(before[0])?,
            simplify_u_clifford(before[1])?,
        ],
    })
}

fn simplify_u_clifford(angles: [Angle64; 3]) -> Option<[GateType; 3]> {
    let [theta, phi, lambda] = angles;
    Some([
        pecos_core::try_simplify_rotation_snapped(GateType::RZ, lambda)?,
        pecos_core::try_simplify_rotation_snapped(GateType::RY, theta)?,
        pecos_core::try_simplify_rotation_snapped(GateType::RZ, phi)?,
    ])
}

fn dispatch_u_decomposition<T: CliffordGateable>(
    sim: &mut T,
    decomposition: [GateType; 3],
    qubits: &[QubitId],
) -> Result<(), String> {
    for gate in decomposition {
        dispatch_single_qubit_clifford(sim, gate, qubits)?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum TwoQubitCliffordDecomposition {
    Named(GateType),
    TensorPauli(GateType),
}

fn simplify_two_qubit_clifford(
    gate: GateType,
    angle: Angle64,
) -> Option<TwoQubitCliffordDecomposition> {
    pecos_core::try_simplify_rotation_snapped(gate, angle)
        .map(TwoQubitCliffordDecomposition::Named)
        .or_else(|| {
            pecos_core::half_turn_decomposition_snapped(gate, angle)
                .map(TwoQubitCliffordDecomposition::TensorPauli)
        })
}

fn simplify_rxxryyrzz_clifford(angles: [Angle64; 3]) -> Option<[TwoQubitCliffordDecomposition; 3]> {
    let [alpha, beta, gamma] = angles;
    Some([
        simplify_two_qubit_clifford(GateType::RXX, alpha)?,
        simplify_two_qubit_clifford(GateType::RYY, beta)?,
        simplify_two_qubit_clifford(GateType::RZZ, gamma)?,
    ])
}

fn dispatch_rxxryyrzz_decomposition<T: CliffordGateable>(
    sim: &mut T,
    decomposition: [TwoQubitCliffordDecomposition; 3],
    pairs: &[(QubitId, QubitId)],
) -> Result<(), String> {
    for component in decomposition {
        dispatch_two_qubit_decomposition(sim, component, pairs)?;
    }
    Ok(())
}

fn dispatch_two_qubit_decomposition<T: CliffordGateable>(
    sim: &mut T,
    decomposition: TwoQubitCliffordDecomposition,
    pairs: &[(QubitId, QubitId)],
) -> Result<(), String> {
    match decomposition {
        TwoQubitCliffordDecomposition::Named(clifford) => {
            dispatch_two_qubit_clifford(sim, clifford, pairs)
        }
        TwoQubitCliffordDecomposition::TensorPauli(pauli) => {
            // The public try_* entries reject repeated pairs for the full batch first,
            // including half turns that never dispatch a two-qubit gate.
            for &(q0, q1) in pairs {
                dispatch_single_qubit_clifford(sim, pauli, &[q0])?;
                dispatch_single_qubit_clifford(sim, pauli, &[q1])?;
            }
            Ok(())
        }
    }
}

/// Single-qubit rotation dispatch: simplification to named Clifford.
fn apply_rotation<'a, T: CliffordGateable>(
    sim: &'a mut T,
    gate: GateType,
    angle: Angle64,
    qubits: &[QubitId],
) -> Result<&'a mut T, String> {
    if let Some(clifford) = pecos_core::try_simplify_rotation_snapped(gate, angle) {
        dispatch_single_qubit_clifford(sim, clifford, qubits)?;
        return Ok(sim);
    }
    Err(rotation_error(gate, &[angle]))
}

/// Two-qubit rotation dispatch: simplification + half-turn decomposition.
fn apply_two_qubit_rotation<'a, T: CliffordGateable>(
    sim: &'a mut T,
    gate: GateType,
    angle: Angle64,
    pairs: &[(QubitId, QubitId)],
) -> Result<&'a mut T, String> {
    if let Some(decomposition) = simplify_two_qubit_clifford(gate, angle) {
        dispatch_two_qubit_decomposition(sim, decomposition, pairs)?;
        return Ok(sim);
    }
    Err(rotation_error(gate, &[angle]))
}

/// Dispatch a named single-qubit Clifford `GateType` to the corresponding method.
fn dispatch_single_qubit_clifford<T: CliffordGateable>(
    sim: &mut T,
    gate: GateType,
    qubits: &[QubitId],
) -> Result<(), String> {
    match gate {
        GateType::I => {
            sim.identity(qubits);
        }
        GateType::X => {
            sim.x(qubits);
        }
        GateType::Y => {
            sim.y(qubits);
        }
        GateType::Z => {
            sim.z(qubits);
        }
        GateType::H => {
            sim.h(qubits);
        }
        GateType::SZ => {
            sim.sz(qubits);
        }
        GateType::SZdg => {
            sim.szdg(qubits);
        }
        GateType::SX => {
            sim.sx(qubits);
        }
        GateType::SXdg => {
            sim.sxdg(qubits);
        }
        GateType::SY => {
            sim.sy(qubits);
        }
        GateType::SYdg => {
            sim.sydg(qubits);
        }
        // T/Tdg are not Clifford gates -- they require ArbitraryRotationGateable
        GateType::T | GateType::Tdg => {
            return Err(format!(
                "{gate} is not a Clifford gate (requires ArbitraryRotationGateable)"
            ));
        }
        _ => {
            return Err(format!("{gate} is not supported by CliffordRotation"));
        }
    }
    Ok(())
}

/// Dispatch a named two-qubit Clifford `GateType` to the corresponding method.
fn dispatch_two_qubit_clifford<T: CliffordGateable>(
    sim: &mut T,
    gate: GateType,
    pairs: &[(QubitId, QubitId)],
) -> Result<(), String> {
    match gate {
        // Identity at angle=0 can appear for any rotation
        GateType::I => {
            // no-op
        }
        GateType::CX => {
            sim.cx(pairs);
        }
        GateType::CZ => {
            sim.cz(pairs);
        }
        GateType::SZZ => {
            sim.szz(pairs);
        }
        GateType::SZZdg => {
            sim.szzdg(pairs);
        }
        GateType::SXX => {
            sim.sxx(pairs);
        }
        GateType::SXXdg => {
            sim.sxxdg(pairs);
        }
        GateType::SYY => {
            sim.syy(pairs);
        }
        GateType::SYYdg => {
            sim.syydg(pairs);
        }
        _ => {
            return Err(format!("{gate} is not supported by CliffordRotation"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse_stab::SparseStab;
    use pecos_core::{QubitId, controlled_rotations::lower_crz, qid};

    #[test]
    fn pure_admission_matches_rotation_dispatch() {
        let angles = [
            Angle64::ZERO,
            Angle64::QUARTER_TURN,
            Angle64::HALF_TURN,
            -Angle64::QUARTER_TURN,
            Angle64::QUARTER_TURN / 2u64,
            pecos_core::radians!(0.123),
            pecos_core::radians!(1e-12),
            pecos_core::radians!(1e-6),
        ];
        for angle in angles {
            for kind in [
                GateType::RX,
                GateType::RY,
                GateType::RZ,
                GateType::RXX,
                GateType::RYY,
                GateType::RZZ,
            ] {
                let mut sim = SparseStab::new(2);
                let result = match kind {
                    GateType::RX => sim.try_rx(angle, &qid(0)),
                    GateType::RY => sim.try_ry(angle, &qid(0)),
                    GateType::RZ => sim.try_rz(angle, &qid(0)),
                    GateType::RXX => sim.try_rxx(angle, &[(0.into(), 1.into())]),
                    GateType::RYY => sim.try_ryy(angle, &[(0.into(), 1.into())]),
                    GateType::RZZ => sim.try_rzz(angle, &[(0.into(), 1.into())]),
                    _ => unreachable!(),
                };
                assert_eq!(
                    supports_clifford_rotation(kind, &[angle]),
                    result.is_ok(),
                    "{kind:?} {angle}"
                );
                assert_eq!(
                    check_clifford_rotation(kind, &[angle]),
                    result.map(|_| ()),
                    "{kind:?} {angle}"
                );
                assert!(!supports_clifford_rotation(kind, &[]));
                assert!(!supports_clifford_rotation(kind, &[angle, angle]));
            }
            for phi in angles {
                for kind in [GateType::RXY1Q, GateType::RXYXY2Q] {
                    let mut sim = SparseStab::new(2);
                    let result = if kind == GateType::RXY1Q {
                        sim.try_rxy1q(angle, phi, &qid(0))
                    } else {
                        sim.try_rxyxy2q(angle, phi, &[(0.into(), 1.into())])
                    };
                    assert_eq!(
                        supports_clifford_rotation(kind, &[angle, phi]),
                        result.is_ok(),
                        "{kind:?} {angle} {phi}"
                    );
                    assert_eq!(
                        check_clifford_rotation(kind, &[angle, phi]),
                        result.map(|_| ()),
                        "{kind:?} {angle} {phi}"
                    );
                    assert!(!supports_clifford_rotation(kind, &[angle]));
                }
                for lambda in angles {
                    let triple = [angle, phi, lambda];
                    let mut sim = SparseStab::new(2);
                    assert_eq!(
                        check_clifford_rotation(GateType::U, &triple),
                        sim.try_u(angle, phi, lambda, &qid(0)).map(|_| ()),
                        "U {triple:?}"
                    );
                    let pairs = [(QubitId(0), QubitId(1))];
                    assert_eq!(
                        check_clifford_rotation(GateType::RXXRYYRZZ, &triple),
                        sim.try_rxxryyrzz(angle, phi, lambda, &pairs).map(|_| ()),
                        "RXXRYYRZZ {triple:?}"
                    );
                    // Vary each U2q component independently so a bad angle in
                    // another component cannot mask a missed check.
                    for component in 0..5 {
                        let mut parts = [[Angle64::QUARTER_TURN; 3]; 5];
                        parts[component] = triple;
                        let [b0, b1, interaction, a0, a1] = parts;
                        assert_eq!(
                            check_clifford_rotation(GateType::U2q, parts.as_flattened()),
                            sim.try_u2q([b0, b1], interaction, [a0, a1], &pairs)
                                .map(|_| ()),
                            "U2q {parts:?}"
                        );
                    }
                }
            }
        }
        assert!(!supports_clifford_rotation(GateType::T, &[]));
    }

    #[test]
    fn non_clifford_rotation_error_messages() {
        let eighth = Angle64::from_turn_ratio(1, 8);
        let quarter = Angle64::QUARTER_TURN;
        let half = Angle64::HALF_TURN;
        assert_eq!(
            check_clifford_rotation(GateType::RX, &[eighth]).unwrap_err(),
            format!("RX({eighth}) is not a Clifford rotation")
        );
        assert_eq!(
            check_clifford_rotation(GateType::RY, &[eighth]).unwrap_err(),
            format!("RY({eighth}) is not a Clifford rotation")
        );
        assert_eq!(
            check_clifford_rotation(GateType::RZ, &[eighth]).unwrap_err(),
            format!("RZ({eighth}) is not a Clifford rotation")
        );
        assert_eq!(
            check_clifford_rotation(GateType::RXX, &[eighth]).unwrap_err(),
            format!("RXX({eighth}) is not a Clifford rotation")
        );
        assert_eq!(
            check_clifford_rotation(GateType::RYY, &[eighth]).unwrap_err(),
            format!("RYY({eighth}) is not a Clifford rotation")
        );
        assert_eq!(
            check_clifford_rotation(GateType::RZZ, &[eighth]).unwrap_err(),
            format!("RZZ({eighth}) is not a Clifford rotation")
        );
        assert_eq!(
            check_clifford_rotation(GateType::RXY1Q, &[quarter, eighth]).unwrap_err(),
            format!("RXY1Q(theta={quarter}, phi={eighth}) is not a Clifford rotation")
        );
        assert_eq!(
            check_clifford_rotation(GateType::RXYXY2Q, &[quarter, eighth]).unwrap_err(),
            format!("RXYXY2Q(theta={quarter}, phi={eighth}) is not a supported Clifford rotation")
        );
        assert_eq!(
            check_clifford_rotation(GateType::U, &[quarter, eighth, half]).unwrap_err(),
            format!("U(theta={quarter}, phi={eighth}, lambda={half}) is not a Clifford rotation")
        );
        assert_eq!(
            check_clifford_rotation(GateType::RXXRYYRZZ, &[quarter, eighth, half]).unwrap_err(),
            format!(
                "RXXRYYRZZ(alpha={quarter}, beta={eighth}, gamma={half}) is not a Clifford rotation"
            )
        );
        assert_eq!(
            check_clifford_rotation(GateType::U2q, &[eighth; 15]).unwrap_err(),
            "U2q is not a Clifford rotation"
        );
    }

    #[test]
    fn rotation_check_rejects_wrong_arity_and_non_rotations() {
        for kind in (0..=u8::MAX).filter_map(|b| GateType::try_from(b).ok()) {
            let arity = kind.angle_arity();
            for count in 0..=arity + 1 {
                if count == arity && arity != 0 {
                    continue;
                }
                let angles = vec![Angle64::ZERO; count];
                assert_eq!(
                    check_clifford_rotation(kind, &angles).unwrap_err(),
                    format!("Unsupported Clifford rotation {kind} with {count} angles")
                );
            }
        }
    }

    #[test]
    fn scheduled_rotations_exclude_composites() {
        for kind in [GateType::U, GateType::RXXRYYRZZ, GateType::U2q] {
            let angles = vec![Angle64::QUARTER_TURN; kind.angle_arity()];
            assert!(check_clifford_rotation(kind, &angles).is_ok());
            assert!(!supports_clifford_rotation(kind, &angles));
        }
    }

    #[test]
    fn try_rz_clifford_angles() {
        let mut sim = SparseStab::new(1);
        assert!(sim.try_rz(Angle64::ZERO, &qid(0)).is_ok());
        assert!(sim.try_rz(Angle64::QUARTER_TURN, &qid(0)).is_ok());
        assert!(sim.try_rz(Angle64::HALF_TURN, &qid(0)).is_ok());
        assert!(sim.try_rz(Angle64::THREE_QUARTERS_TURN, &qid(0)).is_ok());
    }

    #[test]
    fn try_rz_non_clifford_fails() {
        let mut sim = SparseStab::new(1);
        assert!(sim.try_rz(pecos_core::radians!(0.123), &qid(0)).is_err());
    }

    #[test]
    fn try_rz_t_gate_fails_on_clifford_sim() {
        let mut sim = SparseStab::new(1);
        let eighth = Angle64::QUARTER_TURN / 2u64;
        // RZ(pi/4), projectively equivalent to T, is not Clifford and should fail.
        assert!(sim.try_rz(eighth, &qid(0)).is_err());
    }

    #[test]
    fn try_rx_clifford_angles() {
        let mut sim = SparseStab::new(1);
        assert!(sim.try_rx(Angle64::ZERO, &qid(0)).is_ok());
        assert!(sim.try_rx(Angle64::QUARTER_TURN, &qid(0)).is_ok());
        assert!(sim.try_rx(Angle64::HALF_TURN, &qid(0)).is_ok());
    }

    #[test]
    fn try_rx_non_clifford_fails() {
        let mut sim = SparseStab::new(1);
        assert!(sim.try_rx(pecos_core::radians!(0.5), &qid(0)).is_err());
    }

    #[test]
    fn try_ry_clifford_angles() {
        let mut sim = SparseStab::new(1);
        assert!(sim.try_ry(Angle64::ZERO, &qid(0)).is_ok());
        assert!(sim.try_ry(Angle64::HALF_TURN, &qid(0)).is_ok());
    }

    #[test]
    fn try_rzz_clifford_angles() {
        let mut sim = SparseStab::new(2);
        assert!(
            sim.try_rzz(Angle64::ZERO, &[(QubitId(0), QubitId(1))])
                .is_ok()
        );
        assert!(
            sim.try_rzz(Angle64::QUARTER_TURN, &[(QubitId(0), QubitId(1))])
                .is_ok()
        );
        assert!(
            sim.try_rzz(Angle64::THREE_QUARTERS_TURN, &[(QubitId(0), QubitId(1))])
                .is_ok()
        );
    }

    #[test]
    fn try_rzz_half_turn_decomposes() {
        let mut sim = SparseStab::new(2);
        // RZZ(pi) decomposes to Z+Z
        assert!(
            sim.try_rzz(Angle64::HALF_TURN, &[(QubitId(0), QubitId(1))])
                .is_ok()
        );
    }

    #[test]
    fn try_rxx_half_turn_decomposes() {
        let mut sim = SparseStab::new(2);
        assert!(
            sim.try_rxx(Angle64::HALF_TURN, &[(QubitId(0), QubitId(1))])
                .is_ok()
        );
    }

    #[test]
    fn try_ryy_half_turn_decomposes() {
        let mut sim = SparseStab::new(2);
        assert!(
            sim.try_ryy(Angle64::HALF_TURN, &[(QubitId(0), QubitId(1))])
                .is_ok()
        );
    }

    #[test]
    fn try_rzz_non_clifford_fails() {
        let mut sim = SparseStab::new(2);
        assert!(
            sim.try_rzz(pecos_core::radians!(0.5), &[(QubitId(0), QubitId(1))])
                .is_err()
        );
    }

    #[test]
    fn try_rxyxy2q_matches_xx_and_yy_rotations() {
        let angles = [
            Angle64::ZERO,
            Angle64::QUARTER_TURN,
            Angle64::HALF_TURN,
            Angle64::THREE_QUARTERS_TURN,
        ];
        let batches: &[&[(QubitId, QubitId)]] = &[
            &[],
            &[(QubitId(2), QubitId(0))],
            &[(QubitId(2), QubitId(0)), (QubitId(1), QubitId(3))],
        ];
        for theta in angles {
            for (axis, phi) in angles.into_iter().enumerate() {
                for pairs in batches {
                    let mut actual = SparseStab::new(5);
                    let mut expected = SparseStab::new(5);
                    for sim in [&mut actual, &mut expected] {
                        sim.h(&[QubitId(0), QubitId(3)])
                            .sz(&[QubitId(0)])
                            .x(&[QubitId(2), QubitId(4)])
                            .cx(&[(QubitId(0), QubitId(4))]);
                    }
                    actual.try_rxyxy2q(theta, phi, pairs).unwrap();
                    // At phi = 0 or pi, both factors are X up to sign, so
                    // their product is XX. At +/-pi/2, we get YY instead.
                    for &pair in *pairs {
                        if axis % 2 == 0 {
                            expected.try_rxx(theta, &[pair]).unwrap();
                        } else {
                            expected.try_ryy(theta, &[pair]).unwrap();
                        }
                    }
                    assert_eq!(
                        (actual.stab_tableau(), actual.destab_tableau()),
                        (expected.stab_tableau(), expected.destab_tableau()),
                        "theta={theta}, phi={phi}, pairs={pairs:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn try_rxyxy2q_zero_theta_accepts_arbitrary_axis() {
        let mut sim = SparseStab::new(4);
        sim.h(&qid(0)).sz(&qid(0)).cx(&[(QubitId(0), QubitId(2))]);
        let before = (sim.stab_tableau(), sim.destab_tableau());

        // With no rotation, phi doesn't matter. In particular, we shouldn't
        // reject an axis that would require non-Clifford basis changes. A
        // theta within the Clifford snapping tolerance counts as no rotation,
        // exactly as `try_rxx` treats it.
        for theta in [Angle64::ZERO, pecos_core::radians!(1e-12)] {
            sim.try_rxyxy2q(
                theta,
                pecos_core::radians!(0.123),
                &[(QubitId(0), QubitId(1)), (QubitId(2), QubitId(3))],
            )
            .unwrap();
            assert_eq!((sim.stab_tableau(), sim.destab_tableau()), before);
        }
    }

    #[test]
    fn try_rxyxy2q_unsupported_angles_leave_state_unchanged() {
        let eighth = Angle64::QUARTER_TURN / 2u64;
        for (theta, phi) in [
            (eighth, Angle64::QUARTER_TURN),
            (Angle64::QUARTER_TURN, eighth),
            (pecos_core::radians!(0.123), Angle64::HALF_TURN),
            (Angle64::HALF_TURN, pecos_core::radians!(0.123)),
        ] {
            let mut sim = SparseStab::new(4);
            sim.h(&qid(0)).sz(&qid(1)).cx(&[(QubitId(0), QubitId(2))]);
            let before = (sim.stab_tableau(), sim.destab_tableau());

            // Even if one angle is supported, we should reject the other
            // before applying any basis changes or touching either pair.
            assert!(
                sim.try_rxyxy2q(
                    theta,
                    phi,
                    &[(QubitId(0), QubitId(1)), (QubitId(2), QubitId(3))],
                )
                .is_err(),
                "theta={theta}, phi={phi}"
            );
            assert_eq!((sim.stab_tableau(), sim.destab_tableau()), before);
        }
    }

    #[test]
    fn lower_crz_pi_matches_sz_then_szzdg_tableau() {
        let mut lowered = SparseStab::new(2);
        for gate in lower_crz(std::f64::consts::PI, QubitId(0), QubitId(1)).unwrap() {
            match gate.gate_type {
                pecos_core::gate_type::GateType::Z => {
                    lowered.z(&gate.qubits);
                }
                pecos_core::gate_type::GateType::RZZ => {
                    lowered
                        .try_rzz(gate.angles[0], &[(gate.qubits[0], gate.qubits[1])])
                        .unwrap();
                }
                pecos_core::gate_type::GateType::RZ => {
                    lowered.try_rz(gate.angles[0], &gate.qubits).unwrap();
                }
                other => panic!("unexpected lowered gate {other:?}"),
            }
        }

        let mut expected = SparseStab::new(2);
        expected.sz(&qid(1)).szzdg(&[(QubitId(0), QubitId(1))]);

        assert_eq!(lowered.stab_tableau(), expected.stab_tableau());
        assert_eq!(lowered.destab_tableau(), expected.destab_tableau());
    }

    #[test]
    fn try_rxy1q_identity() {
        let mut sim = SparseStab::new(1);
        assert!(sim.try_rxy1q(Angle64::ZERO, Angle64::ZERO, &qid(0)).is_ok());
    }

    #[test]
    fn try_rxy1q_x_gate() {
        let mut sim = SparseStab::new(1);
        assert!(
            sim.try_rxy1q(Angle64::HALF_TURN, Angle64::ZERO, &qid(0))
                .is_ok()
        );
    }

    #[test]
    fn try_rxy1q_y_gate() {
        let mut sim = SparseStab::new(1);
        assert!(
            sim.try_rxy1q(Angle64::HALF_TURN, Angle64::QUARTER_TURN, &qid(0))
                .is_ok()
        );
    }

    #[test]
    fn try_rxy1q_sx_gate() {
        let mut sim = SparseStab::new(1);
        assert!(
            sim.try_rxy1q(Angle64::QUARTER_TURN, Angle64::ZERO, &qid(0))
                .is_ok()
        );
    }

    #[test]
    fn try_rxy1q_sxdg_gate() {
        let mut sim = SparseStab::new(1);
        assert!(
            sim.try_rxy1q(Angle64::THREE_QUARTERS_TURN, Angle64::ZERO, &qid(0))
                .is_ok()
        );
    }

    #[test]
    fn try_rxy1q_sy_gate() {
        let mut sim = SparseStab::new(1);
        assert!(
            sim.try_rxy1q(Angle64::QUARTER_TURN, Angle64::QUARTER_TURN, &qid(0))
                .is_ok()
        );
    }

    #[test]
    fn try_rxy1q_sydg_gate() {
        let mut sim = SparseStab::new(1);
        assert!(
            sim.try_rxy1q(Angle64::THREE_QUARTERS_TURN, Angle64::QUARTER_TURN, &qid(0))
                .is_ok()
        );
    }

    #[test]
    fn try_rxy1q_negated_axis() {
        let mut sim = SparseStab::new(1);
        // phi=pi (-X axis): equivalent to X
        assert!(
            sim.try_rxy1q(Angle64::HALF_TURN, Angle64::HALF_TURN, &qid(0))
                .is_ok()
        );
        // phi=3pi/2 (-Y axis): equivalent to Y
        assert!(
            sim.try_rxy1q(Angle64::HALF_TURN, Angle64::THREE_QUARTERS_TURN, &qid(0))
                .is_ok()
        );
    }

    #[test]
    fn try_rxy1q_non_clifford_fails() {
        let mut sim = SparseStab::new(1);
        // Non-Clifford theta
        assert!(
            sim.try_rxy1q(pecos_core::radians!(0.123), Angle64::ZERO, &qid(0))
                .is_err()
        );
        // Non-axis phi (pi/4 is not along X or Y)
        assert!(
            sim.try_rxy1q(Angle64::HALF_TURN, Angle64::QUARTER_TURN / 2u64, &qid(0))
                .is_err()
        );
    }

    #[test]
    fn clifford_rotation_snap_threshold_is_bounded() {
        for offset in [-0.9e-9, 0.9e-9] {
            let mut sim = SparseStab::new(1);
            assert!(
                sim.try_rz(Angle64::try_from_turns(0.25 + offset).unwrap(), &qid(0))
                    .is_ok(),
                "offset {offset} turns should snap"
            );
        }

        for offset in [-1.1e-9, 1.1e-9] {
            let mut sim = SparseStab::new(1);
            assert!(
                sim.try_rz(Angle64::try_from_turns(0.25 + offset).unwrap(), &qid(0))
                    .is_err(),
                "offset {offset} turns must not snap"
            );
        }
    }
    // --- U gate tests ---

    #[test]
    fn try_u_identity() {
        // U(0, 0, 0) = I
        let mut sim = SparseStab::new(1);
        assert!(
            sim.try_u(Angle64::ZERO, Angle64::ZERO, Angle64::ZERO, &qid(0))
                .is_ok()
        );
    }

    #[test]
    fn try_u_z_gate() {
        // U(0, 0, pi) = RZ(0) * RY(0) * RZ(pi) = Z
        let mut sim = SparseStab::new(1);
        assert!(
            sim.try_u(Angle64::ZERO, Angle64::ZERO, Angle64::HALF_TURN, &qid(0))
                .is_ok()
        );
    }

    #[test]
    fn try_u_x_gate() {
        // U(pi, 0, pi) = RZ(0) * RY(pi) * RZ(pi) = Y * Z = iX -> X up to phase
        let mut sim = SparseStab::new(1);
        assert!(
            sim.try_u(
                Angle64::HALF_TURN,
                Angle64::ZERO,
                Angle64::HALF_TURN,
                &qid(0)
            )
            .is_ok()
        );
    }

    #[test]
    fn try_u_all_clifford_angles() {
        // U(pi/2, pi/2, pi) should succeed -- all components are Clifford
        let mut sim = SparseStab::new(1);
        assert!(
            sim.try_u(
                Angle64::QUARTER_TURN,
                Angle64::QUARTER_TURN,
                Angle64::HALF_TURN,
                &qid(0),
            )
            .is_ok()
        );
    }

    #[test]
    fn try_u_non_clifford_theta_fails() {
        let mut sim = SparseStab::new(1);
        assert!(
            sim.try_u(
                pecos_core::radians!(0.123),
                Angle64::ZERO,
                Angle64::ZERO,
                &qid(0),
            )
            .is_err()
        );
    }

    #[test]
    fn try_u_non_clifford_lambda_fails() {
        let mut sim = SparseStab::new(1);
        assert!(
            sim.try_u(
                Angle64::ZERO,
                Angle64::ZERO,
                pecos_core::radians!(0.5),
                &qid(0),
            )
            .is_err()
        );
    }

    #[test]
    fn try_u_failure_is_atomic() {
        let mut sim = SparseStab::new(1);
        let before = (sim.stab_tableau(), sim.destab_tableau());

        assert!(
            sim.try_u(
                pecos_core::radians!(0.5),
                Angle64::ZERO,
                Angle64::QUARTER_TURN,
                &qid(0),
            )
            .is_err()
        );
        assert_eq!((sim.stab_tableau(), sim.destab_tableau()), before);
    }

    #[test]
    fn try_rxxryyrzz_failure_is_atomic() {
        let mut sim = SparseStab::new(2);
        let before = (sim.stab_tableau(), sim.destab_tableau());

        assert!(
            sim.try_rxxryyrzz(
                Angle64::QUARTER_TURN,
                pecos_core::radians!(0.5),
                Angle64::ZERO,
                &[(QubitId(0), QubitId(1))],
            )
            .is_err()
        );
        assert_eq!((sim.stab_tableau(), sim.destab_tableau()), before);
    }

    #[test]
    fn try_u2q_failure_is_atomic() {
        let mut sim = SparseStab::new(2);
        let before_tableau = (sim.stab_tableau(), sim.destab_tableau());
        let zero_u = [Angle64::ZERO; 3];

        assert!(
            sim.try_u2q(
                [zero_u; 2],
                [Angle64::ZERO, pecos_core::radians!(0.5), Angle64::ZERO,],
                [
                    [Angle64::ZERO, Angle64::ZERO, Angle64::QUARTER_TURN,],
                    zero_u,
                ],
                &[(QubitId(0), QubitId(1))],
            )
            .is_err()
        );
        assert_eq!((sim.stab_tableau(), sim.destab_tableau()), before_tableau);
    }
}
