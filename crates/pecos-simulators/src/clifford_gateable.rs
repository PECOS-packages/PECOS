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

use super::quantum_simulator::QuantumSimulator;
use pecos_core::{Angle64, QubitId};
use smallvec::SmallVec;

/// Stack-allocated qubit buffer for small batches (up to 8 qubits).
/// Falls back to heap allocation for larger batches.
/// Benchmarks show 5-10% improvement for 1-4 pairs vs Vec.
type QubitBuf = SmallVec<[QubitId; 8]>;

/// Stack-allocated pair buffer for small batches (up to 4 pairs).
type PairBuf = SmallVec<[(QubitId, QubitId); 4]>;

#[derive(Debug)]
pub struct MeasurementResult {
    /// Readout before any preparation correction.
    /// State simulators encode the measured observable's +1 eigenvalue
    /// as `false` and −1 as `true`. Pauli propagators instead indicate
    /// whether the propagated Pauli flips the ideal result.
    pub outcome: bool,
    /// Whether the backend classified the readout as certain. Either
    /// outcome can be deterministic, even when preparation needs a correction.
    /// See [measurement semantics](CliffordGateable#measurement-semantics).
    pub is_deterministic: bool,
}

/// Reject repeated operands throughout a batch before any gate mutates the simulator.
/// Reuse of a qubit across different pairs is not checked here.
#[inline]
pub(crate) fn validate_distinct_pairs(pairs: &[(QubitId, QubitId)], gate: &str) {
    validate_pairs(pairs, gate, |_, _| {});
}

/// Reject repeated operands within each triple before applying any gates.
pub(crate) fn validate_distinct_triples(triples: &[(QubitId, QubitId, QubitId)], gate: &str) {
    for &(a, b, c) in triples {
        for (left, right) in [(a, b), (a, c), (b, c)] {
            validate_distinct_operands(left, right, gate, "triple");
        }
    }
}

fn validate_distinct_operands(a: QubitId, b: QubitId, gate: &str, element: &str) {
    assert_ne!(
        a,
        b,
        "{gate} requires distinct qubits; repeated qubit {} appears twice in a {element}",
        a.index()
    );
}

/// Allow a kernel's bounds guard to share the existing distinctness pass.
#[inline]
pub(crate) fn validate_pairs(
    pairs: &[(QubitId, QubitId)],
    gate: &str,
    check_bounds: impl Fn(usize, usize),
) {
    for &(a, b) in pairs {
        validate_distinct_operands(a, b, gate, "pair");
        check_bounds(a.index(), b.index());
    }
}

/// Check a pair batch before a backend's own implementation mutates the simulator:
/// no pair repeats a qubit, and every operand passes the backend's bounds hook.
///
/// # Panics
/// Panics if a pair repeats a qubit or names a qubit outside the simulator's register.
#[inline]
pub fn validate_operand_pairs<S: CliffordGateable + ?Sized>(
    simulator: &S,
    pairs: &[(QubitId, QubitId)],
    gate: &str,
) {
    validate_pairs(pairs, gate, |a, b| {
        simulator.validate_qubits(&[QubitId(a), QubitId(b)]);
    });
}

/// A simulator trait for quantum systems that implement Clifford operations.
///
/// # Overview
/// The Clifford group is a set of quantum operations that map Pauli operators to Pauli operators
/// under conjugation. A Clifford operation C transforms a Pauli operator P as:
/// ```text
/// C P C† = P'
/// ```
/// where P' is another Pauli operator (possibly with a phase ±1 or ±i).
///
/// # Gate Set
///
/// ## Single-qubit gates
/// - Pauli gates (X, Y, Z)
/// - Hadamard (H) and variants (H2-H6)
/// - Phase gates (SX, SY, SZ) and their adjoints
/// - Face (F) gates and variants (F, F2-F4) and their adjoints
///
/// ## Two-qubit gates
/// - CNOT (CX)
/// - Controlled-Y (CY)
/// - Controlled-Z (CZ)
/// - SWAP
/// - √XX, √YY, √ZZ and their adjoints
/// - G (a two-qubit Clifford)
///
/// ## Measurements and Preparations
/// - Measurements in X, Y, Z bases (including ± variants)
/// - State preparations in X, Y, Z bases (including ± variants)
///
/// # Slice-based API
/// All methods take `&[QubitId]` slices, allowing both single-qubit and batch operations:
///
/// - Single-qubit gates: `sim.h(&[QubitId(0)])` or `sim.h(&[QubitId(0), QubitId(1), QubitId(2)])`
/// - Two-qubit gates: `sim.cx(&[(control, target)])` or `sim.cx(&[(c0, t0), (c1, t1)])` for batches
///
/// # Gate Transformations
/// Gates transform Pauli operators according to their Heisenberg representation. For example:
///
/// Hadamard (H):
/// ```text
/// X → Z
/// Z → X
/// Y → -Y
/// ```
///
/// CNOT (with control c and target t):
/// ```text
/// Xc⊗It → Xc⊗Xt
/// Ic⊗Xt → Ic⊗Xt
/// Zc⊗It → Zc⊗It
/// Ic⊗Zt → Zc⊗Zt
/// ```
///
/// # Measurement Semantics
/// Measurements return one [`MeasurementResult`] per qubit in operand order.
/// State simulators report `false` for the +1 eigenvalue of the measured
/// observable and `true` for −1. For example, measuring +Z on |1⟩ with
/// [`mpz`](Self::mpz) returns a deterministic `true` before preparing |0⟩.
///
/// `DenseStab` accounts for earlier outcomes in the same batch when setting
/// `is_deterministic`. Joint samplers may use the individual marginals.
/// `PauliProp` and `BitmaskPauliProp` report whether the Pauli flips the
/// ideal outcome. This flip is deterministic even if the ideal read is random.
///
/// # Examples
/// ```rust
/// use pecos_simulators::{CliffordGateable, SparseStab};
/// use pecos_core::QubitId;
///
/// let mut sim = SparseStab::new(2);
///
/// // Create Bell state
/// sim.h(&[QubitId(0)]).cx(&[(QubitId(0), QubitId(1))]);
///
/// // Measure in Z basis
/// let outcomes = sim.mz(&[QubitId(0)]);
/// ```
///
/// # Required Implementations
/// When implementing this trait, the following methods must be provided:
/// - `sz()`: Square root of Z gate (S or P gate)
/// - `h()`: Hadamard gate
/// - `cx()`: Controlled-NOT gate
/// - `mz()`: Z-basis measurement
///
/// All other operations have default implementations in terms of these basic gates.
/// Implementors may override any default implementation for efficiency.
///
/// # Batched-target precondition
///
/// These methods do not check that a batch is free of repeated qubits; callers
/// must ensure it. Qubits within one batch must be distinct: a single-qubit or
/// measurement batch must not repeat a qubit, and no qubit may appear twice
/// across all pairs of a two-qubit batch. Several
/// default decompositions collect one side of every pair into a single-qubit
/// batch, so overlapping pairs would collapse into repeated applications; the
/// result of a batch that breaks this rule is not defined. The default
/// implementations panic on a pair that names one qubit twice and, on
/// fixed-size backends, on an operand outside the register, but they do not
/// check repeats across a batch.
///
/// To have a batch checked, build a [`pecos_core::Gate`] and apply it with
/// [`try_apply_gate`](crate::try_apply_gate), which runs
/// [`pecos_core::Gate::validate`] and a capacity check before dispatch. It
/// covers the gates that [`pecos_core::gate_type::GateType`] names and Clifford
/// dispatch supports. The engines and the Python bindings check batches before
/// they reach these methods.
///
/// # References
/// - Gottesman, "The Heisenberg Representation of Quantum Computers"
///   <https://arxiv.org/abs/quant-ph/9807006>
#[expect(clippy::min_ident_chars)]
pub trait CliffordGateable: QuantumSimulator {
    /// Whether readouts can control subsequent gates using their absolute outcomes.
    /// Backends returning relative Pauli flips or placeholder results must
    /// override this to return `false` so [`crate::run_adaptive`] rejects them
    /// before running any gates.
    fn supports_measurement_feedback(&self) -> bool {
        true
    }

    /// Validate operand bounds before a gate or measurement applies any operations.
    ///
    /// Fixed-register backends override this hook. The default imposes no bound,
    /// preserving the support-growing behavior of Pauli trackers. Repeated operands
    /// are permitted by this bounds hook; pair distinctness is checked at gate entry.
    ///
    /// Every default gate method calls this hook first. A fixed-register backend must
    /// make the same check itself in the methods it implements or overrides. It should
    /// check the whole batch before it changes state. The single-qubit gates and `mz`
    /// that `DenseStab` overrides instead check each operand as they reach it.
    ///
    /// # Panics
    /// Backends that override this hook panic if an operand is outside their register.
    fn validate_qubits(&self, _qubits: &[QubitId]) {}

    /// Applies the scalar `exp(i * phase)` once for every target qubit.
    ///
    /// The default is a no-op, which is correct for representations where global
    /// phase is unobservable, such as density matrices, measurement-only mocks,
    /// foreign interfaces without a global-phase operation, and compile-only
    /// resource analyzers. Simulators exposing exact amplitudes must override
    /// this hook; projective backends with `*_up_to_phase` reads keep the no-op.
    ///
    /// # Parameters
    /// - `phase`: The phase angle for one scalar application.
    /// - `qubits`: The targets whose gate applications each contribute the scalar.
    ///
    /// # Returns
    /// A mutable reference to `Self` for method chaining.
    ///
    /// # Panics
    /// Backends that override the bounds hook panic if any operand is outside their register.
    #[inline]
    fn apply_global_phase(&mut self, _phase: Angle64, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self
    }

    /// Applies the identity gate (I) to the specified qubits.
    ///
    /// The identity gate leaves the state unchanged.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Backends that override the bounds hook panic if any operand is outside their register.
    #[inline]
    fn identity(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self
    }

    /// Applies a Pauli X (NOT) gate to the specified qubits.
    ///
    /// The X gate is equivalent to a classical NOT operation in the computational basis.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → X
    /// Y → -Y
    /// Z → -Z
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// X = [[0, 1],
    ///      [1, 0]]
    /// ```
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn x(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.h(qubits).z(qubits).h(qubits)
    }

    /// Applies a Pauli Y gate to the specified qubits.
    ///
    /// The Y gate is a rotation by π radians around the Y axis of the Bloch sphere.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → -X
    /// Y → Y
    /// Z → -Z
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// Y = [[ 0, -i],
    ///      [+i,  0]]
    /// ```
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// The default `Z`-then-`X` decomposition evaluates to `X * Z = -i Y`;
    /// [`Self::apply_global_phase`] supplies the compensating `i`.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn y(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.z(qubits)
            .x(qubits)
            .apply_global_phase(Angle64::QUARTER_TURN, qubits)
    }

    /// Applies a Pauli Z gate to the specified qubits.
    ///
    /// The Z gate applies a phase flip in the computational basis.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → -X
    /// Y → -Y
    /// Z → Z
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// Z = [[1,  0],
    ///      [0, -1]]
    /// ```
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn z(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.sz(qubits).sz(qubits)
    }

    /// Applies a square root of X (SX) gate to the specified qubits.
    ///
    /// The conventional phase-fixed named gate is
    /// `SX = exp(i*pi/4) RX(pi/2)`.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → X
    /// Y → Z
    /// Z → -Y
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// SX = 1/2 [[1+i, 1-i],
    ///           [1-i, 1+i]]
    /// ```
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn sx(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.h(qubits).sz(qubits).h(qubits)
    }

    /// Applies the adjoint (inverse) of the square root of X gate.
    ///
    /// The conventional phase-fixed named gate is
    /// `SX† = exp(-i*pi/4) RX(-pi/2)`.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → X
    /// Y → -Z
    /// Z → Y
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// SX† = 1/2 [[1-i, 1+i],
    ///            [1+i, 1-i]]
    /// ```
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn sxdg(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.h(qubits).szdg(qubits).h(qubits)
    }

    /// Applies a square root of Y (SY) gate to the specified qubits.
    ///
    /// The conventional phase-fixed named gate is
    /// `SY = exp(i*pi/4) RY(pi/2)`.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → -Z
    /// Y → Y
    /// Z → X
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// SY = 1/2 [[1+i, -1-i],
    ///           [1+i,  1+i]]
    /// ```
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// The default `Z`-then-`H` decomposition evaluates to `RY(pi/2)`;
    /// [`Self::apply_global_phase`] supplies the named gate's `exp(i*pi/4)`.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn sy(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.z(qubits)
            .h(qubits)
            .apply_global_phase(Angle64::QUARTER_TURN / 2u64, qubits)
    }

    /// Applies the adjoint (inverse) of the square root of Y gate.
    ///
    /// The conventional phase-fixed named gate is
    /// `SY† = exp(-i*pi/4) RY(-pi/2)`.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → Z
    /// Y → Y
    /// Z → -X
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// SY† = 1/2 [[ 1-i, 1-i],
    ///            [-1+i, 1-i]]
    /// ```
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// The default `H`-then-`Z` decomposition evaluates to `RY(-pi/2)`;
    /// [`Self::apply_global_phase`] supplies the named gate's `exp(-i*pi/4)`.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn sydg(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.h(qubits)
            .z(qubits)
            .apply_global_phase(-(Angle64::QUARTER_TURN / 2u64), qubits)
    }

    /// Applies a square root of Z (SZ) gate to the specified qubits.
    ///
    /// The conventional phase-fixed named gate (also known as S) is
    /// `SZ = exp(i*pi/4) RZ(pi/2)`.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → Y
    /// Y → -X
    /// Z → Z
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// SZ = [[1, 0],
    ///       [0, i]]
    /// ```
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    fn sz(&mut self, qubits: &[QubitId]) -> &mut Self;

    /// Applies the adjoint (inverse) of the square root of Z gate.
    ///
    /// The conventional phase-fixed named gate is
    /// `SZ† = exp(-i*pi/4) RZ(-pi/2)`.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → -Y
    /// Y → X
    /// Z → Z
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// SZ† = [[1,  0],
    ///        [0, -i]]
    /// ```
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn szdg(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.z(qubits).sz(qubits)
    }

    /// Applies the Hadamard gate (H or H1) to the specified qubits.
    ///
    /// The Hadamard gate creates an equal superposition of basis states and is fundamental
    /// to many quantum algorithms.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → Z
    /// Y → -Y
    /// Z → X
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// H = 1/√2 [[1,  1],
    ///           [1, -1]]
    /// ```
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    fn h(&mut self, qubits: &[QubitId]) -> &mut Self;

    /// Applies the H2 variant of the Hadamard gate to the specified qubits.
    ///
    /// H2 transforms between complementary measurement bases with an additional negative sign.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → -Z
    /// Y → -Y
    /// Z → -X
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// H2 = 1/√2 [[ 1, -1],
    ///            [-1, -1]]
    /// ```
    /// Equivalently, `H2 = exp(-i*pi/4) * Z * SY`; the default carries that
    /// scalar through [`Self::apply_global_phase`].
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn h2(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.sy(qubits)
            .z(qubits)
            .apply_global_phase(-(Angle64::QUARTER_TURN / 2u64), qubits)
    }

    /// Applies the H3 variant of the Hadamard gate to the specified qubits.
    ///
    /// H3 performs a basis transformation in the XY plane of the Bloch sphere.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → Y
    /// Y → X
    /// Z → -Z
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// H3 = [[0, (1-i)/√2],
    ///       [(1+i)/√2, 0]]
    /// ```
    /// Equivalently, `H3 = exp(-i*pi/4) * Y * SZ`; the default carries that
    /// scalar through [`Self::apply_global_phase`].
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn h3(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.sz(qubits)
            .y(qubits)
            .apply_global_phase(-(Angle64::QUARTER_TURN / 2u64), qubits)
    }

    /// Applies the H4 variant of the Hadamard gate to the specified qubits.
    ///
    /// H4 combines an XY-plane rotation with negative signs.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → -Y
    /// Y → -X
    /// Z → -Z
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// H4 = [[0, (1+i)/√2],
    ///       [(1-i)/√2, 0]]
    /// ```
    /// Equivalently, `H4 = exp(-i*pi/4) * X * SZ`; the default carries that
    /// scalar through [`Self::apply_global_phase`].
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn h4(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.sz(qubits)
            .x(qubits)
            .apply_global_phase(-(Angle64::QUARTER_TURN / 2u64), qubits)
    }

    /// Applies the H5 variant of the Hadamard gate to the specified qubits.
    ///
    /// H5 performs a basis transformation in the YZ plane of the Bloch sphere.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → -X
    /// Y → Z
    /// Z → Y
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// H5 = 1/√2 [[ 1, -i],
    ///            [ i, -1]]
    /// ```
    /// Equivalently, `H5 = exp(-i*pi/4) * Z * SX`; the default carries that
    /// scalar through [`Self::apply_global_phase`].
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn h5(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.sx(qubits)
            .z(qubits)
            .apply_global_phase(-(Angle64::QUARTER_TURN / 2u64), qubits)
    }

    /// Applies the H6 variant of the Hadamard gate to the specified qubits.
    ///
    /// H6 combines a YZ-plane rotation with negative signs.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → -X
    /// Y → -Z
    /// Z → -Y
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// H6 = 1/√2 [[-1, -i],
    ///            [ i,  1]]
    /// ```
    /// Equivalently, `H6 = exp(-i*pi/4) * Y * SX`; the default carries that
    /// scalar through [`Self::apply_global_phase`].
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn h6(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.sx(qubits)
            .y(qubits)
            .apply_global_phase(-(Angle64::QUARTER_TURN / 2u64), qubits)
    }

    /// Applies the Face gate (F or F1) to the specified qubits.
    ///
    /// The Face gate performs a cyclic permutation of the Pauli operators.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → Y
    /// Y → Z
    /// Z → X
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// F = 1/2 [[-1+i,  1+i],
    ///          [-1+i, -1-i]]
    /// ```
    /// Equivalently, `F = i * SZ * SX`; the default carries that scalar through
    /// [`Self::apply_global_phase`].
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn f(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.sx(qubits)
            .sz(qubits)
            .apply_global_phase(Angle64::QUARTER_TURN, qubits)
    }

    /// Applies the adjoint of the Face gate (F† or F1†) to the specified qubits.
    ///
    /// F† performs a counter-clockwise cyclic permutation of the Pauli operators.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → Z
    /// Y → X
    /// Z → Y
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// F† = 1/2 [[-1-i, -1-i],
    ///           [ 1-i, -1+i]]
    /// ```
    /// Equivalently, `Fdg = -i * SXdg * SZdg`; the default carries that scalar
    /// through [`Self::apply_global_phase`].
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn fdg(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.szdg(qubits)
            .sxdg(qubits)
            .apply_global_phase(-Angle64::QUARTER_TURN, qubits)
    }

    /// Applies the F2 variant of the Face gate to the specified qubits.
    ///
    /// F2 performs a cyclic permutation of the Pauli operators with one negative sign.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → -Z
    /// Y → -X
    /// Z → Y
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// F2 = 1/2 [[-1+i,  1-i],
    ///           [-1-i, -1-i]]
    /// ```
    /// Equivalently, `F2 = -SY * SXdg`; the default carries that scalar through
    /// [`Self::apply_global_phase`].
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn f2(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.sxdg(qubits)
            .sy(qubits)
            .apply_global_phase(Angle64::HALF_TURN, qubits)
    }

    /// Applies the adjoint of the F2 gate (F2†) to the specified qubits.
    ///
    /// F2† performs a cyclic permutation with one negative sign in reverse.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → -Y
    /// Y → Z
    /// Z → -X
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// F2† = 1/2 [[-1-i, -1+i],
    ///           [ 1+i, -1+i]]
    /// ```
    /// Equivalently, `F2dg = -SX * SYdg`; the default carries that scalar
    /// through [`Self::apply_global_phase`].
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn f2dg(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.sydg(qubits)
            .sx(qubits)
            .apply_global_phase(Angle64::HALF_TURN, qubits)
    }

    /// Applies the F3 variant of the Face gate to the specified qubits.
    ///
    /// F3 performs a cyclic permutation with two negative signs.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → Y
    /// Y → -Z
    /// Z → -X
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// F3 = 1/2 [[-1+i, -1-i],
    ///           [ 1-i, -1-i]]
    /// ```
    /// Equivalently, `F3 = -SZ * SXdg`; the default carries that scalar through
    /// [`Self::apply_global_phase`].
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn f3(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.sxdg(qubits)
            .sz(qubits)
            .apply_global_phase(Angle64::HALF_TURN, qubits)
    }

    /// Applies the adjoint of the F3 gate (F3†) to the specified qubits.
    ///
    /// F3† performs a cyclic permutation with two negative signs in reverse.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → -Z
    /// Y → X
    /// Z → -Y
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// F3† = 1/2 [[-1-i,  1+i],
    ///           [-1+i, -1+i]]
    /// ```
    /// Equivalently, `F3dg = -SX * SZdg`; the default carries that scalar
    /// through [`Self::apply_global_phase`].
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn f3dg(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.szdg(qubits)
            .sx(qubits)
            .apply_global_phase(Angle64::HALF_TURN, qubits)
    }

    /// Applies the F4 variant of the Face gate to the specified qubits.
    ///
    /// F4 performs a cyclic permutation with three negative signs.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → Z
    /// Y → -X
    /// Z → -Y
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// F4 = 1/2 [[-1+i, -1+i],
    ///           [ 1+i, -1-i]]
    /// ```
    /// Equivalently, `F4 = i * SX * SZ`; the default carries that scalar through
    /// [`Self::apply_global_phase`].
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn f4(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.sz(qubits)
            .sx(qubits)
            .apply_global_phase(Angle64::QUARTER_TURN, qubits)
    }

    /// Applies the adjoint of the F4 gate (F4†) to the specified qubits.
    ///
    /// F4† performs a reverse cyclic permutation of the Pauli operators.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Pauli Transformation
    /// ```text
    /// X → -Y
    /// Y → -Z
    /// Z → X
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// F4† = 1/2 [[-1-i,  1-i],
    ///           [-1-i, -1+i]]
    /// ```
    /// Equivalently, `F4dg = -i * SZdg * SXdg`; the default carries that scalar
    /// through [`Self::apply_global_phase`].
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn f4dg(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.sxdg(qubits)
            .szdg(qubits)
            .apply_global_phase(-Angle64::QUARTER_TURN, qubits)
    }

    /// Applies a controlled-X (CNOT) operation between qubit pairs.
    ///
    /// The CX gate flips the target qubit if the control qubit is in state |1⟩.
    ///
    /// # Arguments
    /// * `pairs` - Pairs of (control, target) qubit indices: `[(c0, t0), (c1, t1), ...]`
    ///
    /// CX = |0⟩⟨0| ⊗ I + |1⟩⟨1| ⊗ X
    ///
    /// # Pauli Transformation
    /// ```text
    /// XI → XX
    /// IX → IX
    /// ZI → ZI
    /// IZ → ZZ
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// CX = [[1, 0, 0, 0],
    ///       [0, 1, 0, 0],
    ///       [0, 0, 0, 1],
    ///       [0, 0, 1, 0]]
    /// ```
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Pairs must name two distinct qubits. The simulators in this crate panic before
    /// applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    fn cx(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self;

    /// Applies a controlled-Y operation between qubit pairs.
    ///
    /// The CY gate applies a Y operation on the target qubit if the control qubit is in state |1⟩.
    ///
    /// # Arguments
    /// * `pairs` - Pairs of (control, target) qubit indices: `[(c0, t0), (c1, t1), ...]`
    ///
    /// CY = |0⟩⟨0| ⊗ I + |1⟩⟨1| ⊗ Y
    ///
    /// # Pauli Transformation
    /// ```text
    /// XI → XY
    /// IX → ZX
    /// ZI → ZI
    /// IZ → ZZ
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// CY = [[1,  0,  0,  0],
    ///       [0,  1,  0,  0],
    ///       [0,  0,  0, -i],
    ///       [0,  0, +i,  0]]
    /// ```
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// The default implementation panics before applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn cy(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "CY");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        let targets: QubitBuf = pairs.iter().map(|&(_, q2)| q2).collect();
        // CY = (I ⊗ S†) CX (I ⊗ S) because S†XS = Y
        // Circuit order: S† on target, then CX, then S on target
        self.szdg(&targets).cx(pairs).sz(&targets)
    }

    /// Applies a controlled-Z operation between qubit pairs.
    ///
    /// The CZ gate applies a phase of -1 when both qubits are in state |1⟩.
    ///
    /// # Arguments
    /// * `pairs` - Pairs of qubit indices: `[(q0, q1), (q2, q3), ...]`
    ///
    /// CZ = |0⟩⟨0| ⊗ I + |1⟩⟨1| ⊗ Z
    ///
    /// # Pauli Transformation
    /// ```text
    /// XI → XZ
    /// IX → ZX
    /// ZI → ZI
    /// IZ → IZ
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// CZ = [[1,  0,  0,  0],
    ///       [0,  1,  0,  0],
    ///       [0,  0,  1,  0],
    ///       [0,  0,  0, -1]]
    /// ```
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// The default implementation panics before applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn cz(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "CZ");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        let targets: QubitBuf = pairs.iter().map(|&(_, q2)| q2).collect();
        self.h(&targets).cx(pairs).h(&targets)
    }

    /// Applies a square root of XX (SXX) operation between qubit pairs.
    ///
    /// This is the conventional phase-fixed root `((1+i)I + (1-i)XX)/2`.
    ///
    /// # Arguments
    /// * `pairs` - Pairs of qubit indices: `[(q0, q1), (q2, q3), ...]`
    ///
    /// # Pauli Transformation
    /// ```text
    /// XI → XI
    /// IX → IX
    /// ZI → -YX
    /// IZ → -XY
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// SXX = 1/2 [[1+i,   0,   0, 1-i],
    ///              [  0, 1+i, 1-i,   0],
    ///              [  0, 1-i, 1+i,   0],
    ///              [1-i,   0,   0, 1+i]]
    /// ```
    /// The default Clifford decomposition evaluates to this phase-fixed matrix exactly.
    /// See the [`CliffordGateable`] trait-level batched-target precondition.
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// The default implementation panics before applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn sxx(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "SXX");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        let q1s: QubitBuf = pairs.iter().map(|&(q1, _)| q1).collect();
        let q2s: QubitBuf = pairs.iter().map(|&(_, q2)| q2).collect();
        self.sx(&q1s).sx(&q2s).sydg(&q1s).cx(pairs).sy(&q1s)
    }

    /// Applies the adjoint of the square root of XX operation.
    ///
    /// This is the exact adjoint of the conventional phase-fixed SXX.
    ///
    /// # Arguments
    /// * `pairs` - Pairs of qubit indices: `[(q0, q1), (q2, q3), ...]`
    ///
    /// # Pauli Transformation
    /// ```text
    /// XI → XI
    /// IX → IX
    /// ZI → YX
    /// IZ → XY
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// SXX† = 1/2 [[1-i,   0,   0, 1+i],
    ///               [  0, 1-i, 1+i,   0],
    ///               [  0, 1+i, 1-i,   0],
    ///               [1+i,   0,   0, 1-i]]
    /// ```
    /// Multiplying the phase-fixed `SXX` by `XX` swaps its `I` and `XX`
    /// coefficients, producing this adjoint exactly.
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// The default implementation panics before applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn sxxdg(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "SXXDG");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        let q1s: QubitBuf = pairs.iter().map(|&(q1, _)| q1).collect();
        let q2s: QubitBuf = pairs.iter().map(|&(_, q2)| q2).collect();
        self.x(&q1s).x(&q2s).sxx(pairs)
    }

    /// Applies a square root of YY (SYY) operation between qubit pairs.
    ///
    /// This is the conventional phase-fixed root `((1+i)I + (1-i)YY)/2`.
    ///
    /// # Arguments
    /// * `pairs` - Pairs of qubit indices: `[(q0, q1), (q2, q3), ...]`
    ///
    /// # Pauli Transformation
    /// ```text
    /// XI → -ZY
    /// IX → -YZ
    /// ZI → XY
    /// IZ → YX
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// SYY = 1/2 [[ 1+i,   0,   0, -1+i],
    ///              [   0, 1+i, 1-i,    0],
    ///              [   0, 1-i, 1+i,    0],
    ///              [-1+i,   0,   0,  1+i]]
    /// ```
    /// The default is an exact conjugation of the phase-corrected `SXX`.
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// The default implementation panics before applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn syy(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "SYY");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        let q1s: QubitBuf = pairs.iter().map(|&(q1, _)| q1).collect();
        let q2s: QubitBuf = pairs.iter().map(|&(_, q2)| q2).collect();
        self.szdg(&q1s).szdg(&q2s).sxx(pairs).sz(&q1s).sz(&q2s)
    }

    /// Applies the adjoint of the square root of YY operation.
    ///
    /// This is the exact adjoint of the conventional phase-fixed SYY.
    ///
    /// # Arguments
    /// * `pairs` - Pairs of qubit indices: `[(q0, q1), (q2, q3), ...]`
    ///
    /// # Pauli Transformation
    /// ```text
    /// XI → ZY
    /// IX → YZ
    /// ZI → -XY
    /// IZ → -YX
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// SYY† = 1/2 [[ 1-i,   0,   0, -1-i],
    ///               [   0, 1-i, 1+i,    0],
    ///               [   0, 1+i, 1-i,    0],
    ///               [-1-i,   0,   0,  1-i]]
    /// ```
    /// Multiplying the phase-fixed `SYY` by `YY` swaps its `I` and `YY`
    /// coefficients, producing this adjoint exactly.
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// The default implementation panics before applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn syydg(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "SYYDG");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        let q1s: QubitBuf = pairs.iter().map(|&(q1, _)| q1).collect();
        let q2s: QubitBuf = pairs.iter().map(|&(_, q2)| q2).collect();
        self.y(&q1s).y(&q2s).syy(pairs)
    }

    /// Applies a square root of ZZ (SZZ) operation between qubit pairs.
    ///
    /// This is the conventional phase-fixed root `((1+i)I + (1-i)ZZ)/2`.
    ///
    /// # Arguments
    /// * `pairs` - Pairs of qubit indices: `[(q0, q1), (q2, q3), ...]`
    ///
    /// # Pauli Transformation
    /// ```text
    /// XI → YZ
    /// IX → ZY
    /// ZI → ZI
    /// IZ → IZ
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// SZZ = [[1, 0, 0, 0],
    ///        [0, i, 0, 0],
    ///        [0, 0, i, 0],
    ///        [0, 0, 0, 1]]
    /// ```
    /// The default is an exact Hadamard conjugation of the phase-corrected
    /// `SXX`.
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// The default implementation panics before applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn szz(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "SZZ");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        let q1s: QubitBuf = pairs.iter().map(|&(q1, _)| q1).collect();
        let q2s: QubitBuf = pairs.iter().map(|&(_, q2)| q2).collect();
        self.h(&q1s).h(&q2s).sxx(pairs).h(&q1s).h(&q2s)
    }

    /// Applies the adjoint of the square root of ZZ operation.
    ///
    /// This is the exact adjoint of the conventional phase-fixed SZZ.
    ///
    /// # Arguments
    /// * `pairs` - Pairs of qubit indices: `[(q0, q1), (q2, q3), ...]`
    ///
    /// # Pauli Transformation
    /// ```text
    /// XI → -YZ
    /// IX → -ZY
    /// ZI → ZI
    /// IZ → IZ
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// SZZ† = [[1,  0,  0, 0],
    ///         [0, -i,  0, 0],
    ///         [0,  0, -i, 0],
    ///         [0,  0,  0, 1]]
    /// ```
    /// Multiplying the phase-fixed `SZZ` by `ZZ` swaps its `I` and `ZZ`
    /// coefficients, producing this adjoint exactly.
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// The default implementation panics before applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn szzdg(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "SZZDG");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        let q1s: QubitBuf = pairs.iter().map(|&(q1, _)| q1).collect();
        let q2s: QubitBuf = pairs.iter().map(|&(_, q2)| q2).collect();
        self.z(&q1s).z(&q2s).szz(pairs)
    }

    /// Applies the SWAP operation between qubit pairs.
    ///
    /// The SWAP gate exchanges the quantum states of two qubits.
    ///
    /// # Arguments
    /// * `pairs` - Pairs of qubit indices: `[(q0, q1), (q2, q3), ...]`
    ///
    /// # Pauli Transformation
    /// ```text
    /// XI → IX
    /// IX → XI
    /// ZI → IZ
    /// IZ → ZI
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// SWAP = [[1, 0, 0, 0],
    ///         [0, 0, 1, 0],
    ///         [0, 1, 0, 0],
    ///         [0, 0, 0, 1]]
    /// ```
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// The default implementation panics before applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn swap(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "SWAP");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        // For SWAP, we need to apply cx in both directions
        // SWAP = CX(a,b) CX(b,a) CX(a,b)
        let reversed: PairBuf = pairs.iter().map(|&(a, b)| (b, a)).collect();
        self.cx(pairs).cx(&reversed).cx(pairs)
    }

    /// Applies the iSWAP two-qubit Clifford operation.
    ///
    /// The iSWAP gate swaps states with an additional i phase on the swapped states.
    ///
    /// # Arguments
    /// * `pairs` - Pairs of qubit indices: `[(q0, q1), (q2, q3), ...]`
    ///
    /// # Pauli Transformation
    /// ```text
    /// XI → ZY
    /// IX → YZ
    /// ZI → IZ
    /// IZ → ZI
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// iSWAP = [[1, 0,  0,  0],
    ///          [0, 0,  i,  0],
    ///          [0, i,  0,  0],
    ///          [0, 0,  0,  1]]
    /// ```
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// The default implementation panics before applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    fn iswap(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "ISWAP");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        let q1s: QubitBuf = pairs.iter().map(|&(q1, _)| q1).collect();
        let q2s: QubitBuf = pairs.iter().map(|&(_, q2)| q2).collect();
        let reversed: PairBuf = pairs.iter().map(|&(a, b)| (b, a)).collect();
        self.sz(&q1s)
            .sz(&q2s)
            .h(&q1s)
            .cx(pairs)
            .cx(&reversed)
            .h(&q2s)
    }

    /// Applies the G two-qubit Clifford operation.
    ///
    /// G is a symmetric two-qubit operation that implements a particular permutation
    /// of single-qubit Paulis.
    ///
    /// # Arguments
    /// * `pairs` - Pairs of qubit indices: `[(q0, q1), (q2, q3), ...]`
    ///
    /// # Pauli Transformation
    /// ```text
    /// XI → IX
    /// IX → XI
    /// ZI → XZ
    /// IZ → ZX
    /// ```
    ///
    /// # Matrix Representation
    /// ```text
    /// G = 1/2 [[1,  1,  1, -1],
    ///          [1, -1,  1,  1],
    ///          [1,  1, -1,  1],
    ///          [-1, 1,  1,  1]]
    /// ```
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// The default implementation panics before applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn g(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "G");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        let q1s: QubitBuf = pairs.iter().map(|&(q1, _)| q1).collect();
        let q2s: QubitBuf = pairs.iter().map(|&(_, q2)| q2).collect();
        self.cz(pairs).h(&q1s).h(&q2s).cz(pairs)
    }

    /// Applies the inverse (dagger) of the iSWAP gate.
    ///
    /// # Pauli Transformation
    /// ```text
    /// XI → -ZY    (vs iSWAP: XI → +ZY)
    /// IX → -YZ    (vs iSWAP: IX → +YZ)
    /// ZI → IZ     (same as iSWAP)
    /// IZ → ZI     (same as iSWAP)
    /// ```
    ///
    /// # Panics
    /// The default implementation panics before applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn iswapdg(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "ISWAPDG");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        let q1s: QubitBuf = pairs.iter().map(|&(q1, _)| q1).collect();
        let q2s: QubitBuf = pairs.iter().map(|&(_, q2)| q2).collect();
        let reversed: PairBuf = pairs.iter().map(|&(a, b)| (b, a)).collect();
        self.h(&q2s)
            .cx(&reversed)
            .cx(pairs)
            .h(&q1s)
            .szdg(&q2s)
            .szdg(&q1s)
    }

    /// Applies the dagger of the G gate. G is Hermitian (self-inverse), so Gdg = G.
    ///
    /// # Panics
    /// The default implementation panics before applying any gates if a pair repeats a qubit.
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn gdg(&mut self, pairs: &[(QubitId, QubitId)]) -> &mut Self {
        crate::clifford_gateable::validate_distinct_pairs(pairs, "GDG");
        for &(a, b) in pairs {
            self.validate_qubits(&[a, b]);
        }
        self.g(pairs)
    }

    /// Measures the +X Pauli operator, projecting to the measured eigenstate.
    ///
    /// Projects the state into either the |+⟩ or |-⟩ eigenstate based on the
    /// measurement outcome.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `Vec<MeasurementResult>` - One result per qubit containing:
    ///   - `outcome`: true if projected to |-⟩, false if projected to |+⟩
    ///   - `is_deterministic`: true if state was already in an X eigenstate
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn mx(&mut self, qubits: &[QubitId]) -> Vec<MeasurementResult> {
        self.validate_qubits(qubits);
        self.h(qubits);
        let results = self.mz(qubits);
        self.h(qubits);
        results
    }

    /// Measures the -X Pauli operator, projecting to the measured eigenstate.
    ///
    /// Projects the state into either the |+⟩ or |-⟩ eigenstate based on the
    /// measurement outcome.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `Vec<MeasurementResult>` - One result per qubit containing:
    ///   - `outcome`: true if projected to |+⟩, false if projected to |-⟩
    ///   - `is_deterministic`: true if state was already in an X eigenstate
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn mnx(&mut self, qubits: &[QubitId]) -> Vec<MeasurementResult> {
        self.validate_qubits(qubits);
        self.h(qubits).x(qubits);
        let results = self.mz(qubits);
        self.x(qubits).h(qubits);
        results
    }

    /// Measures the +Y Pauli operator, projecting to the measured eigenstate.
    ///
    /// Projects the state into either the |+i⟩ or |-i⟩ eigenstate based on the
    /// measurement outcome.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `Vec<MeasurementResult>` - One result per qubit containing:
    ///   - `outcome`: true if projected to |-i⟩, false if projected to |+i⟩
    ///   - `is_deterministic`: true if state was already in a Y eigenstate
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn my(&mut self, qubits: &[QubitId]) -> Vec<MeasurementResult> {
        self.validate_qubits(qubits);
        self.sx(qubits);
        let results = self.mz(qubits);
        self.sxdg(qubits);
        results
    }

    /// Measures the -Y Pauli operator, projecting to the measured eigenstate.
    ///
    /// Projects the state into either the |+i⟩ or |-i⟩ eigenstate based on the
    /// measurement outcome.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `Vec<MeasurementResult>` - One result per qubit containing:
    ///   - `outcome`: true if projected to |+i⟩, false if projected to |-i⟩
    ///   - `is_deterministic`: true if state was already in a Y eigenstate
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn mny(&mut self, qubits: &[QubitId]) -> Vec<MeasurementResult> {
        self.validate_qubits(qubits);
        self.sxdg(qubits);
        let results = self.mz(qubits);
        self.sx(qubits);
        results
    }

    /// Measures the +Z Pauli operator, projecting to the measured eigenstate.
    ///
    /// Projects the state into either the |0⟩ or |1⟩ eigenstate based on the
    /// measurement outcome. This is the standard computational basis measurement.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `Vec<MeasurementResult>` - One result per qubit containing:
    ///   - `outcome`: true if projected to |1⟩, false if projected to |0⟩
    ///   - `is_deterministic`: true if state was already in a Z eigenstate
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    fn mz(&mut self, qubits: &[QubitId]) -> Vec<MeasurementResult>;

    /// Measures the -Z Pauli operator, projecting to the measured eigenstate.
    ///
    /// Projects the state into either the |0⟩ or |1⟩ eigenstate based on the
    /// measurement outcome.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `Vec<MeasurementResult>` - One result per qubit containing:
    ///   - `outcome`: true if projected to |0⟩, false if projected to |1⟩
    ///   - `is_deterministic`: true if state was already in a Z eigenstate
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn mnz(&mut self, qubits: &[QubitId]) -> Vec<MeasurementResult> {
        self.validate_qubits(qubits);
        self.x(qubits);
        let results = self.mz(qubits);
        self.x(qubits);
        results
    }

    /// Prepares qubits in the +1 eigenstate of the +X operator.
    ///
    /// Equivalent to preparing |+X⟩ = |+⟩ = (|0⟩ + |1⟩)/√2.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn px(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.mpx(qubits);
        self
    }

    /// Prepares qubits in the +1 eigenstate of -X.
    ///
    /// Equivalent to preparing |-X⟩ = |-⟩ = (|0⟩ - |1⟩)/√2.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn pnx(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.mpnx(qubits);
        self
    }

    /// Prepares qubits in the +1 eigenstate of +Y.
    ///
    /// Equivalent to preparing |+Y⟩ = |+i⟩ = (|0⟩ + i|1⟩)/√2.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn py(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.mpy(qubits);
        self
    }

    /// Prepares qubits in the +1 eigenstate of -Y.
    ///
    /// Equivalent to preparing |-Y⟩ = |-i⟩ = (|0⟩ - i|1⟩)/√2.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn pny(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.mpny(qubits);
        self
    }

    /// Prepares qubits in the +1 eigenstate of +Z.
    ///
    /// Equivalent to preparing |+Z⟩ = |0⟩.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn pz(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.mpz(qubits);
        self
    }

    /// Prepares qubits in the +1 eigenstate of -Z.
    ///
    /// Equivalent to preparing |-Z⟩ = |1⟩.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `&mut Self` - Returns the simulator for method chaining.
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn pnz(&mut self, qubits: &[QubitId]) -> &mut Self {
        self.validate_qubits(qubits);
        self.mpnz(qubits);
        self
    }

    /// Both measures +X and prepares the qubits in the |+⟩ state.
    ///
    /// After measurement, this operation always prepares the |+⟩ state regardless of
    /// measurement outcome.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `Vec<MeasurementResult>` - One result per qubit containing:
    ///   - `outcome`: true if Z correction was needed
    ///   - `is_deterministic`: whether the readout was certain before correction
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn mpx(&mut self, qubits: &[QubitId]) -> Vec<MeasurementResult> {
        self.validate_qubits(qubits);
        let results = self.mx(qubits);
        let corrections: QubitBuf = qubits
            .iter()
            .zip(results.iter())
            .filter(|(_, r)| r.outcome)
            .map(|(&q, _)| q)
            .collect();
        if !corrections.is_empty() {
            self.z(&corrections);
        }
        results
    }

    /// Both measures -X and prepares the qubits in the |-⟩ state.
    ///
    /// After measurement, this operation always prepares the |-⟩ state regardless of
    /// measurement outcome.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `Vec<MeasurementResult>` - One result per qubit containing:
    ///   - `outcome`: true if Z correction was needed
    ///   - `is_deterministic`: whether the readout was certain before correction
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn mpnx(&mut self, qubits: &[QubitId]) -> Vec<MeasurementResult> {
        self.validate_qubits(qubits);
        let results = self.mnx(qubits);
        let corrections: QubitBuf = qubits
            .iter()
            .zip(results.iter())
            .filter(|(_, r)| r.outcome)
            .map(|(&q, _)| q)
            .collect();
        if !corrections.is_empty() {
            self.z(&corrections);
        }
        results
    }

    /// Both measures +Y and prepares the qubits in the |+i⟩ state.
    ///
    /// After measurement, this operation always prepares the |+i⟩ state regardless of
    /// measurement outcome.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `Vec<MeasurementResult>` - One result per qubit containing:
    ///   - `outcome`: true if Z correction was needed
    ///   - `is_deterministic`: whether the readout was certain before correction
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn mpy(&mut self, qubits: &[QubitId]) -> Vec<MeasurementResult> {
        self.validate_qubits(qubits);
        let results = self.my(qubits);
        let corrections: QubitBuf = qubits
            .iter()
            .zip(results.iter())
            .filter(|(_, r)| r.outcome)
            .map(|(&q, _)| q)
            .collect();
        if !corrections.is_empty() {
            self.z(&corrections);
        }
        results
    }

    /// Both measures -Y and prepares the qubits in the |-i⟩ state.
    ///
    /// After measurement, this operation always prepares the |-i⟩ state regardless of
    /// measurement outcome.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `Vec<MeasurementResult>` - One result per qubit containing:
    ///   - `outcome`: true if Z correction was needed
    ///   - `is_deterministic`: whether the readout was certain before correction
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn mpny(&mut self, qubits: &[QubitId]) -> Vec<MeasurementResult> {
        self.validate_qubits(qubits);
        let results = self.mny(qubits);
        let corrections: QubitBuf = qubits
            .iter()
            .zip(results.iter())
            .filter(|(_, r)| r.outcome)
            .map(|(&q, _)| q)
            .collect();
        if !corrections.is_empty() {
            self.z(&corrections);
        }
        results
    }

    /// Both measures +Z and prepares the qubits in the |0⟩ state.
    ///
    /// After measurement, this operation always prepares the |0⟩ state regardless of
    /// measurement outcome.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `Vec<MeasurementResult>` - One result per qubit containing:
    ///   - `outcome`: true if X correction was needed
    ///   - `is_deterministic`: whether the readout was certain before correction
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn mpz(&mut self, qubits: &[QubitId]) -> Vec<MeasurementResult> {
        self.validate_qubits(qubits);
        let results = self.mz(qubits);
        let corrections: QubitBuf = qubits
            .iter()
            .zip(results.iter())
            .filter(|(_, r)| r.outcome)
            .map(|(&q, _)| q)
            .collect();
        if !corrections.is_empty() {
            self.x(&corrections);
        }
        results
    }

    /// Both measures -Z and prepares the qubits in the |1⟩ state.
    ///
    /// After measurement, this operation always prepares the |1⟩ state regardless of
    /// measurement outcome.
    ///
    /// # Arguments
    /// * `qubits` - Target qubit indices.
    ///
    /// # Returns
    /// * `Vec<MeasurementResult>` - One result per qubit containing:
    ///   - `outcome`: true if X correction was needed
    ///   - `is_deterministic`: whether the readout was certain before correction
    ///
    /// # Panics
    /// Fixed-register backends panic if any operand is outside their register.
    #[inline]
    fn mpnz(&mut self, qubits: &[QubitId]) -> Vec<MeasurementResult> {
        self.validate_qubits(qubits);
        let results = self.mnz(qubits);
        let corrections: QubitBuf = qubits
            .iter()
            .zip(results.iter())
            .filter(|(_, r)| r.outcome)
            .map(|(&q, _)| q)
            .collect();
        if !corrections.is_empty() {
            self.x(&corrections);
        }
        results
    }
}
