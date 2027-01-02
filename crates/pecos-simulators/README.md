# pecos-simulators

Quantum simulator traits and implementations for PECOS.

## Purpose

Defines simulator traits and provides native Rust quantum simulator implementations.

## Key Traits

- `QuantumSimulator` - Base simulator trait
- `CliffordGateable` - Clifford gate operations
- `ArbitraryRotationGateable` - Rotation gate operations

## Simulators

- `StateVec` - Full state vector simulator
- `DensityMatrix` - Density matrix simulator
- `QuditStateVec` / `QutritStateVec` - Physical multilevel state-vector trajectories
- `QuditDensityMatrix` / `QutritDensityMatrix` - Exact small-system multilevel evolution
- `SparseStab` - Sparse stabilizer simulator
- `SymbolicSparseStab` - Symbolic sparse stabilizer (tracks measurement history)
- `StabilizerTableauSimulator` - Tableau-based stabilizer simulator
- `CoinToss` - Simple coin-flip simulator for testing

## Utilities

- `MeasurementSampler` - Sample from symbolic measurement distributions
- `PauliProp` - Pauli propagation through circuits
- `Gens`, `SymbolicGens` - Generator representations
- `PhaseSign`, `SignAlgebra` - Sign algebra for stabilizer phases

## Qutrit and Qudit Simulation

The generalized simulators use a uniform local dimension. Their qutrit wrappers
fix that dimension to three, use the physical basis `|0>, |1>, |L>`, and are
designed for leakage studies and independent noise-model verification:

```rust
use num_complex::Complex64;
use pecos_simulators::{QutritDensityMatrix, qutrit_leakage_channel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let inv_sqrt_two = 1.0 / 2.0_f64.sqrt();
    let h = [
        Complex64::new(inv_sqrt_two, 0.0),
        Complex64::new(inv_sqrt_two, 0.0),
        Complex64::new(inv_sqrt_two, 0.0),
        Complex64::new(-inv_sqrt_two, 0.0),
    ];

    let mut state = QutritDensityMatrix::with_seed(1, 42)?;
    state
        .apply_embedded_qubit_unitary(0, &h)?
        .apply_kraus(&[0], &qutrit_leakage_channel(0.01)?)?;
    let probabilities = state.outcome_probabilities(0)?;
    println!("{probabilities:?}");
    Ok(())
}
```

Site zero is the least-significant radix digit. In a multi-site operation,
`targets[0]` is likewise the least-significant local-matrix digit. Arbitrary
one- and two-site unitaries can include coherent coupling to leakage levels;
embedded qubit unitaries leave all non-computational levels unchanged.

`QuditStateVec` stores `d^N` amplitudes and samples Kraus trajectories.
`QuditDensityMatrix` stores an exact `d^N` by `d^N` operator and applies Kraus
channels without sampling. The density-matrix backend is therefore intended only
for small reference problems. It provides reduced density matrices and numerical
trace, Hermiticity, and positive-semidefiniteness diagnostics.

Trajectory Kraus samples report both the selected operator and its pre-collapse
probability. Generalized measurement instruments group one or more Kraus
operators into each reported outcome; the state-vector backend samples an
individual pure-state branch while the density-matrix backend retains the exact
conditional mixed state. Joint basis measurements and coarse-grained projective
partitions are also supported on arbitrary target sets.

Constructing a density-matrix simulator from external data validates trace,
Hermiticity, and positive semidefiniteness by default. The `required_memory_bytes`
helpers estimate primary dense storage before construction. Primary state allocations
use fallible reservation, but operations and diagnostics can require comparably sized
temporary buffers, so callers should retain memory headroom beyond that estimate.

State-vector `reset_site` samples a trajectory branch and consumes randomness. The
density-matrix implementation applies the exact reset channel without sampling.

Full measurement reports any local basis level. Computational measurement is
strict: it returns an error when a site has population outside `|0>, |1>`, avoiding
an implicit device-specific rule for assigning leakage to a detector outcome.

## Signed tableau invariant in `DenseStab`

Run `just verus` to check the [shared driver](verification/dense_mz.rs).
Initialization, Clifford gates and measurement use the same
[`valid_dual` predicate](verification/mz_dual.rs). For a nonempty register,
it requires a complete paired symplectic basis, Hermitian phases for
both generator families, zero padding in all planes and matching
row and column views. Each stabilizer anticommutes only with its paired
destabilizer. Commutators with the full set distinguish every Pauli label.

The [initialization proof](verification/dense_initial.rs) starts with
arbitrary contents in correctly sized buffers. Construction and reset
install positive Z stabilizers and positive X destabilizers. Pairing
with these rows reads the two coordinates at each site, which proves
completeness. A zero-qubit register has empty, consistent planes and
no legal gate or measurement site.

The [Clifford proof](verification/dense_clifford.rs) checks the exact
label and phase of every output generator. The unsigned transformations
are involutions that preserve the symplectic pairing. Applying the
inverse to two labels with matching output commutators gives two labels
with matching input commutators, so completeness is preserved. The
imaginary phase bit tracks the parity of X and Z overlaps.

| Direct gate | Change to the stored phase in X-before-Z order |
| --- | --- |
| X, Y, Z | Negate rows that anticommute with the gate. |
| H | Negate once per target with both X and Z. |
| S (`sz`), S† (`szdg`) | Multiply by i or −i on rows with X at the target. |
| CX | Leave the phase unchanged. |
| CZ | Negate rows with X at both sites, including destabilizers. |

The [phase kernel](src/dense_stab/phase.rs) updates both families.
Its [proof](verification/dense_phase.rs) covers carries between phase
bits and both writes when the CZ targets share a row word. For batched
CX, the [two-pass proof](verification/dense_cx_batch.rs) pairs prefixes
of equal length from the stabilizer and destabilizer runs. This recovers
the signed action in gate order without requiring the pairing to hold
halfway through a batch.

The `check_bell` example connects initialization, H, CX and either random
Z branch to a repeated readout without assuming a valid input tableau.

## Clifford circuits in `DenseStab`

The [circuit proof](verification/dense_commands.rs) starts at reset
or at any valid nonempty register. It covers arbitrarily many batches
in the order returned by `TickCircuit`. Each batched command extends
a [history](verification/dense_circuit.rs) of signed states reached by
the verified kernels. No history is stored by the simulator.

- A capacity error anywhere in the circuit leaves the register unchanged.
  A rejected command leaves both the register and the existing results
  unchanged. A later rejection during a run leaves exactly the preceding
  successful prefix in effect.
- Validated, in-range circuits of supported fixed gates, preparations
  and measurements succeed. For each fixed unitary, Verus checks the
  [ordered list of primitive gates and operands](verification/dense_plan.rs).
- On success, the result vector contains exactly the public reads in
  command and operand order, including their determinism flags.
  [MX](#x-and-y-measurement-in-the-original-basis) brackets the Z reads
  with H. MPZ reports the original outcomes
  and applies X to precisely the sites that returned one. PZ and QAlloc
  perform the same correction internally. PX follows it with H. Those
  preparation reads contribute no public results.

Use `just verus` so the [Python adapter](verification/verify_circuit.py)
specializes the Rust bodies of `try_apply_gate`, `CircuitExecutor::run`,
the dispatch matches and the inherited `CliffordGateable` methods.
Running Verus directly on `dense_mz.rs` omits the specialization.
The adapter translates selected iterator operations to verified indexed
loops, drops diagnostics and redundant checks, and translates the known
`Angle64` phase constants to integer multiples of π/4. The proof trusts
that translation, actual tick iteration, the shape facts from
`Gate::validate`, allocation and the simulator's field wiring.
The adapter checks the reset, H, CX, CZ, MZ and phase-update wrappers
against the model, including field order, the short H batches and both
CX paths. It also checks how `mz_forced` uses the same deterministic read.
These source checks flag changes for review. Native tests independently
exercise the public methods.
An arbitrary tape of RNG words supplies the random branches. The
[Born rule proof](#born-rule-for-densestab) connects their high bits to
the probabilities under a fresh uniform word assumption. For rotations,
the driver models recognition with symbolic components and checks admission
before mutation, including on empty batches. It verifies the Rust named
dispatch matches. The composite rotation loops are modeled separately.
Numerical angle recognition and the full rotation-to-primitive mapping
remain outside the theorem.

### Exact Clifford matrices

For all 38 named Cliffords, the [unitary proof](verification/dense_unitary.rs)
multiplies the scheduled primitive matrices in execution order and compares
the result with an [independent target](verification/clifford_matrices.rs).
It also checks the trait defaults for X, Y, Z, SZdg and CZ that
`DenseStab` overrides. Entries use Gaussian integers divided by a power of
√2. Both products with the adjoint must give the identity.

The proof counts every requested global phase in eighth turns. For
example, SY executes Z then H and requests one eighth turn. Verus checks
`exp(iπ/4) H Z = SY` exactly. The count scales with the number of operands
in a batch. This is a per-method contract. The running tableau discards
global phase, which cancels in Pauli conjugation.

### Tensor products on arbitrary registers

The [register proof](verification/dense_tensor.rs) covers any number of
disjoint, in-range operands, including an empty batch. Let T be the tensor
product of one target U per site or ordered pair, with identity on the
remaining wires. The first wire of a pair is the high bit of its local
matrix. The proof allows any placement and order of these operands.

Two calculations establish the result.

- The [chronological model](verification/dense_chronological.rs) starts
  with any basis ket and applies the primitive gates in execution order.
  If A is the resulting operator, b is the operand count and e is the
  requested phase per operand in eighth turns, Verus proves
  `exp(iπ e b/4) A = T` at [every matrix entry](verification/dense_tensor_entries.rs).
  Entrywise equality covers all input states, including entangled states.
- The signed tableau proof starts from any Pauli P with any of the four
  stored phases. It proves `T P = P′ T` for the row P′ produced by the
  scheduled updates. For fixed Clifford commands in the executor, P and
  P′ are the actual rows before and after the recorded interval. This
  holds for every stabilizer and destabilizer. Spectator sites keep their
  labels, even when the row also acts on the targets.

Both arguments use induction on the batch length. The
[split](verification/dense_split.rs) checks for interactions across the
chosen operand and the rest of the register. The [layer proof](verification/dense_blocks.rs)
establishes this split for every named decomposition. The scalar in the
matrix statement is the trait request. The executor records the signed
effects of each command and discards global phase.

The [matrix tests](tests/dense_rotation_matches_simulator_exactly.rs)
check the exact catalog against public PECOS matrices and exercise the
trait defaults on three and five qubits. The [tableau tests](tests/dense_collapse.rs)
check direct gates and random Z measurements on all 11,520 signed
two-qubit tableaux in eight layouts. For `DenseStab`, they compare
the images of every signed nonidentity two-qubit Pauli with canonical
matrices for all 38 named Cliffords. They also check these gates
against explicit tensor products on six wires of an entangled 129-qubit
register. The [circuit tests](tests/dense_circuit.rs) cover rotations,
spilled batches, errors and qubit reuse.

## Batched Hadamards in `DenseStab`

Hadamard conjugation exchanges X and Z and negates Y. For each target,
the [column update](src/dense_stab/h.rs) swaps the X and Z columns and
toggles the minus bit on precisely the generators with both bits set.
The imaginary phase bit stays unchanged.

The public API requires distinct targets. Use `try_apply_gate` to check
a batch before dispatch. `DenseStab` runs its existing register bounds
checks before writing either generator set. It preserves input order and
needs no sorting or scratch allocation.

Consecutive targets in the same 64-qubit word share one pass over the
generator rows. During the batch, the mask identifies swaps already made
in the columns but still pending in the rows. The kernel writes those
rows when the next target changes words or the batch ends.

Run `just verus` to check the [Hadamard proof](verification/dense_h.rs)
through the dense CX driver. Verus checks the production batch loop for
one generator set, including mask accumulation, word boundaries, sign
updates and bounds on unchecked row accesses. The reference rule swaps a
site if it occurs an odd number of times and flips the sign once for each
target with Y in the original generator. This also covers cancellation
inside the kernel if a target repeats.

The proof assumes valid targets and correctly sized buffers. It models
`QubitId` by its single `usize` field. For any site where the input row
and column agree, the two outputs agree. The Rust test
`h_preserves_dual_views_and_signed_paulis` checks public dispatch and
field selection for both generator sets with distinct unsorted targets,
including returns to earlier words, untouched sites and padding.

To compare individual gates and pairs within and across packed words, run
`cargo bench --locked -p benchmarks --bench benchmarks -- 'DenseStab H/'`.
Each iteration applies one batch. The same-word pair uses sites 0 and 1,
and the cross-word pair uses 63 and 64 for registers of at least 65 qubits.

For a circuit-level comparison that includes X preparation and readout, run
`cargo bench --locked -p benchmarks --bench benchmarks -- 'CPU Stabilizer Comparison/DenseStab/rotated_x_d'`.

## Verifying dense CX updates

Run `just verus` from the repository root with the toolchain pinned in the
[Verus workflow](../../.github/workflows/verus.yml). The
[CX module](verification/dense_cx.rs) checks both production kernels
against the same column XOR specification and relates the resulting
Pauli labels to CX conjugation on computational basis states.

For distinct control and target qubits in a register of size `n`, each plane
has `n` columns of `ceil(n / 64)` words. CX adds the control X column into the
target X column and the target Z column into the control Z column by XOR.
The stored phase applies to X factors followed by Z factors. In this
convention CX leaves that phase unchanged, including when X and Z overlap.

### Dual layout

`DenseStab` stores each plane by generator and by qubit. For every set
bit in a source column word, the [CX kernel](src/dense_stab/cx.rs) toggles
the destination bit in the corresponding row. It also XORs the complete
columns. A set padding bit could select an unallocated row.

The [dual-layout proof](verification/dense_rows.rs) assumes correctly sized
buffers, distinct in-range operands, agreement of both views and zero
column padding. It checks termination, index bounds, both directions of
the X and Z updates and the exact contents of every row and column word.
The views still agree and column padding stays zero, so the next CX can
use a just-written column as its source.

For columns of 5–15 words, AVX2 builds give the compiler a constant loop
length to help it vectorize the XOR. Verus checks both dispatch choices
against the same contract on every host. This covers the Rust source and
assumes correct code generation. The [random measurement proof](#random-z-measurement)
covers the separate row XOR used during collapse.

The `cx_preserves_dual_views` test checks public dispatch, both generator
sets and phase storage. It derives both expected layouts from input rows
alone, including for dependent pairs in one batch.

### Column-only layout

For `DenseStabColOnly`, Verus checks index bounds, the exact column updates
and every untouched word. It connects each bit to the action on computational
basis states and checks preservation of zero padding and the symplectic
pairing. The proof assumes the allocated shape and valid operands.
The `col_only_cx_matches_row_tableaux` test checks public dispatch and phases.

### Benchmarking dense CX updates

Run either command from the repository root to compare single-pair calls
with batched dispatch on the same backend.

```sh
cargo bench -p benchmarks --bench benchmarks -- 'DenseStab CX'
cargo bench -p benchmarks --bench benchmarks -- 'DenseStabColOnly CX'
```

Each iteration applies the same ordered layer of disjoint pairs, matching
each qubit in the first half of the register with its partner in the second
half. Repeating the layer alternates between two sparse tableaux. Setup
stays outside the timed loop. Throughput counts qubit pairs per second.

Repeat with `RUSTFLAGS="-C target-cpu=native"` to check host-specific code
generation. The 256/320 and 960/1,024 cases straddle the 4/5 and 15/16
word boundaries. Use a filter such as `'DenseStab CX batch/2048$'` to
isolate a single size and call pattern.

## Pauli measurement in `DenseStab` and `DenseStabColOnly`

### Born rule for `DenseStab`

For every Z read in a checked history, the
[measurement theorem](verification/dense_born.rs) covers any nonempty
register and arbitrary entanglement with unmeasured qubits. For input ket
`f`, let `P_b` keep just the basis strings with bit `b` at the measured site.
Both outcome probabilities satisfy `p_b = ‖P_b f‖² / ‖f‖²`. The reported
outcome has positive probability. The [normalized output](verification/dense_posterior.rs)
satisfies `ρ′ = P_b ρ P_b / p_b` at every matrix entry, including coherences
between different strings retained by the projection.

- The [existence proof](verification/dense_ket_exists.rs) constructs a
  nonzero complex ket fixed by every signed stabilizer of any sound tableau.
  The [uniqueness proof](verification/dense_ray.rs) shows that all such
  kets represent the same physical state. Both use the
  [Pauli action](verification/dense_pauli_action.rs) of the register theorem.
- On a fixed read, the [signed product](verification/dense_signed_product.rs)
  connects the packed phase to the full operator `(-1)^b Z_q`. This forces
  every amplitude for the other bit to vanish. The tableau stays unchanged.
- On a random read, the pivot permutes the basis strings of one branch
  onto those of the other with equal squared amplitudes. The
  [norm proof](verification/dense_norm.rs) sums over all strings, giving
  each branch probability 1/2. The new pivot fixes the projected ket.
  The remaining updated rows commute with the projector and fix that ket too.

The [sampling proof](verification/dense_sample.rs) checks that each
random read consumes one word and each fixed read consumes none. Pairing
each `u32` with its high-bit complement gives one of each random outcome.
For a sequence of MZ results with `r` random reads, the product of the
conditional probabilities is `2^(-r)`, exactly the squared norm ratio for
the successive projections. This includes empty batches and repeated
reads of a site across calls. Targets within a single public batch must
be distinct.
The public result slices cover the whole MZ or MeasureFree command, the
Z reads between the H gates in MX, and the reads before correction in MPZ.

Sampling assumes fresh, conditionally uniform RNG words. The checked
caller uses a tape with enough words for the batch. The verifier's
empty-tape fallback and forced choices have only a conditional state
interpretation. The [adapter](verification/verify_circuit.py) checks the
production sign test, measurement branches and result wiring against the
modeled wrappers. Source translation, RNG quality and code generation
remain trusted. The proofs add no runtime state vector or RNG overhead.

Run `cargo test --locked -p pecos-simulators --test dense_born` for the
[independent state-vector checks](tests/dense_born.rs). They compare the
signed output with normalized projections on five active qubits, including
an embedding into 129 qubits, and test the exact sign-bit boundary with
scripted RNG words.

### X and Y measurement in the original basis

The [public measurement proof](verification/dense_xy_public.rs) checks
`DenseStab::mx` and `DenseStab::my` as implemented by `CliffordGateable`.
It also covers an MX command's complete interval and result slice in the
executor. The executor has no MY command. The register can have any
positive width. The trait requires distinct, in-range targets within a
batch. Empty batches and repeated calls are covered.

For observable `A = X_q` or `Y_q`, outcome `b` selects
`P_b = (I + (-1)^b A) / 2`. The +1 outcome is `false`, so Y measurement
of `(|0⟩ + i|1⟩)/√2` returns `false` deterministically. The
[original-basis theorem](verification/dense_xy.rs) uses the input ket
and these projectors to compute both probabilities after every prefix.
For the product `P` of the returned projectors, the joint probability
is `p = ‖P f‖² / ‖f‖²`. After the last gate of the method, the
[output density matrix](verification/dense_xy_density.rs) equals
`P ρ P† / p` at every entry.

The proof follows [the recorded frames](verification/dense_basis_history.rs).
X uses H before and after the reads. Y uses SX before and SX† after.
The [local identities](verification/dense_basis_action.rs) account for
the sign in `H Y H = -Y` and show that the forward change sends each
projector to the corresponding Z projector. The proof uses H times a
global phase to keep the complex coefficients rational. The return
rotation cancels that phase. Verus verifies the
[signed row updates](verification/dense_basis_rows.rs),
[norm preservation](verification/dense_basis_norm.rs) and
[composition on disjoint sites](verification/dense_basis_layers.rs).
Only the intermediate Z reads consume random words, under the same
sampling assumption as above.

The [native tests](tests/dense_born.rs) form projectors directly from
the X and Y eigenkets. They check the signed output after every batch
prefix on a 129-qubit register and exercise both signs of Y. On a Bell
pair, the X results agree and the Y results are opposite.

### Joint outcomes and final states of interleaved circuits

The [end-to-end theorem](verification/dense_end_to_end.rs) covers any
finite sequence of the supported fixed Clifford commands, preparations
and measurements above. It checks the extracted `CircuitExecutor::run`
on any valid nonempty `DenseStab` register. The input can be entangled
and need not be fresh. A second theorem includes explicit reset from
dirty storage. Both require validated, in-range commands.

The [reference interpreter](verification/dense_evolution.rs) takes an
input ket, the [compiled commands](verification/dense_program.rs) and
the high bits of the random words. It computes each measurement from
the two projected norms. Verus checks the exact results, determinism
flags, unused bits and final signed state against the executor. The
[gate proof](verification/dense_state_gates.rs) works on all amplitudes
together. Its phase convention for H has no effect on density matrices.

For a complete history `h`, let `g_h` be the result of applying the
ordered unitaries, unnormalized projections and corrections to `f`.
The [history proof](verification/dense_trajectory.rs) gives
`p_h = ‖g_h‖² / ‖f‖²`, the product of the conditional probabilities.
The final density is `ρ_h = g_h g_h† / ‖g_h‖²` for every realized history.
An impossible prefix contributes zero, with no posterior required.

A caller can observe a whole result string or any event `E` defined on
the returned results. The [joint law](verification/dense_ensemble.rs)
sums over all compatible histories, including hidden preparation reads.

- `Pr(E) = Σ_{h in E} p_h`. The total probability is one.
- For `Pr(E) > 0`, the conditional final state is
  `Σ_{h in E} p_h ρ_h / Pr(E)`, entry by entry.

For example, after PZ on one half of a Bell pair, the other half is a
mixture of zero and one. Its subsequent Z read has a deterministic flag
on both branches, yet each public value has probability one half.
Multiplying only the reported probabilities would miss this randomness.

The [sampling proof](verification/dense_distribution.rs) averages over
independent fair high bits. One word per possible read, including hidden
reads, suffices. The [Verus harness](verification/dense_experiment.rs)
constructs a family of executor histories for all such tapes by induction.
It adds no enumeration to the simulator. The proof assumes successful
allocation and the adapter boundaries above. It does not establish RNG
quality or numerical rotation recognition.

The [native checks](tests/dense_born.rs) enumerate all 16 random paths
of an interleaved circuit on a 129-qubit register. They check the eight
visible result strings, signed stabilizers of each final ket and the
cancellation of opposite YX correlations after hiding a preparation read.

### Adaptive Clifford circuits

Use [`run_adaptive(&mut sim, &dag)`](src/circuit_executor/adaptive.rs)
when later commands depend on earlier outcomes. It runs a `DagCircuit`
on the current quantum state. The backend must report absolute outcomes.
Pauli trackers report relative flips and injection counters return placeholders,
so the executor rejects them before running the DAG.
Each call starts with a zero-filled classical register
and returns both `measurements` in execution order and `classical_bits`
in register order. The fixed `TickCircuit` executor is unchanged.

- Gates run in `insertion_stable_topological_order()`. Quantum dependencies
  come first and insertion order breaks ties. Place a producer before
  its consumer in this order. Classical metadata does not add DAG edges.
- Use `set_measurement_target(node, bit)` to store a single result.
  A batch with multiple results can still be read into the log. Split it
  into separate nodes to assign each result to a classical bit.
- Use `set_condition(node, bit, value)` to select a whole command on
  either value. The test reads the latest bit before execution. A
  measurement may overwrite its own guard. A skipped node changes
  neither the state nor the logs and consumes no random words.
- Preflight checks the entire plan, including skipped nodes, before
  mutation. Only the fixed Clifford commands above are supported.
  The register needs one entry per classical bit, including unused indices.
  A failed reservation returns an error before the first gate runs.

For `DenseStab`, the [adaptive proof](verification/dense_adaptive.rs)
connects the extracted Rust loop and [classical updates](verification/dense_control.rs)
to a state-vector interpreter. The same joint law applies to any event
on the variable-length measurement log and final classical bits.
The proof also reconstructs the classical register at each command
boundary from the public outcome bits alone. Appending arbitrary future
outcomes cannot change an earlier decision.
A skipped measurement creates no branch in the Born sum. An enabled
preparation includes its hidden reads. The theorem allows any finite
number of guards, repeated measurements, writes and reuses of a bit.
It trusts the DAG ordering and metadata accessors, as well as the
adapter and RNG assumptions above. Loops and arbitrary classical
expressions are outside this single-bit interface.

The [tests](tests/dense_born.rs) teleport half of an entangled state
across a packed word boundary and check the relative phase for each
of the four Bell outcomes. A second circuit uses one, two or three
random bits on different paths. Its three public histories have weights
1/2, 1/4 and 1/4, including a path with an unreported preparation read.

### Deferred Pauli corrections

Use [`run_adaptive_deferred(&mut sim, &dag)`](src/circuit_executor/adaptive.rs)
on a `DenseStab` to defer enabled X, Y and Z nodes. The executor starts
with an empty frame and applies the remaining corrections once, just
before returning. Measurements and preparations operate directly on the
framed state. A skipped reset leaves the frame alone. Internal gates in
Clifford decompositions run as usual.

The [frame](src/dense_stab/frame.rs) uses two packed bits per qubit,
one for each paired generator. A bit is set when the pending Pauli
anticommutes with that generator. Conjugating both by the same Clifford
preserves the bit, even when a CX spreads a correction across wires.
The [readout](src/dense_stab/frame/read.rs) flips a measurement bit
when the pending Pauli anticommutes with the observable. For a random
read the executor draws the logical bit first and selects the corresponding
raw branch. It updates both masks as the pivot changes. For example, if
X is pending on the measured half of a Bell pair and the logical Z
result is one, the raw pair collapses to |00⟩. The pending X turns the
measured wire into |1⟩ and its partner stays |0⟩. Repeating the read
returns one without a new draw. A reset queues X from the logical result.

This implementation does not claim a speedup over direct sign updates.

The [equivalence proof](verification/dense_deferred.rs) checks the eager
and deferred loops on the same initial signed state and random high bits.
They agree on preflight, measurement outcomes and determinism flags,
classical bits, unused high bits and the final density matrix. The
[decoder proof](verification/dense_frame_decode.rs) relates the raw and
logical Born weights and the projected amplitudes. The
[collapse proof](verification/dense_frame_collapse.rs) checks that changing
the masks preserves the pending Pauli on the new generator basis.
The same adaptive scope and trust assumptions apply.

### Joint Pauli-product measurements

Use [`DenseStab::measure_pauli_product`](src/dense_stab/frame/product.rs)
for one signed `PauliString`. For example, measuring `Z0 Z1` on two
|+⟩ states leaves a coherent even or odd Bell pair. A subsequent
`X0 X1` check returns +1 in either case.

```rust
use pecos_core::{PauliString, QubitId};
use pecos_simulators::{CliffordGateable, DenseStab};

let mut sim = DenseStab::new(2);
sim.h(&[QubitId(0), QubitId(1)]);
let zz = PauliString::zs(&[0, 1]);
let xx = PauliString::xs(&[0, 1]);
let results = sim.measure_pauli_products_with_frame(
    &PauliString::x(1), &[zz.clone(), xx, zz],
).unwrap();
assert!(!results[0].is_deterministic);
assert!(results[1].is_deterministic && !results[1].outcome);
assert!(results[2].is_deterministic && results[2].outcome == results[0].outcome);
```

The batch takes a physical Pauli correction, keeps it pending through the
entire slice, then applies it once. Checks execute in order, so overlapping
noncommuting checks can change later results. The correction's global
phase is irrelevant. Each check must have real sign. A result of `false`
means eigenvalue +1 and `true` means −1. Changing the sign of a check
swaps the returned bit for the same random tape. Signed identities
consume no randomness. A bad check rejects the batch before any change.

The [proof](verification/dense_product_run.rs) connects the ordered
measurements to full-register projectors, their joint weight and the
final state. These entry points are specific to `DenseStab` and leave
the DAG gate set unchanged.

### Repeated syndrome extraction

[`DenseStab::extract_syndrome_rounds`](src/dense_stab/frame/product/syndrome.rs)
uses one extra qubit in |0⟩. Each correction starts one round of the
same ordered checks. Pass an identity for a round without a correction.
For example, an X on the middle qubit of a three-qubit repetition code
flips both adjacent Z parities until the next X cancels it.

```rust
use pecos_core::{PauliString, QubitId};
use pecos_simulators::DenseStab;

let mut sim = DenseStab::new(4);
let checks = [PauliString::zs(&[0, 1]), PauliString::zs(&[1, 2])];
let rounds = [PauliString::x(1), PauliString::identity(), PauliString::x(1)];
let log = sim.extract_syndrome_rounds(QubitId(3), &checks, &rounds).unwrap();
for (row, expected) in log.iter().zip([true, true, false]) {
    assert!(row.iter().all(|bit| bit.is_deterministic && bit.outcome == expected));
}
```

The ancilla must be separate from all checks and corrections. A dirty
ancilla, even one entangled with the data, is rejected without collapse
or a random draw. One frame holds resets and corrections until the call
returns with the ancilla in |0⟩. An empty list of checks still applies
the corrections. An empty list of corrections runs zero rounds.

The [equivalence proof](verification/dense_syndrome_rounds.rs) compares
this serial circuit with calling `measure_pauli_products_with_frame`
once per round, leaving the extra qubit idle. Matching random words give
the same signed results, determinism flags, remaining words and final
quantum state, including for noncommuting checks. For each check that
commutes with all the others, [later readings](verification/dense_syndrome_repeat.rs)
are deterministic and flip exactly when the intervening correction
anticommutes with that check.

### Noisy syndrome extraction

[`DenseStab::extract_noisy_syndrome_rounds`](src/dense_stab/noisy.rs)
takes the same checks, ancilla and corrections plus one row of
[`SyndromeFaults`](src/dense_stab/syndrome_faults.rs) per round.
Each check gets its own list of Pauli insertions and a readout flip.
You can also use `SyndromeEffect::compile` to inspect the effects
without allocating a tableau. It reserves one error label per wire
and returns an error if that reservation fails.

For example, an X on the ancilla midway through measuring XXXX
propagates to the last two targets. This is often called a hook error.

```rust
use pecos_core::{PauliString, QubitId};
use pecos_simulators::{SyndromeEffect, SyndromeFaults};

let checks = [PauliString::xs(&[0, 1, 2, 3]), PauliString::zs(&[0, 2])];
let mut hook = SyndromeFaults::default();
// Slot 3 follows H and the controlled gates on wires 3 and 2.
hook.paulis = vec![PauliString::identity(); 4];
hook.paulis[3] = PauliString::x(4);
let faults = [vec![hook, SyndromeFaults::default()]];
let effect = SyndromeEffect::compile(5, QubitId(4), &checks, &faults).unwrap();
assert_eq!(effect.data_error(), PauliString::xs(&[0, 1]));
assert_eq!(effect.flips[0], [false, true]);
```

Slot zero comes before the opening H. Each later slot follows one
primitive gate. Visit nonidentity sites in descending index order.
X and Z each take one controlled gate. Y takes S† on the data, CX
from the ancilla, then S on the data. The final slot follows the
closing H. Trailing slots default to identity. A fault can act on
several wires, including idle data and the ancilla.

A readout flip changes just the record. Reset uses the physical bit.
To model a failed reset, insert an ancilla X in the next input slot.
The last reset is ideal. The caller supplies a realized fault history.
The simulator draws only the ideal measurement randomness, then
applies the compiled flips and residual data Pauli. The [proof](verification/dense_noise_path.rs)
equates branch probabilities and final states with physical fault
insertion for each history. Direct sampling of noisy outcomes can
select a different branch for the same seed.

### Deterministic Z measurement

For a valid pure stabilizer tableau and a qubit in the register,
both `DenseStab` and `DenseStabColOnly` first check the stabilizer X column.
A set bit means a stabilizer anticommutes with Z on this qubit. Both
outcomes are possible, even if exactly one destabilizer has X there.
The forced API then takes the requested branch and a repeat measurement
gives that outcome deterministically.

Otherwise, the outcome is fixed. The destabilizer X column selects
**stabilizers** by index. Each bit gives the commutation of the measured
Z with one destabilizer and therefore the coefficient of its paired
stabilizer. Their product is Z on the measured qubit, up to a sign.
Return `true` for the negative sign and `false` for the positive sign.
Both `mz` and `mz_forced` report a deterministic result, preserve the
tableau and consume no randomness. A conflicting forced outcome has
no effect.

With a single selected generator, that generator is already signed Z.
Its minus bit suffices, even when its index differs from the qubit.
With several, use the full product. In the X-before-Z convention, two
stored factors of i give a minus, as does each crossing of Z with X.
For example, the product of Y on a control and Y on that control times
Z on the target is positive Z on the target. Dropping just one of these
phase contributions reverses the result.

Run `just verus` to check the
[shared shortcut and column-only product](src/dense_stab_variants/mz.rs).
The [proof](verification/dense_mz.rs) checks that the shortcut returns
a sign exactly when the mask has one set bit and reads the corresponding
minus bit. For the general product, it models applying the selected
generators to |0…0⟩ in increasing index order. Each Z contributes a
sign from the incoming basis bit before X flips it. The reference
adds the phase of each selected generator separately. Verus checks
that counting the selected minus and i bits by word gives the same
phase. With correctly sized planes, the column-only helper returns the high bit
of the phase exponent modulo four. For a product equal to ±Z, this
is the exact sign.

`DenseStab` computes the [full product from packed rows](src/dense_stab/fixed.rs).
It XORs minus signs and crossing words together before counting bits
once. It counts factors of i separately because each pair adds a minus.
The [row proof](verification/mz_rows.rs) checks the high phase bit against
a model that counts every crossing before updating the accumulated X bits.
It assumes the selected rows fit in the supplied planes and the caller
zeroes the accumulator.

The [selection proof](verification/mz_selection.rs) connects the shared
shortcut and column-only product to the tableau. It assumes that the
stabilizers commute, each stabilizer anticommutes with exactly its paired
destabilizer, and the commutation pattern against all rows distinguishes
Pauli labels up to sign. Under these assumptions, a padded mask produces
the label of Z on the target **if and only if** the stabilizer X column
is zero and the mask equals the destabilizer X column.

Both layouts call the same [measurement scan](src/dense_stab_variants/mz_scan.rs).
Verus checks the four-word loop and its tail for arbitrary slice lengths.
Given a valid tableau, qubit and column width, `check_dispatch` proves
that the scan returns the exact destabilizer X column when the outcome
is fixed. Otherwise it returns `None` and no padded selection of
stabilizers has the target Z label.

For Hermitian stabilizers the proof also derives that the selected
product has real phase and that the shortcut, when applicable, gives
the same sign as the full product.

The [layout proof](verification/mz_layouts.rs) assumes the packed X and Z
rows are transposes of the corresponding columns, with zero row padding.
For the same padded selection and sign bits, it proves the two models
agree on the accumulated X bits and phase modulo four after each word
of generators. This includes a partially filled final word. The
verification caller `check_layouts` combines this result with the
selection proof and checks that both production kernels return the same
sign for deterministic Z measurement.

The same file checks a two-qubit example with stabilizers YI and ±YZ.
The first qubit gives a random result despite having a single set bit
in its destabilizer X column. Measuring the second selects both
generators. Their product is ±IZ, so the result must follow the second
generator’s sign. The example has no preconditions and fails verification
if the shared input contract excludes either case.

The shared [transpose predicate](verification/dense_views.rs) requires
agreement on live entries and zero row padding. Otherwise two unused
bits can add a crossing in the last packed word. The signed tableau
invariant includes both the transpose and zero column padding. The
caller must still pass the correct planes, width and valid qubit to the
scan, and clear the scratch buffer before the row product.

The [Kani harnesses](verification/dense_mz_scan.rs) independently check
the scan against a word-by-word reference for lengths from 0 through 32
words (up to 2,048 qubits), including arbitrary padding bits. They also
check the branch and every returned word for any of three adjacent
eight-word columns with arbitrary contents in both X planes. Run them
from the repository root with the Kani version pinned in the
[workflow](../../.github/workflows/kani.yml).

```sh
kani crates/pecos-simulators/verification/dense_mz_scan.rs --output-format terse
```

The `dense_mz_` tests exercise selection, phases, scratch reuse and
dispatch. The `col_only_mz_` tests cover additional column-only behavior.
The [GHZ test](tests/dense_measurement.rs) forces both branches and checks
the resulting X parity across packed word boundaries. Run it with
`cargo test --locked -p pecos-simulators --test dense_measurement`.
Run `just miri-setup` and `just miri` to exercise these public calls and
the input guards under Miri. The [syndrome tests](tests/dense_born/noisy.rs)
in this run exercise ancilla reuse, hook propagation, readout errors and
invalid histories. The [circuit tests](tests/dense_circuit.rs)
pass a single tableau from deferred feedback through joint Pauli checks
to eager Bell decoding across a packed word boundary. Miri covers the
executed paths on the selected target. Keep native tests for SIMD code.

### Random Z measurement

An anticommuting stabilizer serves as the pivot. Its old row becomes the
paired destabilizer, and signed Z on the measured qubit replaces it. In
X-before-Z storage, +Y has an explicit factor of i. The copied row must
keep that bit even though the new Z row has none.

`just verus` checks the [phase transfer](src/dense_stab/pivot.rs) shared
by `DenseStab` and the four single-layout variants. For an in-bounds pivot
it copies both old phase bits, sets the new minus bit to the outcome,
clears the new i bit and preserves every other bit, including padding.

Other destabilizers with X on the measured site are multiplied by the
old pivot. For example, (+YZ)(+XX) = +ZY. In the X-before-Z convention
the result still needs a factor of i. Verus checks the packed phase
update against addition of phase exponents modulo four. A selected row
adds the pivot phase and two quarter turns for odd crossing parity.
Unselected rows retain their phases.

`DenseStab` and `DenseStabColOnly` share a verified calculation
of the crossing parity. For each selected row it XORs the **old**
destination X bits at the supplied pivot Z sites. A positive X-only
pivot needs no phase update. The other layouts compute the parity in
their own row loops.
The `random_mz_` tests exercise that wiring and the exported Y phase.

Both dense layouts use the same
[pivot selector](src/dense_stab_variants/mz_pivot.rs). Given a valid site,
correctly sized planes and a nonempty, zero-padded stabilizer X column,
the [selection rule](verification/mz_pivot.rs) picks an anticommuting
row with the fewest X plus Z positions, counting Y twice. The lowest
index wins ties. A lone candidate needs no score. A score of one is
already minimal. The [packed cost proof](verification/mz_score.rs)
shows that counting bits of the transposed rows in `DenseStab` gives
the same score as scanning live columns in `DenseStabColOnly`.

#### Dual layout

The [production kernel](src/dense_stab/collapse.rs) first removes stale
support of the old paired destabilizer from the columns. It collects
the original stabilizer pivot's X and Z sites in two reusable buffers.
Both passes use these lists. The first updates the destabilizers and
copies the pivot into its paired row. The second reads that copy while
updating the stabilizers. This ordering gives each row XOR a disjoint
source and destination.

Each pass takes a snapshot of its measured X column. The signed products
and row XORs exclude the pivot. The column XORs include it, so the cleared
destabilizer lane receives the old support and the stabilizer lane cancels
itself. The kernel then installs signed Z in both views.

The [dual-layout proof](verification/mz_dual.rs) verifies the branch
test, site collection, clearing, mask traversal, signed products, pivot
transfer and replacement. It establishes the word updates required by
the [transpose proof](verification/mz_collapse_rows.rs) on all four planes.
The caller `check_measurement` runs the branch test again after collapse
and checks the outcome with both deterministic products.

The [row XOR](src/dense_stab/xor.rs) uses safe Rust for the one- and
two-word cases, four-word blocks and scalar tail. Verus checks every
destination word for arbitrary equal-length slices. The compiler can
vectorize the same source on different targets. The proof assumes
correct compiler and CPU behavior. CI also runs a
[native test](verification/dense_xor.rs) with optimization enabled on
widths 0 through 257, varying slice offsets and checking guard words.

`random_mz_replaces_pivot_in_both_views` checks pivot rows 127 and 128
on either side of a word boundary. `random_mz_vector_blocks_and_tails`
forces both outcomes with a signed Y product spanning every word. It
checks exact cancellation in both row families, all four transposes,
padding and repeatability through widths of 17 words.

#### Column-only layout

The column-only implementation copies the pivot while collecting its
X and Z sites. Verus checks each plane separately. The paired
destabilizer gets every pivot bit, including zeros. All other rows and
padding keep their old bits. Each site list contains exactly the set
positions in ascending order, even when the scratch buffer held sites
from a previous measurement.

The column-only implementation uses the same packed product for both
stabilizers and destabilizers. Before each product, `other_rows` snapshots
the measured X column into reusable scratch space. Verus checks that
the mask clears only the pivot bit and the return value reports
whether any rows remain selected. The caller skips empty masks.
Excluding the pivot protects both the old stabilizer and its newly
copied destabilizer.

Given the mask, pivot phase and duplicate-free site lists within the
planes, Verus checks `multiply_selected` against the signed product.
The phase calculation uses the original X plane, even for a pivot Y.
At each listed X or Z site the corresponding plane is XORed with the
mask. All other sites and unselected rows, including zero-padded lanes,
keep their bits. The copy proof establishes the bounds and uniqueness
of each site list. The `col_only_mz_cancels_signed_y_on_multiple_stabilizers`
test checks both outcomes with selected rows spanning three words.

### Validity after random collapse

The [preservation theorem](verification/mz_collapse.rs) covers either
outcome and any stabilizer pivot that anticommutes with Z on the measured
qubit. A valid input has correctly sized, zero-padded planes and a complete
basis of Hermitian generators. Stabilizers commute with each other, as do
destabilizers. Each stabilizer anticommutes with exactly its paired
destabilizer. Completeness means the commutators with all rows distinguish
any two different Pauli labels.

The theorem preserves all these properties. For completeness, the old
pivot survives as a destabilizer, so the commutators with the surviving
old rows can be recovered. The new Z distinguishes the two possibilities
left by retiring the old paired destabilizer. The proof also derives
an empty stabilizer X column and exactly one selected destabilizer at
the measured site. Its partner is Z with the requested sign.

For `DenseStabColOnly`, Verus checks the [production kernel](src/dense_stab_variants/collapse.rs)
from pivot selection through both signed products, sparse clearing and
installation of the new pivot. The [packed proof](verification/mz_packed.rs)
derives the signed collapse rule from those operations. Its caller
`check_collapse_and_repeat` applies the deterministic sign helpers to the
output and proves that an immediate repeat returns the chosen outcome.
`check_plus` exercises both layouts on a concrete one-qubit |+⟩ input.

Both layouts require correctly sized buffers, an in-range site, a valid
tableau and a branch outcome. The dual layout also requires matching row
and column views. Both collapse kernels require a nonempty stabilizer X
column. Verus checks the branch test shared by both layouts for every
column length, and Kani checks it independently within the bounds
described above. The initialization and gate preservation proofs apply
to `DenseStab`. The column-only layout still assumes a valid input.
The [Born rule proof](#born-rule-for-densestab) connects the conditional
update to probabilities for the dual layout. The
[two-qubit test](tests/dense_collapse.rs) exercises both public forced
measurement paths on all 11,520 signed tableaux. It composes Pauli
operators on computational basis states to check the exact signed rows
and verifies repeatability for both branches of every random Z measurement.
The same file checks the signed collapse rule on random 70-qubit tableaux,
where rows and columns cross 32-bit and 64-bit word boundaries. Both tests
also cover the other layouts, which have no collapse proof.
Run `cargo test --locked -p pecos-simulators --test dense_collapse`.

### Benchmarking deterministic Z measurement

```sh
cargo bench -p benchmarks --bench benchmarks -- 'DenseStabColOnly fixed MZ'
cargo bench -p benchmarks --bench benchmarks -- 'DenseStab fixed MZ'
```

The `one`, `two` and `all` cases vary the number of selected generators.
Each times a single `mz_forced` call on a fixed target in state |1⟩.
The forced value is false to check that the deterministic result wins.
Setup and the initial result check run outside the timed loop.

### Benchmarking random Z measurement

```sh
cargo bench -p benchmarks --bench benchmarks -- 'DenseStabColOnly random MZ'
cargo bench -p benchmarks --bench benchmarks -- 'DenseStab random MZ'
```

Each iteration forces one random outcome per independent pair of qubits.
The `one` case prepares |+⟩ on the target. The `two` case also prepares |+⟩
on the control and applies CX, giving the target two candidate rows.
Before timing, the benchmark checks that each target has its own X row
with score one. In the `two` case the control also supplies an XX row
with score two. It verifies the exact candidate list and each forced
outcome outside the timed loop. After the batch, it requests the opposite
outcome on every target and checks that each repeat deterministically
returns the original value. Throughput counts full measurements,
including collapse.

### Benchmarking Z measurement on mixed circuits

```sh
cargo bench -p benchmarks --bench benchmarks -- 'DenseStabColOnly mixed MZ'
```

For each register size (128, 256, 512 and 1,024 qubits) and seed (55, 77
and 99), prepare a circuit of 30n triples of H(a), SZ(b) and CX(a, b)
on distinct sites. Each iteration starts from a fresh clone and forces
32 consecutive Z measurements on sites 0 through 31, alternating true
and false. Criterion reports time per batch and throughput in individual
measurements per second. Preparation, validation and cloning are untimed.

A separate run checks the evolving tableau before each measurement.
At least a quarter of the rows must be candidates and each candidate
must score at least n/2 X-plus-Z positions. Each 64-row word must have
at least two candidates so it still needs work after pivot exclusion.
The check also verifies that each measurement takes the random branch
and returns its forced outcome. After all 32 measurements, the same
untimed repeat check as in the random benchmark verifies that every
target retained its measured value.
