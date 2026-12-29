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
  MX brackets the Z reads with H. MPZ reports the original outcomes
  and applies X to precisely the sites that returned one. PZ and QAlloc
  perform the same correction internally. PX follows it with H. Those
  preparation reads contribute no public results.

Use `just verus` so the [Python adapter](verification/verify_circuit.py)
specializes the Rust bodies of `try_apply_gate`, `CircuitExecutor::run`,
the dispatch matches and the inherited `CliffordGateable` methods.
Running Verus directly on `dense_mz.rs` omits the specialization.
The adapter translates selected iterator operations to verified indexed
loops and removes diagnostics, redundant checks and scalar global phases.
The proof trusts that translation, actual tick iteration, the shape facts
from `Gate::validate`, allocation and the simulator's field wiring.
The checked callers for H, CX, CZ, MZ and the phase update shared by X, Y,
Z, S and S† model the backend wrappers. The adapter fails if the CZ or
phase wrapper, including the order of its fields, stops matching the model.
Native tests check the H, CX and MZ wrappers.
An arbitrary bit supplies each random branch. For rotations, the driver
models recognition with symbolic components and checks admission before
mutation, including on empty batches. It verifies the Rust named dispatch
matches. The composite rotation loops are modeled separately. Numerical
angle recognition, the full rotation-to-primitive mapping and sampling
probabilities remain outside the theorem.

The [two-qubit test](tests/dense_collapse.rs) checks direct gates and
random Z measurements on all 11,520 signed tableaux in `DenseStab`, its
single-layout variants and the three `GpuStab` layouts. For all 38 named Cliffords in `DenseStab` it also
compares `U P` with `P′ U` using canonical matrices for every signed
nonidentity two-qubit Pauli `P` and its simulated image `P′`. This tests
whether the decompositions implement the intended unitaries up to global
phase.
The [circuit tests](tests/dense_circuit.rs) exercise the concrete Rust
path, including rotations, spilled batches, errors and qubit reuse.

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

## Z measurement in `DenseStab` and `DenseStabColOnly`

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
caller must still select the correct fields and clear the scratch buffer.

The simulator remains responsible for keeping the views synchronized,
passing the correct planes, width and valid qubit to the scan, zeroing
padding and clearing scratch before the row product.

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
the input guards under Miri. This covers the executed paths on the
selected target. Keep native tests for SIMD code.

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
column. Verus checks the dual-layout branch test. The column-only scan
has the bounded Kani check described above. The initialization and
gate preservation proofs apply to `DenseStab`. The column-only layout
still assumes a valid input. Public field wiring, the random draw and
its probabilities remain outside the collapse proofs. The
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
