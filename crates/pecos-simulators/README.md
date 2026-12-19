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

## Verifying the dual-layout CX row update

`DenseStab` stores each plane twice, by generator and by qubit. For each
source column word, CX toggles the destination bit in the rows selected by
that word. Both X and Z use [the same loop](src/dense_stab/cx.rs), with the
source and destination reversed for Z.

`just verus` runs the [row proof](verification/dense_rows.rs). Given the
allocated shape, the destination word and bit mask for a valid qubit,
and zero source padding, the loop terminates, stays in bounds and
changes exactly the selected bits. When the destination views agree
before the update, the new row bit agrees with the XOR of the two input
column bits. A set padding bit could select an unallocated row.

The proof covers one source word. The `cx_preserves_dual_views` test covers
the outer loops, column updates, phases and public single and batch calls.
It computes both expected layouts from the input rows alone and checks
the full buffers, including padding. Measurement is outside these checks.

## Verifying the column-only CX update

Run `just verus` from the repository root with the toolchain pinned in the
[Verus workflow](../../.github/workflows/verus.yml). The
[CX driver](verification/dense_cx.rs) imports the Rust kernel that
`DenseStabColOnly` calls on its stabilizer and destabilizer planes.

For distinct control and target qubits in a register of size `n`, each plane
has `n` columns of `ceil(n / 64)` words. CX adds the control X column into the
target X column and the target Z column into the control Z column by XOR.
The stored phase applies to X factors followed by Z factors. In this
convention CX leaves that phase unchanged, including when X and Z overlap.

Verus checks index bounds, the exact update and every untouched word. It
connects each bit to the action on computational basis states and checks that
zero padding and the symplectic pairing are preserved. The proof assumes
the allocated shape and valid operands. The constructor and gate checks
establish those preconditions. The public wiring and sign storage are covered
by the `col_only_cx_matches_row_tableaux` test.

To compare single-pair calls with batched dispatch, run both benchmarks
from the repository root. Each iteration applies the same disjoint pairs
in the same order. Allocation and reset are outside the timed loop.

```sh
cargo bench -p benchmarks --bench benchmarks -- 'DenseStabColOnly CX'
```

Repeat with `RUSTFLAGS="-C target-cpu=native"` to check the code generated
for the host CPU. Each benchmark reports throughput in qubit pairs per second.
The 704-, 768- and 1,216-qubit cases exercise 11-, 12- and 19-word columns.
Append ` single` or ` batch` inside the quoted filter to select one path.
