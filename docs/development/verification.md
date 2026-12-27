# Verifying PECOS optimizations

Start with the observable behavior that an optimization must preserve. A new
packed representation can change every word in memory while representing the
same quantum state. A measurement can return the right bit while corrupting
the state seen by the next gate. Choose checks that distinguish those cases.

## Choose evidence for the claim

| Question | Approach | Scope to record |
| --- | --- | --- |
| Does the loop work for every admissible size? | Use [Verus][verus] for contracts and inductive invariants. | Shape, arithmetic limits and caller obligations. |
| Is the result correct for every input in a finite domain? | Run [Kani][kani] on Rust entry points and adapters. | Bounds, assumptions, unwinding checks and reachability of critical cases. |
| Can this sequence trigger undefined behavior? | Run [Miri][miri] on unchecked accesses, aliasing or scratch reuse. | Executed paths and target. Keep native tests for CPU features such as AVX2. |
| Can we check a solver's answer? | Validate witnesses and check certificates. | Trusted encoding and checker. A checked UNSAT proof applies to the emitted formula. |
| Does the API reproduce the physics? | Compare analytical predictions, independent models and other backends. | Conventions, tolerances, seeds, sampling uncertainty and shared dependencies. |

[verus]: https://github.com/verus-lang/verus
[kani]: https://model-checking.github.io/kani/tutorial-loop-unwinding.html
[miri]: https://github.com/rust-lang/miri

For deeper mathematical questions, consider a Lean model when one result can
serve several implementations. One example would be deriving completeness
from the pairing of stabilizers and destabilizers. To tie a theorem to Rust,
first check whether [Aeneas](https://github.com/AeneasVerif/aeneas#targeted-subset-and-current-limitations)
can translate the relevant code and list any library models the proof would
trust. Lean and Aeneas are candidates for future work. Neither runs in PECOS CI.

## Work through a change

1. **Write the contract.** Describe the observable outputs and side effects.
   Include empty inputs, invalid inputs and boundaries such as 63, 64 and 65
   qubits. For random operations, distinguish branch probabilities, conditional
   states and consumption of random numbers.
2. **Test the specification independently.** For example, the GF(2) kernel
   tests enumerate every binary matrix through 3 × 3 and solve each system
   directly from the input bits. This can expose errors shared by a reducer
   and a test that calls the same reducer.
3. **Connect the proof to production.** Import the Rust kernel into the
   verification driver. Check its contract at a caller. For every assumption,
   identify who establishes it and which updates preserve it. Keep the
   specification stable as the implementation changes.
4. **Exercise the public path.** Include dispatch, field selection, repeated
   calls and error handling. For floating-point results, justify absolute and
   relative tolerances against a reference. For sampling, distinguish
   statistical variation from numerical error. A forced outcome checks a
   branch's state but cannot establish how frequently it is sampled.
5. **Compare performance.** Use the same inputs, seed, profile, CPU features
   and timing boundaries on both revisions. Check small and large cases,
   including workloads on both sides of dispatch thresholds. State any
   change to assumptions, postconditions or bounds alongside the speedup.

### Dense Z measurement

A deterministic measurement selects stabilizers using a destabilizer X
column. The column implementation counts crossings at live sites. The row
implementation counts crossings in complete words. To prove agreement,
the two views must agree at live sites and unused row bits must be zero.
Otherwise a padding bit in an earlier X row and the same padding bit in a
later Z row can add a crossing and reverse the result.

The [dense simulator proofs](https://github.com/PECOS-packages/PECOS/tree/dev/crates/pecos-simulators/verification)
use one transpose predicate in the H, CX and measurement drivers. H and CX
preserve that predicate under their contracts. The two product models agree
on the phase and basis after every selected generator. The measurement
driver connects that result to the sign of the selected Z operator under
the paired-tableau assumptions. Callers still supply the slices, a valid
tableau and zeroed scratch for the row product.

For a random Z measurement, fix either outcome and a stabilizer pivot
that anticommutes with Z. The
[collapse theorem](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/mz_collapse.rs)
preserves the complete paired basis, Hermiticity of both row families and
zero padding. Verus checks both production collapse kernels against this
rule and proves that an immediate deterministic readout returns the chosen
sign. For `DenseStab`, the
[dual-layout proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/mz_dual.rs)
also checks the branch test and preserves the transpose across the
updates to both sets of rows and columns. The caller supplies the correct
fields and a valid input. Proving that every earlier operation maintains
that invariant and verifying the sampling probabilities remain open.

The dual row XOR uses four adjacent words per block. Verus checks the
Rust operations on all lanes and the remainder. The compiler determines
which SIMD instructions run on a given CPU. The Verus workflow also
compiles a standalone row test with native CPU features and checks exact
results and guard words across block boundaries. Generated machine code
remains outside the formal proof.

An independent test composes Pauli operators by their action on the four
computational basis states. It checks both outcomes at every random site
on all 11,520 signed two-qubit tableaux in each dense layout.

A separate test prepares a three-qubit GHZ state. Measuring the first qubit
in X with outcome `m` leaves the other two in
`(|00⟩ + (-1)^m |11⟩) / √2`. Their X readouts must have parity `m`.
Forcing both branches and reading in X exposes a relative sign error that
immediate Z readout would miss. This test covers selected public sequences.

## Run focused checks

Run from the repository root. Ordinary Cargo builds do not require a verifier.

| Check | Command |
| --- | --- |
| Public GF(2) kernel and independent enumeration | `cargo test --locked -p pecos-quantum --test f2_kernel` |
| All signed two-qubit tableaux in both dense layouts | `cargo test --locked -p pecos-simulators --test dense_collapse` |
| Signed products across vector blocks and tails | `cargo test --locked -p pecos-simulators --lib random_mz_vector_blocks_and_tails` |
| Both dense layouts, including word boundaries | `cargo test --locked -p pecos-simulators --test dense_measurement` |
| Dense sign, pivot, scratch and gate tests | `cargo test --locked -p pecos-simulators --lib -- dense_mz_ col_only_mz_ random_mz_ preserves_dual_views` |
| Production proof drivers with the [pinned Verus release](https://github.com/PECOS-packages/PECOS/blob/dev/.github/workflows/verus.yml) and matching Rust | `just verus` |
| Core Pauli harnesses with the [pinned Kani release](https://github.com/PECOS-packages/PECOS/blob/dev/.github/workflows/kani.yml) | `just kani --harness basis_action` |
| Column-only scan, all lengths from 0 to 32 words | `kani crates/pecos-simulators/verification/dense_mz_scan.rs --output-format terse` |
| QEC harnesses, serialized to limit memory | `cargo kani -p pecos-qec -j 1 --output-format terse` |
| Dense simulator access and readout tests | Run `just miri-setup` once per pinned nightly, then `just miri`. |
| SAT certification with [CaDiCaL and cake_lpr][sat] | Set `PECOS_CADICAL` and `PECOS_CAKE_LPR` to absolute executable paths, then run `just proof-tools-test`. |

[sat]: https://github.com/PECOS-packages/PECOS/blob/dev/.github/workflows/proof-tools.yml

When adding a driver or harness, check both its command and the workflow
path filters. Include the production file, shared proof modules and any
inputs that can change the verified code. Record the precise claim, the
remaining assumptions and the command in the crate documentation.
