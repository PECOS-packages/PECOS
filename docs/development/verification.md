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

### Dense tableau initialization and gates

For `DenseStab`, the [shared invariant](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/mz_dual.rs)
combines a complete signed symplectic basis with agreement of the
row and column views. The [initialization proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_initial.rs)
establishes it from correctly sized buffers with arbitrary contents.
Reset uses the same kernel. For zero qubits the proof checks empty
storage separately because the measurement invariant requires a site.

The [Clifford proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_clifford.rs)
checks H, S, S†, X, Y, Z, CX and CZ against signed Pauli conjugation rules.
It proves preservation of pairings, completeness, Hermiticity, padding
and the transpose. Check exact signs as well as validity when optimizing.
For example, skipping the CZ sign on a destabilizer with X at both
sites still leaves a Hermitian paired basis, but changes the reported
operator. The two-qubit test checks each direct gate on all 11,520 signed
tableaux using the action on computational basis states.

The CX scheduler processes the two families separately. A verified caller
runs the production kernel in this order and pairs the two histories
at matching prefix lengths. The simulator stores no proof history.
The `check_bell` example composes initialization, H, CX and random Z
measurement and verifies repeatability for either outcome.

### Dense circuit composition

A wrong Clifford can preserve every commutator. The
[circuit proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_commands.rs)
therefore checks the primitive sequence for each fixed unitary as well as
the invariant. For example, exchanging the control and target of CX leaves
a valid tableau. The ordered primitive sequence and its action on signed
Paulis distinguish the two directions.

The proof handles any number of commands from reset or a valid nonempty
register. A capacity failure prevents all mutation. Validated, in-range
fixed Clifford commands, preparations and measurements succeed. On success,
each command accounts for a contiguous slice of the returned measurements.
Each result and its determinism flag come from the corresponding read in
the signed history. A rejected command has no effect. A rejection during
execution leaves exactly the successful prefix in effect.

Run `just verus` to include the
[source adapter](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/verify_circuit.py).
It uses Python 3 and the standard library to specialize the public Rust
dispatch and trait bodies for the standalone driver. It checks the executor,
DenseStab and frame wrappers for conditional compilation so a release-only
alternative triggers review. The proof assumes
that the adapter preserves Rust semantics, that both executor passes see
the same batches in order and that accepted gates have the required
operand and angle shapes. Indexed loops stand in for iterator and small
buffer operations. Rotation components are symbolic after recognition.
The driver models composite rotation preflight and execution and checks
the Rust dispatch matches for the named components. Native tests and Miri
exercise the actual executor and buffers.

### Clifford decompositions

The [matrix proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_unitary.rs)
uses exact Gaussian integer numerators and powers of √2 in the denominator.
It checks all 24 single-qubit and 14 two-qubit Cliffords, plus the five
trait defaults shadowed by direct kernels. For each method, Verus checks
that its [target](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/clifford_matrices.rs)
is unitary and equals the primitive product times the requested phase
`exp(iπ e/4)`. The adapter interprets known `Angle64` constants in eighth
turns. Verus tracks the resulting count per batch in ghost state.
`DenseStab` does not store an overall phase.

### Arbitrary-width Clifford batches

The [register theorem](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_tensor.rs)
applies to disjoint, in-range sites or ordered pairs. It permits any
register width, any placement and an empty batch. It compares two
independent descriptions of the operator.

1. The [chronological evaluator](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_chronological.rs)
   applies sparse primitive matrices in trace order to an arbitrary
   computational basis ket. A Hadamard reads two input amplitudes and
   adds one power of √2 to the denominator.
2. The target entry multiplies one canonical matrix entry per operand.
   The first wire in each pair is the high bit. Any mismatch between the
   input and output bits of a spectator makes the entry zero.

The [entry proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_tensor_entries.rs)
shows these agree after applying the total requested phase once. It
sums eighth turns and accounts for powers of √2 when multiplying odd
eighth turns. Every row and column index is arbitrary, so linearity
extends the result to entangled inputs. No state-vector size bound or
floating-point tolerance enters the proof.

Independently, Verus proves `T P = P′ T` for this tensor T and any signed
Pauli P. The [split proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_split.rs)
separates one operand at a time while tracking the sign produced when
two imaginary phases multiply. For every fixed unitary command exposed
by the executor, the theorem applies to both row families at the ends of
its recorded interval. The command uses the catalog phase, checked
separately against each trait method's phase requests. The executor
history carries no scalar phase. The theorem concerns each batch and
makes no claim about an overall phase across a circuit with measurements.

When optimizing a decomposition, update its expected sequence and check
the phase count. Keep the intended matrix independent of the new sequence.
Run the native matrix tests to check the catalog against `pecos_core` and
the actual trait defaults against tensor products with a spectator.

### Dense Z measurement

A deterministic measurement selects stabilizers using a destabilizer X
column. The column implementation counts crossings at live sites. The row
implementation counts crossings in complete words. To prove agreement,
the two views must agree at live sites and unused row bits must be zero.
Otherwise a padding bit in an earlier X row and the same padding bit in a
later Z row can add a crossing and reverse the result.

The [dense simulator proofs](https://github.com/PECOS-packages/PECOS/tree/dev/crates/pecos-simulators/verification)
use one transpose predicate for gates and measurement. The two product models agree
on the phase and basis after every selected generator. The measurement
driver connects that result to the sign of the selected Z operator under
the paired-tableau assumptions. Callers still supply the slices, a valid
tableau and zeroed scratch for the row product. The circuit proof
establishes these obligations at each deterministic read.

For a random Z measurement, fix either outcome and a stabilizer pivot
that anticommutes with Z. The
[collapse theorem](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/mz_collapse.rs)
preserves the complete paired basis, Hermiticity of both row families and
zero padding. Verus checks both production collapse kernels against this
rule and proves that an immediate deterministic readout returns the chosen
sign. For `DenseStab`, the
[dual-layout proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/mz_dual.rs)
also checks the branch test and preserves the transpose across the
updates to both sets of rows and columns. The column-only layout still
assumes a valid input tableau.

The [Born rule theorem](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_born.rs)
interprets each sound tableau as a unique pure state on any positive
number of qubits. Verus proves existence and uniqueness up to a nonzero
complex scalar. It sums squared amplitudes over the full computational
basis. A deterministic signed Z product excludes one branch. A pivot
that flips the measured bit pairs the branches with equal mass. For each
recorded Z read, the [output density matrix](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_posterior.rs)
equals `P_b ρ P_b / p_b` for the reported outcome `b`. Here `P_b` selects
basis strings with that bit and `p_b` is their total probability.
The equality fixes relative phases on the remaining qubits as well as
the measured bit.

The [sampling theorem](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_sample.rs)
pairs each possible RNG word with its high-bit complement. Given fresh
uniform words, each random read has probability 1/2 per outcome. Fixed
reads consume no randomness. For MZ sequences the joint probability is
the squared norm of the successive projections of the normalized input.
The circuit proof connects MPZ results to the reads before correction.
Forced branches carry no sampling claim.
The adapter checks the sign test and measurement wrappers against the
production source. The translation, field wiring and RNG quality remain
trusted. Independent tests exercise all branches of a five-qubit circuit
embedded in a 129-qubit register and both sides of the RNG threshold.

The dual row XOR uses four adjacent words per block. Verus checks the
Rust operations on all lanes and the remainder. The compiler determines
which SIMD instructions run on a given CPU. The Verus workflow also
compiles a standalone row test with native CPU features and checks exact
results and guard words across block boundaries. Generated machine code
remains outside the formal proof.

An independent test composes Pauli operators by their action on the four
computational basis states. It checks both outcomes at every random site
on all 11,520 signed two-qubit tableaux in each dense layout. It repeats the
check in `DenseStabRowOnly`, `SparseColOnly`, `SparseRowOnly` and the three
CPU `GpuStab` layouts, which have no collapse proof. Random 70-qubit tableaux
check the signed row products across word boundaries in all eight layouts.

A separate test prepares a three-qubit GHZ state. Measuring the first qubit
in X with outcome `m` leaves the other two in
`(|00⟩ + (-1)^m |11⟩) / √2`. Their X readouts must have parity `m`.
Forcing both branches and reading in X exposes a relative sign error that
immediate Z readout would miss. This test covers selected public sequences.

### Dense X and Y measurement

The [original-basis proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_xy.rs)
uses `P_b = (I + (-1)^b A) / 2` for `A = X_q` or `Y_q`. It follows H
or SX into the measurement basis, then H or SX† back out. For example,
the Y projector for `false` has off-diagonal entries `-i/2` and `i/2`.
Reversing these signs would exchange the two outcomes.

The [public contract](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_xy_public.rs)
covers both `CliffordGateable` methods on `DenseStab` and the executor's
MX command. Y measurement is available through `my`. Targets within a batch
must be distinct and in range. For every prefix, the conditional weights
of both next outcomes agree with the Born rule in the original basis.
The joint weight for a product of projectors `P` is `p = ‖P f‖² / ‖f‖²`.
The [normalized output proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_xy_density.rs)
checks `P ρ P† / p` entry by entry after the return rotation. This includes
coherences with unmeasured qubits. The same fresh-word assumption applies.

### Dense joint probabilities and final states

The [end-to-end proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_end_to_end.rs)
checks the extracted executor on any valid nonempty register, with an
additional entry point for explicit reset. It covers arbitrary sequences
of validated, in-range fixed Clifford commands with interleaved MX, MZ,
MPZ, MeasureFree, PX, PZ and QAlloc. The fixed executor uses the given command order.
Numerical rotation recognition is outside this result.

The [interpreter](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_evolution.rs)
evolves a complex ket through the specified primitive schedules. It
uses projected norms to predict the readout bits and determinism flags.
The proof checks result order, unused high bits and every final density
matrix entry. For a complete history, the squared norm of the output
divided by that of the input equals the product of all conditional
probabilities. This includes intermediate reads used for preparation.

The [joint law](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_ensemble.rs)
identifies the probability of any event on the public results with
the sum of compatible history weights. They sum to one over the whole
space. For positive-probability events the final state is the weighted
average of the corresponding density matrices, normalized by the event
probability. For example, discarding the preparation read of one Bell
qubit leaves its partner maximally mixed.

The [proof harness](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_experiment.rs)
constructs the family of checked executions by induction on tape length.
The sampling interpretation assumes enough independent fair high bits.
A budget of one word per internal or public read suffices. Deterministic
reads leave the tape unchanged. The simulator does no extra work.

### Dense adaptive Clifford circuits

[`run_adaptive`](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/src/circuit_executor/adaptive.rs)
uses the conditions and measurement targets of `DagCircuit`. The verifier
takes the insertion-stable topological order as input. It checks both
passes over that order, including validation of untaken gates before
any mutation. Each condition compares one zero-initialized classical
bit with a specified value. Each targeted measurement produces exactly
one result. It can overwrite the bit that enabled it.

The [adaptive proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_adaptive.rs)
applies the guard once per command, across all its basis changes, reads
and corrections. Replaying the public outcomes without determinism flags
reconstructs the classical bits. The proof permits any continuation of
the public prefix when reconstructing an earlier decision.
A skipped read leaves the RNG tape unchanged and adds
no term to the Born sum. This lets paths of different lengths share one
fair tape budget. The joint law covers any event on the public results
and final register together, including overwritten bits in the log and
mixtures from unreported outcomes. The proof harness constructs the
family of runs with the extracted adaptive executor.

The adapter checks the public wrapper's field mapping, verifies that
`DenseStab` uses the default absolute-outcome capability and checks the
fallible register initialization against the source. The harness models
the successful allocation path with a zero-filled vector.
DAG traversal, metadata access, gate validation shape facts, successful
allocation and the RNG assumptions remain trusted. The theorem covers
finite single-bit guards on fixed Clifford commands. It excludes
general classical computation, loops and compiler lowering into the DAG.

### Dense Pauli frames and deferred corrections

`run_adaptive_deferred` accepts the same plans on `DenseStab`. It accumulates
enabled X, Y and Z commands in a [packed frame](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/src/dense_stab/frame.rs).
For each stabilizer and destabilizer, its bit records whether the pending
Pauli anticommutes with that row. An X correction XORs the qubit's Z
column into each family's mask. Z uses the X column and Y uses the XOR
of both columns. The tableau columns stay unchanged. Each subsequent
Clifford conjugates the generators and the correction together, so these
coordinates stay fixed.

The [frame proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_frame.rs)
checks the packed operations, including padding and both sign planes.
The [decoder](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_frame_decode.rs)
reconstructs the unique Pauli label modulo phase from any valid masks.
It proves that flushing the masks realizes the action of the physical
single-qubit factors on any represented ket. The executor materializes
the frame once, on return.

#### Measurement with a pending frame

In the Z measurement basis, let `s` and `d` be the two masks and let
`S_x` and `D_x` be the measured qubit's X columns. The
[readout proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_frame_read.rs)
identifies `f = parity(s & D_x) XOR parity(d & S_x)` with the pending
Pauli's X bit. MX uses the same calculation between two Hadamards.
The logical outcome is the raw outcome XOR `f`. This includes deterministic
results obtained from signed products spanning multiple words.

For a random read, the executor draws the logical bit `b` and collapses
the raw tableau on `b XOR f`. This preserves the eager draw order for
each tape. The [collapse proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_frame_collapse.rs)
uses the original columns and the same pivot as the kernel. A row
multiplied by the pivot inherits its mask bit by XOR. The new stabilizer
gets `f`, and its dual gets the old pivot bit. These new coordinates
decode to the same Pauli `P`. For Z projectors, `Π_b P = P Π_(b XOR f)`
holds amplitude by amplitude. The decoder's `observed` harness relates
both Born weights and both post-measurement states to the Rust read.

The [batch proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_deferred_reads.rs)
covers public MX, MZ, MeasureFree and MPZ, and the private reads in PX,
PZ and QAlloc. Resets queue X from the logical outcomes after reading
the entire batch. Only public results can update the classical register.

The [comparison](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_deferred.rs)
runs the extracted eager and deferred loops from the same valid input.
For any common high-bit tape, both reject the same invalid plans without
mutation or produce identical records, classical bits, unused high bits
and final density matrix entries. This comparison needs no fairness
assumption. With sufficiently many independent fair bits, either executor
supplies the runs for the same joint Born law. The scope and trusted
adapter are as above. The tests additionally compare both signed tableaux
and the remaining scripted words, including teleportation, skipped resets
and multiword Clifford batches.

#### Joint Pauli-product measurements

`DenseStab::measure_pauli_product` measures one Hermitian `PauliString`.
`measure_pauli_products_with_frame` queues an initial Pauli correction,
reads a slice of products in order and flushes on return. These are
direct simulator calls. They need no ancilla or new DAG gate.

For a nonempty product, the
[plan proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_product_plan.rs)
conjugates the unsigned observable to Z on its first site. Each Y carries
a factor of i in X-before-Z order. S-dagger followed by H takes Y to Z,
H takes X to Z, and CX from every later site into the first accumulates
parity. One framed read and the inverse gates preserve superpositions
within each parity sector. A minus sign interchanges the results. The
two signed identities are handled without reading a wire.

The [projector proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_product_projector.rs)
uses `Π_b(P) = (I + (−1)^b P)/2` on the full register. For a pending
Pauli F, `Π_b(P) F = F Π_(b XOR s)(P)` holds amplitude by amplitude,
where s is the parity of local anticommutations. The
[instrument proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_product.rs)
checks both raw and corrected Born weights, collapse and preservation
of the decoded frame through the two Rust loops.

The [public calls](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_product_run.rs)
are specialized on valid inputs. The batch proof starts with the
physically corrected ket and applies the reported projectors in order.
It checks the conditional weights, the product of their probabilities
against the final squared-norm ratio, the represented final ket and
the unused random words. Commutation between checks is unnecessary.
Only a random read consumes a high bit, before the observable sign
is applied. The probability interpretation needs independent fair bits.

The same nonempty valid-register and adapter assumptions apply.
The proof trusts the external `PauliString` representation (distinct
sorted nonidentity factors and phase), width validation and error
conversion. The adapter checks the preflight source. Tests cover invalid
inputs, complex amplitudes, overlapping checks, the state before flushing
and parity across packed words.

#### Syndrome extraction with a reusable ancilla

`DenseStab::extract_syndrome_rounds` takes a clean ancilla, an ordered
list of signed checks and one data Pauli per round. A single frame
defers the corrections and all conditional resets until the final flush.
The [controlled gates](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_syndrome_control.rs)
act as identity in the zero sector and as the unsigned product P in the
one sector. For Y the target receives S-dagger, CX from the ancilla,
then S. The relative phase between sectors matters.

The [read and reset proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_syndrome.rs)
shows that starting in `|0⟩ f`, applying H, the controlled factors and H
gives `|0⟩ Π₀(P) f + |1⟩ Π₁(P) f`. The frame-corrected ancilla bit
controls the reset. A negative check flips only the reported bit.
After every read the logical ancilla factors out in |0⟩.

The [round comparison](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_syndrome_rounds.rs)
runs the specialized Rust entry points on any two valid dense tableaux
representing the same state with a clean ancilla. The direct call leaves
the ancilla idle and flushes after each round. For any common input tape
both executions agree on the entire record, determinism flags, remaining
words and final normalized density matrix. The squared norm ratio of the
ordered projected state to the input equals the product of conditional
weights. Interpreting that weight as a sampling probability requires
independent fair bits. No commutation assumption is needed for this
comparison.

The [repeat theorem](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_syndrome_repeat.rs)
also proves that a check commuting with all other checks has a fixed
outcome from round two onward given its previous bit and the intervening
correction. XOR the bit with the parity of local anticommutations.
The other checks need not commute with one another.

The [adapter](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/verify_syndrome.py)
uses the product proof's assumptions for external metadata and bounds.
It pins the preflight source and specializes the deterministic read
on the fixed branch of the ancilla guard. Verus checks that this guard
accepts exactly |0⟩ and preserves the tableau state and random tape.
The correction list is supplied in advance.

#### Circuit faults and readout errors

`DenseStab::extract_noisy_syndrome_rounds` accepts a realized history
of Pauli insertions and classical bit flips. The
[compiler](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/src/dense_stab/syndrome_faults.rs)
computes a final data Pauli E and a mask s on the entire record.
For each ideal record r, the faulty circuit reports `r XOR s` with
the same Born weight and leaves the ideal final state transformed by E.
This is a branch correspondence. The simulator draws the ideal random
bits and relabels them, so a simulator that draws noisy raw bits may
choose different branches on the same random words.

The [gate proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_noise_gate.rs)
compares two full-register complex vectors. The reference circuit
applies actual Pauli factors at the input and after each elementary
gate, including both phase changes around the CX for controlled Y.
It allows correlated errors across data, ancilla and idle wires. At
every cut the binary error label relates the amplitudes up to one
global phase. This proves equality of squared norms even on
zero-weight branches.

The [read proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_noise_read.rs)
projects on the physical ancilla result, then resets from that result.
The ancilla X component flips the result and the Z component contributes
only a branch phase at this point. A classical readout flip affects
only the report. An X in the next input slot can model a failed reset.
After reset the compiler clears the ancilla and keeps the data error.
The [history proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_noise_path.rs)
composes this relation through noncommuting checks, repeated rounds
and fixed corrections. Conjugating the residual Pauli by a correction
changes only a global phase.

The [public call proof](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_noise_apply.rs)
links the relabelled Rust record and residual sign updates to the
physical circuit's conditional probabilities for both outcomes at each
read, joint weight and normalized density matrix.
For a check commuting with every other check, XOR consecutive reports
and remove the known correction's anticommutation bit. The result
is exactly the XOR of the two corresponding mask entries. The
[superposition theorem](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/dense_noise_linear.rs)
shows that multiplying histories slot by slot and XORing readout
errors multiplies the final Paulis up to phase and XORs their masks.

Verus reads the Rust propagation and relabelling loops directly.
The [adapter](https://github.com/PECOS-packages/PECOS/blob/dev/crates/pecos-simulators/verification/verify_syndrome.py)
checks the Rust signatures and input validation, then specializes the
caller on valid histories with the existing metadata and allocation
assumptions. It checks the fallible reservation of the residual error
register against the source. Verus verifies initialization of the empty
buffer and the subsequent updates. Native tests and Miri exercise the
reservation failure path for an unrepresentable width.
The convenience accessor `data_error()` converts the verified binary
label to an external `PauliString`. Rust tests cover that conversion.
The final reset is ideal. The proof is conditional on the history
and fixed Pauli corrections. It leaves fault sampling, decoder
feedback, leakage and coherent noise outside its scope. Independent
tests physically insert faults into a six-wire complex vector and
check both branches, repeated rounds and packed boundaries.

## Run focused checks

Run from the repository root. Ordinary Cargo builds do not require a verifier.

| Check | Command |
| --- | --- |
| Public GF(2) kernel and independent enumeration | `cargo test --locked -p pecos-quantum --test f2_kernel` |
| Gates and collapse in eight layouts: all signed two-qubit tableaux, random 70-qubit tableaux (collapse only), and 129-qubit Clifford batches | `cargo test --locked -p pecos-simulators --test dense_collapse` |
| Clifford targets, trait defaults and tensor products | `cargo test --locked -p pecos-simulators --test dense_rotation_matches_simulator_exactly` |
| X, Y and Z Born weights, adaptive feedback, deferred corrections and conditional states | `cargo test --locked -p pecos-simulators --test dense_born` |
| Reusable ancilla, repeated checks and Steane syndromes | `cargo test --locked -p pecos-simulators --test dense_born syndrome` |
| Circuit faults, noisy syndrome rounds and detector differences | `cargo test --locked -p pecos-simulators --test dense_born noisy` |
| Pending masks and raw collapse before materialization | `cargo test --locked -p pecos-simulators --lib dense_stab::frame` |
| Dense public circuit execution and error paths | `cargo test --locked -p pecos-simulators --test dense_circuit` |
| Signed products across vector blocks and tails | `cargo test --locked -p pecos-simulators --lib random_mz_vector_blocks_and_tails` |
| Both dense layouts, including word boundaries | `cargo test --locked -p pecos-simulators --test dense_measurement` |
| Dense sign, pivot, scratch and gate tests | `cargo test --locked -p pecos-simulators --lib -- dense_mz_ col_only_mz_ random_mz_ preserves_dual_views dense_gate_ dense_reset_` |
| Production proof drivers with the [pinned Verus release](https://github.com/PECOS-packages/PECOS/blob/dev/.github/workflows/verus.yml) and matching Rust | `just verus` |
| Core Pauli harnesses with the [pinned Kani release](https://github.com/PECOS-packages/PECOS/blob/dev/.github/workflows/kani.yml) | `just kani --harness basis_action` |
| Shared dense Z measurement scan for all lengths from 0 to 32 words, and its dispatch | `kani crates/pecos-simulators/verification/dense_mz_scan.rs --output-format terse` |
| QEC harnesses, serialized to limit memory | `cargo kani -p pecos-qec -j 1 --output-format terse` |
| Dense simulator access and readout tests | Run `just miri-setup` once per pinned nightly, then `just miri`. |
| SAT certification with [CaDiCaL and cake_lpr][sat] | Set `PECOS_CADICAL` and `PECOS_CAKE_LPR` to absolute executable paths, then run `just proof-tools-test`. |

[sat]: https://github.com/PECOS-packages/PECOS/blob/dev/.github/workflows/proof-tools.yml

When adding a driver or harness, check both its command and the workflow
path filters. Include the production file, shared proof modules and any
inputs that can change the verified code. Record the precise claim, the
remaining assumptions and the command in the crate documentation.
