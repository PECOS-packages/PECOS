# Changelog

PECOS uses GitHub to manage both Python and Rust releases.

Please see our [GitHub releases page](https://github.com/PECOS-packages/PECOS/releases) for the changelog.

## Unreleased

- **Fixed:** the QIS LLVM IR route reads the angles of QIR rotations such as
  `__quantum__qis__rz__body(double, %Qubit*)` before the qubits. Before, lowering such
  a call failed. QIR calls that passed the qubits first are now rejected.

- **Fixed:** `CHForm::amplitude` is correct for registers above 64 qubits. Before, a
  release build read bit 0 of the basis index again for qubit 64, and so on, so the
  amplitude could be zero or nonzero by mistake. For smaller registers, an index outside
  the register now panics. Before, the extra bits were ignored.

- **Fixed:** `StabMps::s2_pcmps` is correct when the first region has 32 or more qubits
  and the state has a multi-axis site, for example after a T gate on a Bell pair.
  Before, a release build could return zero or another wrong entropy.

- **Fixed:** `theoretical_min_bond_dim` returns `usize::MAX` when the power of two does
  not fit, as its Python documentation says. Before, a release build returned a small
  number such as 1.

- **Fixed:** Python `StateVec._from_pickle` raises `ValueError` for a qubit count whose
  state cannot be indexed. Before, a release build could accept bytes of the wrong
  length. Registers of 64 or more qubits are also rejected by the basis-state
  comparisons in `stabilizer_test_utils`, which checked only one state at 64 qubits.

- **Fixed:** `SparseColOnly` and `SparseRowOnly` give correct results for
  registers above 65,536 qubits. Before, qubit indices wrapped at 16 bits, so a
  gate or measurement could act on the wrong qubit without an error.

- **Fixed:** The gates, measurements and preparations of the fixed-register qubit
  simulators in `pecos-simulators`, and of `CppSparseStab`, now panic for a qubit
  outside the register. The message names the qubit index and the register size.
  A pair that repeats a qubit is still reported as a repeated qubit, and methods
  that return a `Result`, such as `sample_z`, still return an error.
  Before, `DenseStabRowOnly`, `SparseRowOnly`, `GpuStabParallel`,
  `StateVecAoS`, `SparseStateVecAoS`, `CoinToss` and others could ignore the
  gate and return a normal-looking measurement result, `Mast` could act on one
  of its ancilla qubits, and `CppSparseStab` read out of bounds. Most of the
  other simulators gave a raw slice index error.

- **Fixed:** The two-qubit gates of `CppSparseStab`, `SymbolicSparseStab` and
  `SymbolicSparseStabVecSet`, and `two_qubit_unitary` on `StateVec`,
  `StateVecAoS` and `StateVecSoA`, now explicitly reject a pair that names one
  qubit twice, before they change the state. Before, a repeated qubit in
  `SymbolicSparseStab::cx` corrupted the tableau without an error.

- **Fixed:** `StabMps::inject_paulis_in_frame` and `StabMps::extract_syndromes`
  check every qubit before they change the state. Before, an invalid qubit late
  in the list left the earlier entries applied. `extract_syndromes` also rejects
  an ancilla that is a data qubit of any generator, with a `ValueError` in Python.

- **Fixed:** State vector and density matrix simulators now reject a register
  whose number of basis states does not fit in `usize`. On 64-bit platforms the
  limit is 63 qubits, or 31 for `DensityMatrix`. Before, a release build wrapped
  the index, so gates could act on the wrong qubit, and `StateVecSoA` with
  parallel execution could access memory out of bounds. The constructors panic.
  Code that builds one through `state_vector()`, `density_matrix()`, `sim_neo` or
  a `MonteCarloEngine` function that returns a `Result` gets an error, and Python
  raises an ordinary exception. This also rejects a `StateVec` or
  `SparseStateVecAoS` of 64 or more qubits in a program that uses only the low
  qubits. Gates and measurements on those qubits worked before.

- **Fixed:** The state vector and density matrix methods that take a basis-state
  index now reject an index outside the register before they change the state.
  Before, `StateVec` and `SparseStateVecAoS` returned zero for it, and a rejected
  `StateVecSoA::prepare_computational_basis` left an all-zero state.

- **Fixed:** `StateVec::prepare_computational_basis` no longer panics when
  truncation has removed every term of the state.

- **Fixed:** `StateVec::prepare_plus_state` and `StateVec::two_qubit_unitary` no
  longer panic when earlier gates left the two internal buffers with different
  lengths.

- **Fixed:** `StateVecSoA::prepare_plus_state` now discards the single-qubit gates
  that are still queued, and `StateVecSoA::single_qubit_unitary` first applies
  those on its qubit. Before, queued gates ran after the call, so the state could
  be wrong without an error.

- **Fixed:** Printing a `DensityMatrix` with `{}` and `StateVec::sparsity` now
  include the gates that are still queued. Before, they could describe an earlier
  state. `sparsity` now takes `&mut self`, as `num_amplitudes` does.

- **Fixed:** `prepare_plus_state` on `StateVecAoS` and `StateVecSoA` is normalized
  for registers above 30 qubits.

- **Fixed:** `CHForm` inner products now panic for registers of different sizes in
  release builds too, and its single-qubit observables reject a qubit outside the
  register.

- **Fixed:** A*, PECOS UF (including correlated and BP modes), the Tesseract and
  Tesseract Trellis spec / `ObservableDecoder` routes, LDPC Union Find, BP+LSD,
  BP+OSD, BeliefFind, native Relay BP and Min-Sum BP, mwpf, and PyMatching now
  reject syndromes outside their own model's span before decoding (#1868).
  They return `InvalidSyndrome` (`ValueError` in Python), naming the fired
  detectors in a violated even-parity rule. Per-shot checks are inexpensive.
  BeliefFind builds separate rules for BP-OSD and union find. PyMatching
  prepares rules when loading a DEM or check matrix and rebuilds them on the
  first decode after a graph change. Setup takes milliseconds for a typical
  1,008-detector circuit DEM and grows roughly cubically for hyperedge-only
  matrices. Timings vary by machine. In release builds, setup for random
  weight-4 columns at three columns per check took under a second for 4,000
  checks, a few seconds for 8,000 and tens of seconds for 16,000.
  BP+LSD, BP+OSD, BeliefFind, Relay BP and Min-Sum BP also reject a fired
  check that no column touches, with the unflippable-detector wording of the
  #1266 entry below. BP+LSD, BP+OSD and BeliefFind syndrome inputs also check
  length (`InvalidDimensions`) and reject non-binary bytes. BP+OSD received
  vectors retain their existing interpretation.
  `LogicalSubgraphDecoder`, its parallel variant, and `LogicalCircuitDecoder`
  with any budget report parity violations with global detector indices.
  `beamsearch`, which always has a phase 2, skips a phase-1 window if its
  syndrome violates a parity rule of that window's matching graph. Phase 2
  decides feasibility on the residual syndrome and its decoder family
  determines the error wording. A Rust `BeamSearchWindowedDecoder` built
  without phase 2 reports such violations with global detector indices before
  decoding. Beam search requires finite detector times and needs phase 2
  for negative times. A positive-probability component cannot mix negative
  and non-negative times. For multiple windows and a positive span, the
  buffer must cover `core_extend` plus the longest non-negative-time component
  span rounded up, ignoring zero priors. An insufficient buffer causes
  `InvalidConfiguration` at construction (`ValueError` in Python). The Rust
  `BeamSearchConfig::default()` uses a literal zero buffer and fails this
  check on multi-window DEMs with components spanning rounds, including the
  repository's d3 surface-code DEM. The `beamsearch` spec's automatic buffer
  covers the d3 span. The `beamsearch` spec's phase 1 still requires
  graphlike components, so decompose raw hyperedges with `^`.
  Committing truncated columns could reject sampled shots and accept
  out-of-span ones.
  `UfDecoder::from_matching_graph` now returns `InvalidGraph` for an endpoint
  above the boundary node, which previously caused an indexing panic. A
  self-loop no longer counts as touching its detector, so firing a detector
  touched only by self-loops is rejected. CSS UF checks each sector and names
  sector or concatenated indices as appropriate. Other inner errors retain
  their indices.
  `WindowedLogicalSubgraphDecoder` retains its window-solvability check: edgeless
  and boundaryless-pair observing regions can fail construction with a local row
  index, before a shot can be decoded. It has no global composite parity check.
  The `union_find` spec, Python `DemAwareDecoder` with `union_find`, and
  `pecos_rslib.decoders.UnionFindDecoder.from_dem` fold certain mechanisms into
  deterministic syndrome and observable biases before checking and decoding.
  As for the other five support-reducing families, construction fails if no
  uncertain mechanism remains, and a biased shot firing a detector untouched by
  uncertain mechanisms raises the `DemSupport` input error (`InvalidSyndrome`,
  Python `ValueError`). All six families explain the fixed flips and suggest
  checking the DEM's p=1 lines only when those flips cause a dead detector
  to fire or change the parity of the reported rule.
  In `LogicalSubgraphDecoder`, its parallel variant, and
  `LogicalCircuitDecoder` (including bounded budgets), edgeless projections
  predict zero without constructing an inner decoder. This fixes construction
  failures when an observable's region has no edges and the inner spec is
  `bp_osd`, `bp_lsd`, `belief_find`, `relay_bp`, or `min_sum_bp`.
  The randomized fault-distance upper bound treats a rejected sample as having
  no witness.

- **Changed:** `LogicalSubgraphDecoder::window_plan` now returns a
  `CheckedWindowPlan`, which `WindowedLogicalSubgraphStrategy::new` now takes.
  Call `.plan()` to access the underlying `LogicalSubgraphWindowPlan`.
  `PlanEntry` gains `edgeless`.
  Rust and Python `from_membership` reject repeated detector IDs within a membership.
  `LogicalCircuitDecoder.actual_num_windows` reports 0 for edgeless entries (#1868).

- **Changed:** PyMatching's no-perfect-matching syndromes are now rejected as
  `PyMatchingError::Dem(DecoderError::InvalidSyndrome(..))` / Python `ValueError`
  before FFI, instead of a decode-phase FFI error / Python `RuntimeError` (#1868).

- **Fixed:** `run_circuit` on the `pecos_rslib` simulators `StateVec`, `Stabilizer`,
  `SparseStab` and `StabVec`, and `add_faults` on the last three, now read and check
  every circuit item (symbol, locations, parameters, Clifford angles) before applying
  any. A bad item raises the same error as before, but the simulator and its random
  state are left unchanged (#1937). The Python wrappers in `pecos.simulators` still
  apply circuits item by item (#1968).

- **Fixed:** The Rust engines (`SparseStabEngine`, `StabilizerEngine`, `StabVecEngine`,
  `DensityMatrixEngine`, the state-vector engines and `CoinTossEngine`) now check every
  command of a message before applying any. A message with an unsupported gate, a
  non-Clifford angle or an out-of-range qubit returns the same error as before, but
  leaves the engine's simulator and its random state unchanged (#1937). A noise model
  in front of the engine may still have drawn its own randomness for that message.
  `CoinTossEngine` now also rejects a `Custom` gate that carries angles, as the other
  engines already did.

- **Fixed:** `pecos.slr.qeclib.color488` can be imported without matplotlib,
  which is in the optional `visualization` extra. Only plotting needs it.

- **Fixed:** CZ now updates destabilizer signs in `DenseStab`, `GpuStab`,
  `GpuStabOpt` and `GpuStabParallel`. Before, a destabilizer with X on both
  qubits kept its old sign, so `destab_tableau()` and
  `DenseStab::to_destabilizer_sequence()` could report the negated operator
  after a CZ. Stabilizers and measurement outcomes do not change.

- **Fixed:** A random Z measurement now keeps destabilizer phases in `GpuStab`,
  `GpuStabOpt` and `GpuStabParallel` from `pecos-simulators` (#1954). Before,
  `destab_tableau()` could report a row with the wrong sign or without its
  factor of i. Stabilizers and measurement outcomes do not change.

- **Fixed:** `pecos selene install` now installs each plugin library through a
  temporary file and a rename, so an existing symlink or hard link is replaced
  without truncating the built library. An empty build output leaves the
  installed library intact and reports the `cargo clean` and rebuild commands for
  the profile (#1936).

- **Fixed:** Python `run_gate` on `StateVec`, `Stabilizer`, `SparseStab`,
  `StabVec`, `PauliProp`, `StabMps`, `StabMpsCompile`, and `Mast` reads each
  gate parameter once before applying the gate, and builds its result after
  every location has been applied. A parameter whose conversion fails or changes
  on a later call, a location whose `__hash__` raises, or code that mutates the
  location set during the call no longer fails partway through a batch. Result
  keys are plain `int`s or tuples of `int`s in the shape the caller used, so a
  1-tuple measurement location now returns a 1-tuple key on every path.
  `PauliProp.set_faults` leaves the current faults unchanged when the new
  mapping fails conversion. `set_faults` and `add_paulis` raise when iterating
  a qubit collection fails instead of applying the qubits read so far, and
  reject keys other than `"X"`, `"Y"`, and `"Z"` with `ValueError` instead of
  ignoring them. Code that mutates the location set or the fault mapping while
  it is being converted no longer raises a Rust `PanicException`, and an error
  raised while iterating a `set` subclass of locations propagates unchanged.

- **Fixed:** The Mast Python bindings and the Selene MAST plugin now report an
  error before applying any gate in a call that would exceed `max_non_clifford`,
  instead of panicking partway through. Set the Selene plugin's per-shot
  injection capacity with `MastPlugin(max_non_clifford=...)` (default 100).

- **Fixed:** The Legacy Fusion Blossom solver now applies erasures and dynamic
  weights when building corrections, so corrections have minimum cost under
  the shot's weights (#1923). Previously only the matching used those weights.
  `SolverType::Legacy` now runs the Serial solver, which uses the same matching,
  and still ignores `max_tree_size`. `pecos.qec.surface` decoding no longer
  rebuilds the Fusion Blossom solver for every shot, and
  `FusionBlossomDecoder.clear()` is documented as dropping the cached solver;
  decodes need no `clear()` between shots.

- **Fixed:** Python `run_gate` on `Mast`, `StabMps`, and `StabMpsCompile` now
  validates all locations before applying any gate. Overlapping locations and
  mixed one- and two-qubit locations raise `ValueError`.

- **Fixed:** Fusion Blossom now reports the cheapest parallel edge for each
  shot and uses its observable flips (#1930). Before, it reported the last
  edge added between the same two nodes whatever its weight, and an erasure or
  dynamic weight on a parallel edge could change the results of later shots.
  Ties go to the first edge added. Debug builds no longer panic on parallel
  edges. Predictions change for graphs with parallel edges, which come from
  repeated `add_edge` / `add_boundary_edge` calls (including through the
  builder), duplicate columns in `from_check_matrix`, caller-built
  `DemMatchingGraph`s with duplicate edges passed to `from_matching_graph` /
  `from_matching_graph_with_solver_type`, and the constructors
  that keep one edge per DEM mechanism: `from_dem_correlated`,
  `from_dem_correlated_with_solver_type`, `from_check_matrix_correlated`, the
  decoder specs built on them (such as `perturbed_fb_corr`), and Python
  `FusionBlossomDecoder.from_dem(..., correlated=True)`.

- **Fixed:** Fusion Blossom now handles zero static weights, erasures and zero
  dynamic weights without panicking and preserves zero costs exactly (#1908).
  Equal-cost corrections may differ from previous releases. Invalid Parallel
  partitions now return `Configuration` at solver construction instead of
  panicking. Partition `vertex_num` must equal the full vertex count, including
  the appended boundary. Omitting an isolated trailing vertex is no longer
  accepted. Edges between independent partition units return `Configuration` unless
  an interface or fusion makes one endpoint's owner an ancestor of the other.
  Multiple partitions also reject erasures and dynamic weights with
  `Configuration`. Use the Serial solver for those shots. Out-of-range
  entries in the public `virtual_vertices` field now return `InvalidGraph`.

- **Fixed:** k-MWPM now enumerates corrections in exact cost order and decides by
  logical-class likelihood, fixing ignored exclusions (which always returned MWPM),
  unweighted per-bit voting, and lost ancestor commitments in grandchildren (#1835).
  Each expansion costs about |R| constrained solves; K <= 2 is identical to MWPM
  and a conservative likelihood bound with rounding slack stops enumeration early
  without changing the full-list decision.
  Corrections containing a nonempty empty-boundary subset may not be enumerated
  because the minimum-weight-cycle child is omitted. A failing child solve now
  fails the shot. Constrained matching rejects duplicate endpoint pairs.

- **Breaking:** new `ConstrainedMatchingDecoder` trait is required by `KMwpmDecoder`;
  UF is no longer accepted. Fusion Blossom supports constrained matching only with
  the exact Serial solver (`max_tree_size: None`). `KMwpmDecoder::new` now returns
  `Result` and checks solver support at construction, for every K. It also rejects,
  for every K, graphs with duplicate endpoint pairs and graphs whose exclusion
  weight (sum of static weights plus 2) exceeds the Fusion Blossom safe bound,
  even though plain Fusion Blossom accepts these graphs.
  `add_edge` and `add_boundary_edge` return `InvalidGraph` when the safe bound
  is below 2.

- **Added:** Checked, opt-in detector-sector reduction for DEM fault distance in
  Rust and Python, with exhaustive closure validation and witness lifting to
  the full model (#1885).
- **Added:** Circuit-derived detector sectors with selection of the smallest exact
  sector for CSS fault-distance searches (#1899).

- **Added:** `pecos_simulators::try_apply_gate` applies one `pecos_core::Gate` to
  a Clifford simulator after checking it (#1605). It rejects repeated qubits, a
  wrong angle count or qubit count, and operands beyond simulator capacity
  before anything is applied. The simulator traits now document that their
  methods do not check that a batch is free of repeated qubits.
  `CliffordGateable` and `CliffordRotation` point to `try_apply_gate` for a
  checked call. `pecos_simulators::try_apply_any_gate` is the same checked call
  for simulators that implement `ArbitraryRotationGateable`, and accepts any
  rotation angle; that trait now points to it. `ArbitraryRotationGateable` has
  new default methods `ch`, `cs`, `csdg`, `ccx` and `ccz`, exact including
  global phase when their primitives are exact, shared by `try_apply_any_gate`
  and both engine dispatchers. `CircuitExecutor::run` reports
  an unsupported gate with a remedy, for example "Gate type T is not Clifford;
  use try_apply_any_gate ...", instead of "Unsupported gate type in circuit
  executor: T".

- **Breaking:** removed `pecos_simulators::BatchedOps`, `RawOps` and
  `CommandBuffer` (the `batched_ops` module). Use the standard
  `CliffordGateable` methods, or `try_apply_gate` for a checked call. In the
  last release their `SparseStab` kernels gave wrong states: `sz_batched` did
  not update the tableau correctly, `cx_batched` and `cz_batched` gave wrong
  stabilizer signs on states with Y or XX support, and the single-qubit kernels
  and `cz_batched` ignored destabilizer sign tracking. `CommandBuffer` grouped
  buffered gates by kind, so `h(&[0])` then `x(&[0])` ran X before H (#1605).

- **Fixed:** A*, PECOS UF (including correlated and BP modes), `CssUfDecoder`,
  PyMatching (including correlated mode), and the decoder-spec / `ObservableDecoder` routes
  for Tesseract and Tesseract Trellis reject shots firing detectors that no
  mechanism in the decoder's model can flip, raising `ValueError` in Python
  (#1266). Logical-subgraph and beam-search unflippable-detector errors name
  global indices. Other inner errors may still use local indices. With phase 2,
  `beamsearch` skips a phase-1 window if a fired detector has no incident edge
  in that window's matching graph. Phase 2 decides feasibility on the residual
  syndrome and its decoder family determines the error wording. CSS concatenated
  routes name concatenated indices. Separate-sector routes identify the sector.
  The default Rust `decode_batch_to_observables` prefixes per-shot errors.
  Python logical `decode_batch` and CSS `decode_count_batch` prefix per-shot
  errors. Logical `decode_count` and `decode_count_parallel` name unflippable and
  wrong-length shots; parallel logical batches choose the first failing chunk in
  shot order. Inner batch errors are rebased to global shot indices, including
  sub-batch diagnostic messages. PyMatching dense/packed batches use typed shot
  context for unflippable errors. Python shot context retains internal-message
  formatting.
  This includes `irreducible=drop` shots whose fired detector's mechanisms were
  all dropped. The `union_find` spec drops impossible mechanisms and folds certain
  mechanisms into a deterministic bias (#1868). Union Find
  rejects invalid caller-built PCM lengths and row/column indices with `InvalidInput`
  before FFI. BP-OSD, BP-LSD, soft-information BP, Flip, BeliefFind and quantum MBP also
  validate caller-built matrices. All of them, Union Find included, reject a matrix whose
  rows plus columns plus entries exceed the C++ `int` limit (`i32::MAX`); for MBP the
  limit applies to the combined HX/HZ matrix.
  Union Find rejects unflippable-detector and non-binary shots before C++, so it
  no longer hangs on these shots. Native Tesseract `decode_detections` and the
  Python `TesseractDecoder` and `TesseractTrellisDecoder` classes continue reporting
  `low_confidence`.

- **Fixed:** `beamsearch:k=0` and a Rust `BeamSearchWindowedDecoder` with
  `beam_width` set to 0 are now rejected. Previously, both built successfully
  and returned an empty observable mask for every shot.

- **Breaking:** `DecoderError` gains a `Shot { shot, source }` variant for batch
  errors, retaining the source error category. Exhaustive matches need a new arm.

- **Breaking:** the Rust `LdpcError` enum has a new variant,
  `InvalidSyndrome(String)`, for invalid syndromes above. Exhaustive matches on
  `LdpcError` need a new arm; the error converts to `DecoderError::InvalidSyndrome`
  and raises `ValueError` in Python.

- **Fixed:** Fusion Blossom (and k-MWPM, which uses it) now returns an error naming
  the fired detectors when a syndrome has an odd number of detection events in a
  part of the matching graph with no boundary, instead of panicking or hanging
  (#1834; the Fusion Blossom and k-MWPM part of #1266). Defects on virtual
  (boundary) vertices, such as those of standard-code decoders, are now rejected;
  previously they could hang or return results the library does not define.

- **Breaking:** the Rust `FusionBlossomError` enum has a new variant,
  `NoMatching { detectors }`, for the no-matching error above. Exhaustive matches
  on `FusionBlossomError` need a new arm; the error still converts to
  `DecoderError::InvalidSyndrome` and raises `ValueError` in Python.

- `pecos_rslib.array` converts rectangular nested lists of plain floats, ints or
  bools in a single typed pass, as it already did for flat lists, so a
  100 x 1000 list of floats no longer costs about five times a flat list of the
  same values. An explicit `dtype` takes this pass when it is the type the values
  would infer, or `u64` for non-negative ints. Results and errors are unchanged.
  A top-level `list` subclass now goes through the general conversion, which uses
  its `len()` and `__getitem__`, as nested rows and explicit dtypes already did.

- **Breaking:** PyMatching now derives absent matching weights as `ln((1-p)/p)`
  when a probability is supplied (unlike upstream's default 1.0), preserves explicit
  weights, and halves reported decode `weight` to its true value (#1628).
  Explicit probabilities outside [0, 1] and non-finite weights are rejected;
  probabilities 0 and 1 require an explicit weight and are stored and sampled.
  Rust `EdgeConfig.weight` and builder edge-weight arguments are now `Option<f64>`;
  `EdgeData.error_probability`, returned by Rust-only `get_edge_data` and related
  accessors, is also `Option<f64>`. Rust-only `add_noise` rejects graphs missing
  any edge probability instead of returning silent zero samples (#1777).
  Petgraph exports stored matching weights without reconstruction; probabilities
  0 and 1 round-trip as `Some`. Derived weights use upstream's exact formula;
  probabilities too small to derive a finite weight require an explicit weight.
  `use_virtual_boundary=false` adds one shared boundary node only when needed,
  keeping every row in every round as a detector; node counts change, and the
  Rust-only boundary accessors report the new boundary set and return false
  from `has_boundary_edge` for ordinary edges to that node (#1775).

- **Fixed:** PyMatching no longer decodes with NaN weights or drops detectors
  with `use_virtual_boundary=false` (#1628, #1775), and noise sampling recovers
  after replacing missing probabilities (#1777). Fusion Blossom rejects
  overflowing node counts, unallocatable observable outputs, invalid standard-code
  parameters, generated observable indices above 63, invalid defect/edge indices,
  simultaneous erasures and dynamic weights, negative/odd integer dynamic weights,
  non-finite edge weights, self-loops, and Parallel solving without a partition
  config as errors instead of panicking or aborting (#1776). Floating dynamic
  weights on the advanced and update paths must be finite and non-negative,
  round down to even integer milliunits, and fit i32; static and raw dynamic
  weights must stay within the library's vertex-dependent overflow bound. Edges
  added after a decode are now used by later decodes instead of being ignored,
  and out-of-shape sparse matrix indices are errors instead of panics (#1776).
  PyMatching builder presets return `Configuration` errors for repetition size
  0, zero lattice dimensions and overflowing lattice node counts instead of
  panicking (#1776).
  Huge standard-code and solve-time library allocations remain outside this fix.

- Per-gate boolean `noiseless` attributes now suppress owned noise sources in
  DEMs, samplers, MEMs, lookup decoders, fault catalogs, CSR export and Stim
  export. Ideal gates, record offsets and configuration validation are unchanged.
  The attribute applies to every application in a TickCircuit gate batch;
  absent or false leaves noise enabled. Non-boolean values are rejected.
  Inline channels and explicit location channels obey the flag while retaining
  channel validation and fitting. Loss-conditioned DEM and engine-backed loss
  entry points reject per-batch `noiseless=true`; use `GeneralNoiseModel` type
  or operation exemptions there.
  Experimental `fault_catalog` and `sim_neo` stochastic `meas_sampling` honour
  the attribute. `sim_neo` engine backends with `.noise()`, marked inline
  channels, coherent sampling and EEG analyses reject marked batches because
  their noise paths use attribute-free gate lists or engine commands. Ideal
  engine runs accept marked gates.
  `pecos.qec.analysis.fit_dem_from_simulation` follows its selected sampling
  backend's rules; `build_adaptive_dem` rejects marked batches
  because its EEG targets cannot honour them. The exp circuit rebuild carries
  only true `noiseless` marks; other batch attributes do not affect its batching
  or measurement record order.
  `DemBuild::with_idle_after_2q` inserts separate Idle gates that carry no
  attributes and are always noisy, even after a noiseless gate.
  **Breaking:** Rust `DagFaultInfluenceMap::export_csr` now returns `Result`.
  CSR export preserves location numbering with empty rows for marked locations.
  Python `get_locations`, `get_location` and `export_csr` may now raise `ValueError` for a
  non-boolean attribute. Pure propagation queries remain independent of the flag.
  Python `FaultLocation` (`PyFaultLocation`) exposes a new `noiseless` property.
  The public `DagFaultInfluenceMap::validate_noise_attributes` method validates
  resolved attributes before noise consumers use them.
  **Breaking:** `DagSpacetimeLocation` has a new public `noiseless` field, which
  must be supplied by struct-literal construction. `FaultCatalogError` adds a
  `NoiseAttribute` variant. Catalog positions compact when marked gates are
  omitted; entries retain their original `(tick, gate_index)` provenance.

- Added experimental detector-conditioned quantum processes and exact reference
  compilation in `pecos.experimental.detector_models`, with explicit coherent,
  leakage, vacancy, and readout semantics, JSON serialization, and a compact
  coherent bit/phase repetition generator. Includes a Guppy/Selene state-vector
  example; conventional DEM construction and decoder APIs are unchanged.

- **Breaking:** Every `pecos_rslib` dtype argument (`array`, `asarray`,
  `num.array`, `Array`, `zeros`, `ones`, `arange`, `astype`, `issubdtype`, and
  `DType` comparison) now resolves dtypes the same way. Short strings use PECOS
  names: `"u8"` is uint8 and `"i8"` is int8 everywhere (`asarray(..., dtype="u8")`
  used to give uint64). NumPy byte-width typestrings such as `"i4"` or `"<i8"`
  raise `ValueError` naming the long spelling to use. `pc.zeros`, `pc.ones`,
  `pc.arange` and `Array.astype` now accept PECOS scalar types (`pc.u8`) and
  NumPy dtypes, as their stubs promised. `pc.complex64` is now a `DType`, like
  `pc.bool_`; before, it was silently the complex128 scalar class, so
  `isinstance(x, pc.complex64)` now raises.

- **Changed:** `asarray`, `num.array`, `sum`, `power` and `where_array` convert
  lists natively instead of calling NumPy. Nested sequences deeper than 64
  dimensions, including self-referential lists, raise `ValueError` instead of
  crashing the interpreter. `power` and `where_array` raise `TypeError` for
  complex input instead of dropping the imaginary part. `num.array` and `asarray`
  accept any scalar a list element may be (including PECOS and NumPy scalars) and
  return a 0-d array. Integer `sum` raises `OverflowError` when the total does
  not fit, instead of panicking, and the empty float sum is `0.0`.

- **Fixed:** Loss-conditioned DEMs jointly replay selected losses with coupled
  dynamics, including shared spread draws and overlapping flag covers (#1763).
  Coupled detector effects are handled by localised group merging and repeated
  joint replay. Completed paths refine dynamics groups on shared flags, seed
  blocking and lost/seed actions to a fixed point over surviving paths; discarded
  refinement walks still count against `ShotLimits::max_joint_walks`. `PrunedDynamics`
  identifies omitted interactions from pruned paths, bounded by
  `pruned_mass_upper_bound`. Catalog group order remains unchanged.
  `ShotDem.assignments` holds the final product groups, capped by
  `ShotLimits::max_assignments`; `CrossGroupEffects` is reported at path level.
  `AssignmentError::TooManyAssignments { group_sizes, .. }` identifies effect-merged
  products; its diagnostics report the member sizes and their product.
  Loss-weight underflow retains representable catalog paths and is reported in
  `BranchReport::underflowed_roots`. At shot time it is actionable when a
  relevant catalog path underflowed and no explanation remains. Once covers
  exist, an empty group reports joint underflow if any walk in the final
  refinement pass recorded a vanished path whose accumulated flags fit the shot
  and whose cone meets any shot probe, independently of group order. Catalog
  connector relevance also includes probes outside the empty group. Nonfinite
  dynamics-group totals report overflow; pruned-mass diagnostics never fail
  construction. Effect-merged alternatives multiply their members' posteriors,
  avoiding underflow or overflow of raw prior-odds products.
- **Added:** `BranchReport::underflowed_roots` records positive loss weights
  lost to floating-point range, including vanished seeds. Loss DEM diagnostics
  `HiddenRoots`, `PreemptedLoss`, `CrossGroupEffects`, `LosslessBackground`,
  and `PrunedDynamics`,
  with omitted-mass reports;
  `JointWalkLimit` and `JointWalkBranchLimit` shot errors;
  and the required `ShotLimits::max_joint_walks` bound. `NoAssignment` carries
  `pruning_possible` for remedy text based on compatible recorded pruning.
  Deferred empty-group errors use all groups' pruning from the final refinement
  pass, including cross-group keys inside the shot flags. Zero-mass pruned keys
  arise only when a positive pruned mass underflows on multiplication by later
  seed priors; a path that vanishes before pruning is solely range loss.
  Shot assignments expose dynamics-group paths or effect-merged products. Combining identical affine
  alternatives remains internal to the mixer input.

- **Breaking:** `NoiseConfig` gains the public `measurement_noise_kind` field;
  downstream complete struct literals must supply it (use `StateFlip` to preserve
  previous behavior). `DirectSourceFamily` gains `MeasurementRecordFlip`;
  downstream exhaustive matches must handle the new variant. Python contribution
  provenance can now report the source-family string `"MeasurementRecordFlip"`.

- **Added:** `NoiseConfig::measurement_noise_kind` distinguishes persistent `StateFlip`
  measurement noise (the unchanged default) from `RecordFlip`, supported by `DemBuilder`.
  The loss DEM bridge now uses record flips to match `GeneralNoiseModel`, including
  repeated unprepared measurements and circuits where pre-measurement Paulis would
  propagate to later records, including downstream cross-qubit operations.
  Bridge measurement contributions carry the `MeasurementRecordFlip` source family
  with empty `paulis`, because readout noise has no physical Pauli.
  Other `NoiseConfig` consumers reject positive record-flip measurement noise with
  guidance to use `DemBuilder` or `StateFlip`.

- **Changed:** Guppy/HUGR/Selene WASM options are now one frozen `WasmOptions` object.

- **Changed:** A batch that repeats a qubit no longer reaches a simulator through
  the engines or the Python wrappers (#1605). The engines stop merging consecutive
  MZ-family commands into one simulator call when the next command repeats a
  measured qubit; `run_gate` on SparseStab, Stabilizer, StabVec, PauliProp,
  StateVec and SparseSim, the PauliProp list methods and the CUDA
  `CuStateVec` list methods raise `ValueError` ("requires distinct qubits;
  duplicated qubits: [...]") for a qubit repeated anywhere in the batch, for
  example `run_gate("SYY", {(1, 2), (0, 1)})`. StateVec, SparseSim and the CUDA
  `crx`/`cry`/`crz` methods applied such input one location at a time before; it
  is now rejected like every other batch. EEG `StabilizerGroup::from_circuit`
  validates each gate before running it, so it now also rejects an `Idle` gate
  without a duration.

- **Changed:** The PECOS Selene runtime (`pecos-selene-runtime`) now rejects every
  call except `exit` after any call fails, with a message naming the first error,
  and `shot_start` rejects a shot that was never ended with `shot_end`. Both were
  documented caller obligations; reusing a failed instance, for example through
  Selene's interactive `next_shot`, now fails instead of continuing.

- **Breaking:** PyMatching `add_noise` syndromes have one entry per node
  (`num_nodes`, boundary nodes included and always 0) instead of
  `num_detectors`, as upstream PyMatching's `add_noise` returns (#1771); with no
  boundary the length is unchanged. With a boundary the old buffer was too short
  and upstream wrote past it. `DecodeBuffer::new` and
  `PyMatchingDecoder::create_decode_buffer` now return `Result`, with
  `PyMatchingError::InvalidGraph` when the observable buffer cannot be
  allocated. The check-matrix constructors reject `weights` or
  `error_probabilities` longer than the column count with
  `PyMatchingError::Configuration` (`ValueError`); before, the extra entries
  were ignored. `PyMatchingBuilder::from_check_matrix` now applies a config with
  one repetition, which it used to ignore, so that config's `weights`,
  `error_probabilities` and `use_virtual_boundary` take effect and are checked.

- **Fixed:** PyMatching inputs that ended the process now raise errors (#1771).
  `add_edge`, `add_edge_with_config`, `add_boundary_edge`, the builder and
  `pymatching_from_petgraph` reject node `usize::MAX` (`BOUNDARY_NODE_MARKER`,
  `2**64 - 1` from Python, which segfaulted) and observable `usize::MAX` (which
  panicked after inserting the edge) with `PyMatchingError::InvalidGraph`
  (`ValueError`) before the edge is added. A node too large to allocate, such as
  `2**64 - 2`, names the node and the node count it needs. Decoder outputs are
  allocated in Rust: a graph whose observable or node count makes one shot's
  output unallocatable is `InvalidGraph` (`ValueError`) from `decode` past 64
  observables, `decode_batch_with_config` and `add_noise`, instead of
  `RuntimeError` or an abort, and a batch too large only because of `num_shots`
  or `num_samples` is `PyMatchingError::Configuration` (`ValueError`).
  `from_check_matrix_with_config` (Python
  `from_check_matrix_with_repetitions`) rejects `repetitions=0`, a rows times
  repetitions product that overflows, per-column `weights` or
  `error_probabilities` shorter than the column count, and a column count too
  large to allocate with `Configuration` (`ValueError`) instead of panicking or
  aborting. A matrix with no rows no longer loops over every repetition.
  `get_shortest_path` no longer returns an empty path on an upstream
  failure: a matcher-build failure such as an edge weight above upstream's
  maximum is `InvalidGraph`; two boundary nodes, and a target reachable only
  through a boundary node (which segfaulted), are `Configuration`. When one node
  is a boundary node it returns upstream's path to the nearest boundary, instead
  of `Configuration` when the given boundary node itself is not connected.
  After `set_all_error_probabilities`, `get_shortest_path` uses the new weights
  instead of the weights of its first call. `FusionBlossomDecoder` with no nodes
  reports an out-of-bounds node instead of panicking while formatting the
  error.

- **Breaking:** More decoder input errors keep their category, and syndrome
  length errors convert to one `DecoderError` variant (#1749). PyMatching now
  classifies upstream Stim and PyMatching failures by the phase that failed. Any
  failure while it parses or builds a graph from DEM text, creates a graph, adds
  an edge, sets the boundary, computes the edge weight normalising constant or
  builds the matcher is the new `PyMatchingError::InvalidGraph`
  (`DecoderError::InvalidGraph`, `ValueError`) instead of an FFI error
  (`RuntimeError`), including allocation failures from caller sizes. Examples
  are a decomposed error with an undetectable component under
  `pymatching_correlated`, an unterminated `repeat` block, `add_edge(2**63, 1,
  [])`, an edge that `add_edge` or `add_boundary_edge` refuses under
  `MergeStrategy::Disallow`, and `error(1) D0`, whose weight exceeds upstream's
  maximum when the matcher is first built for decoding (a batch with no shots
  never builds it).
  `PyMatchingDecoder(2**62)` raises `ValueError` instead of ending the process.
  Failures while decoding a syndrome, or sampling noise, stay `RuntimeError`. A rejected
  internally generated window or logical sub-DEM is reported as an internal
  error when its decoder is built. These public Rust signatures now return
  `Result`:
  `PyMatchingDecoder::get_edge_weight_normalising_constant` and
  `PyMatchingDecoder::set_boundary`; before, an upstream failure in them ended
  the process, and `set_boundary` rejects `usize::MAX`.
  `PyMatchingDecoder::is_boundary_node` returns `false` for a node outside the
  graph instead of reading past the node list.
  `subgraphs_from_membership`, and the logical-subgraph decoders and partition
  functions built on it, check the prior of every mechanism with a positive prior
  and at least one detector before projecting, so a prior above 0.5 is rejected
  whatever the membership, including on mechanisms that the membership drops or
  projects to three or more detectors. A dense syndrome of the wrong length now
  converts to `DecoderError::InvalidDimensions { expected, actual }` ("Invalid
  input dimensions: expected N, got M") on Fusion Blossom (new
  `FusionBlossomError::InvalidDimensions`, also used when converting from
  `DecoderError`), Relay-BP and min-sum BP (new `RelayBpError::InvalidDimensions`
  for a syndrome length mismatch, which was `InvalidSyndrome`), the LDPC flip,
  union-find,
  BeliefFind and MBP decoders (`LdpcError::InvalidDimensions` instead of
  `InvalidInput`), the loss-DEM `BiasedDecoder` (instead of
  `InvalidConfiguration`) and the experimental windowed frontier decoder. Raw
  backend errors keep their own messages, for example PyMatching's `Invalid
  syndrome: expected length N, got M` and MWPF's `Invalid syndrome length:
  expected N detectors, got M`.
  Nonbinary entries keep their own error, with new messages: `syndrome entries
  must be binary; nonbinary entries: [...]` on `BiasedDecoder` and `syndrome bit
  value is invalid` on the windowed frontier decoder. An exception that a Python
  decoder provider's `_pecos_decode_obs` or `_pecos_decode_outcome` raises,
  including a `TypeError` for a result of the wrong type, now reaches the caller
  of `SampleBatch.decode` or `DemSampler` decoding as the same exception object
  with a note naming the shot (`decoder failed on shot N`), instead of a
  `RuntimeError` wrapping its text; so does an exception from the wrapped
  `decode()` of `PyForeignDecoder.decode`, whose `PyForeignDecoderError` is now
  an enum. The experimental `pecos_rslib_exp` decoder specs and the direct
  `BpTrellisDecoder` and `FrontierDecoder` classes (`from_dem`, `from_factors`,
  `decode_syndrome`, `decode_batch`) classify decoder errors like the standard
  decoders (caller input `ValueError`, internal failures `RuntimeError`)
  instead of raising `RuntimeError` for every error but malformed DEM text, and
  a sparse defect index outside the model (`decode_from_defects`) is now
  `ValueError`. Negative integers for unsigned Python parameters still
  raise `OverflowError`; the decoder guide now says so.

- `pecos-random` implements `RapidRng`, the generator behind `PecosRng` and
  `PecosScalarRng`, itself instead of wrapping the `rapidrand` crate, and exports
  it as `pecos_random::RapidRng`. Seeded `PecosRng` and `PecosScalarRng` streams
  are unchanged. `CuStateVec` now draws its measurement random numbers from
  `PecosRng` instead of `fastrand`, so seeded `CuStateVec` runs give different
  outcomes than before.

- **Fixed:** WASM execution shares one engine and timeout thread, supports forked children, and avoids per-call type lookups.
  macOS handles WASM traps with POSIX signals instead of Mach ports; unloading the runtime library after engine creation is a no-op.
- **Added:** Non-collapsing `DetectLeaked`, `DetectLost`, and `DetectLeakedLost` gates,
  with location-based readout matrices, no gate noise, and no Boolean measurement record.
- **Fixed:** DAG-to-tick conversion preserves positional outcome order between Z
  heralds and record-bearing measurements on different qubits.
- **Added:** Foundations for loss-conditioned DEMs. `GeneralNoiseModel::description()`
  returns a read-only snapshot of the built, scaled settings, including loss. The new
  `pecos_qec::loss_dem` module adds:
  - a `TickCircuit` runner that labels each engine outcome as a record, loss probe or herald;
  - a Pauli-noise bridge to `NoiseConfig`;
  - location channels in `DemBuilder`, carrying recovery false alarms and Pauli loss events;
  - symbolic parity and GF(2) helpers.

  `pecos-qec` now depends on `pecos-engines` unconditionally.
- **Added:** `pecos_qec::loss_dem::LossCatalog` enumerates the loss events a built
  `GeneralNoiseModel` can produce on a `TickCircuit`, follows each one through the engine's loss
  rules (spread, recovery, reload), and builds a DEM for each resulting branch. Branches that
  raise no loss flag are added to the background DEM. Recovery false alarms are tagged, so a
  per-shot DEM can leave them out where a qubit was lost.
- **Added:** Loss-conditioned decoding in `pecos_qec::loss_dem`.
  - `ShotDemBuilder` explains each shot's loss flags by exact cover and mixes the candidate
    branches into a per-shot DEM, folding certain flips into a detector and observable bias.
  - `LossDecoder` decodes with any `DecoderSpec` and compares against a loss-blind baseline.
  - On a d=3 surface-code memory with loss as the dominant noise, loss-aware decoding cut the
    logical error rate from 8.15% to 0.30%.
- **Added:** Opt-in `incremental_score` for Trellis, Frontier and BpTrellis decoders
  (`incremental_score` on the config in Rust, `incremental_score=True` on the Python
  detailed decoders; default off). Each retained state carries its pruning score and
  updates it per column instead of re-summing it over every active detector. Measured
  single-core decode time dropped about 3.4x on a Gross-code memory model at `k=512`
  and 1.2x to 1.4x on a distance-7 surface code; it is slightly slower on narrow
  models such as distance 3. Scores match the default up to floating-point rounding,
  so pruned results can differ at near-ties; unpruned results are unchanged. Requires
  the binary float kernel: the integer metric, N-ary factor models and fixed-lag
  streaming reject it. Rust code that builds `TrellisConfig`, `FrontierConfig` or
  `BpTrellisConfig` with a full struct literal must add the new field.

- **Changed:** Trellis, Frontier and BpTrellis binary decoding with the float
  metric (the default) appends each child state key in one step when the key has
  one logical word and one to three detector words. Measured single-core decode
  time dropped 3% to 7% on distance-3 to distance-7 surface-code and Gross-code
  memory models, with and without `incremental_score`. Results are bit-identical.

- **Changed:** Trellis, Frontier and BpTrellis binary decoding with the float
  metric (the default) merges states that reach the same key while it expands
  each column, through a reusable hash table, and no longer sorts every column's
  branches. Decode instruction counts dropped 25% on a distance-7 surface-code
  memory model at `k = 512` and 15% at `k = 16`, 15% on distance 5 at `k = 512`
  and 8% on the Gross code, with `incremental_score` on; measured single-core
  decode time on distance 7 dropped by a fifth to a third at `k = 64` to
  `k = 512` and by a few percent at `k = 16`. Results are bit-identical,
  including conditional-retirement previews and outcomes. N-ary and integer
  metric decoding are unchanged.

- **Changed:** With `incremental_score` on, Trellis, Frontier and BpTrellis
  binary decoding with the float metric resolves each column's carried-score
  rows once (key word, bit mask, and the two values with the observed bit
  folded in) instead of looking them up for every state. Whole-run instruction
  counts for three shots, decoder construction included, dropped 18% on a
  distance-7 surface-code memory model at `k = 512` and 13% at `k = 16`, 18% on
  distance 5 at `k = 512`, and 5% on the Gross code at `k = 16` and `k = 512`.
  Measured single-core decode time per shot at `k = 512` dropped 16% on
  distance 7, 17% on distance 5 and 11% on the Gross code, and 14% on
  distance 7 at `k = 16`.
  Results are bit-identical: every carried sum applies the same operations to
  the same values in the same order.

- **Breaking:** Trellis, Frontier and BpTrellis results no longer report
  `dropped_log_mass` by default, and float metrics no longer pay to accumulate it.
  The integer max-log metric still keeps its cheap running maximum. Set
  `dropped_mass` on the config (Rust) or `dropped_mass=True` (Python detailed
  decoders) to get it. The field is now `Option<f64>` / `float | None`. The Rust
  methods that skipped it per call (`*_without_dropped_mass`,
  `attempt_prediction_only`, `*_prediction_without_evidence`) are removed because
  the default now skips.

- **Fixed:** Validating a just-installed managed LLVM now waits out the "text file
  busy" window left by extraction before running `llvm-config` and `clang`, instead
  of occasionally reporting a good installation as failed.
- **Fixed:** Union-find now rejects NaN weights instead of sorting them (undefined
  behaviour), and BeliefFind reports a BP-produced NaN log-probability ratio as an error.
- **Breaking:** MBP now updates stored edge messages and excludes the current
  edge during message passing; it previously decoded from priors alone, so
  results change. Product-sum and min-sum now floor denominators at `1e-12`. The
  product-sum negative saturation guard also preserves the sign, but this branch
  is unreachable through the public API: each factor is at least
  `tanh(log(1e-12) / 2) > -1` (approximately `tanh(-13.8)`), so this defensive
  correction has no observable decoding effect. NaN log ratios raise a decoder
  error before the hard decision. MBP now requires a finite `error_rate` in `(0,
  1)` and positive XYZ weights whose normalized Pauli probabilities are strictly
  positive with finite `(1-p)/p` ratios. For pure dephasing use small positive
  X/Y weights satisfying this condition. Build-time patches update the shared
  dependency cache and affect other local checkouts.
- **Fixed:** DEM text written by `generate_repetition_code_dem`,
  `generate_surface_code_dem`, the surface circuit builder, the correlation
  DEM export in `pecos-qec`, the experimental `pecos-eeg` and `pecos-zx` crates
  and the DEM decomposition diagnostics example now uses the shortest exact
  representation of each probability instead of fixed precision. Before,
  `generate_*_code_dem` and `pecos-zx` wrote six decimal places, so priors at or
  below about 5e-7 became `error(0.000000)`; the other writers kept six, seven or
  eleven significant digits.
- **Breaking:** `DetectorErrorModel.to_string()` (and `str()`), `to_pecos_string`,
  and the decomposed forms (`to_string_decomposed` and its source, source-graphlike,
  terminal-graphlike, graphlike-search, two-detector-policy and maximal variants)
  now write each prior as the shortest text that parses back to the same `f64`
  (issue #1260). Before, priors in `[1e-4, 1e6)` kept six decimal places, so
  `0.000123456` was written `0.000123` (three to six significant digits), and
  smaller priors kept seven significant digits in scientific notation.
- **Breaking:** Contributions with the same effect are now XOR-combined as
  `p1*(1-p2) + p2*(1-p1)`, folded from 0 in ascending probability order, so a
  combined probability depends only on the contributions, not on the order they
  were added: models assembled from cached slices now match a full compile
  exactly. This order is used by the `DetectorErrorModel` text writers named in the
  previous entry (`to_string_terminal_graphlike_decomposed` then merges the
  per-effect totals that render to the same targets in effect order),
  `to_mechanisms()`, the `combined_probability` of
  `contribution_render_summaries()`, the `DemSampler` engines built by
  `DemSamplerBuilder` and `SamplingEngine::from_influence_map`, and `MemBuilder`.
  Plain sums such as the summaries' `total_probability` are still added in
  contribution order, the public `MeasurementNoiseModel::add_mechanism` still
  combines in call order, `ParsedDem` and the `pecos-decoder-core` DEM parsers still
  combine repeated mechanisms in text order, and the Python generic native-noise
  DEM and fault explanations still combine branch probabilities in channel order.
  DEM text changes, as do `to_mechanisms()` probabilities and
  `contribution_render_summaries()["combined_probability"]` in their last digits,
  and `to_structured_decoder_dem()` probabilities, which are now exact; decoders
  built from this text get slightly different weights. `DemSampler` and
  `MemBuilder` mechanism probabilities also change in their last bits, so seeded
  shots can rarely differ.
- **Breaking:** Python decoder surfaces now raise `ValueError` for caller input
  errors on spec-built, batch, sampler and logical paths, including wrong
  syndrome lengths and empty reduced support. This also covers `CssUfDecoder`
  construction, `decode_css`, `count_erasures` and `decode_count_batch`, as well
  as raw `pecos_rslib.decoders` classes, which classify each backend error by its
  `DecoderError` conversion (for example, `PyMatchingDecoder.from_dem` with an
  invalid `error_probability`, or a wrong-length syndrome). Internal failures
  remain `RuntimeError`. Logical-subgraph, windowed logical-subgraph,
  logical-algorithm and logical-circuit decoders reject a syndrome whose length
  differs from their detector count instead of zero-padding or truncating it, and
  `SampleBatch.compare_decoders` rejects a detector-count mismatch before
  decoding. `DemAwareDecoder.from_dem(..., "union_find")`
  rejects `error_rate` because this entry point has no prior override; the spec
  `union_find` uses DEM priors as edge weights. The Rust
  `CheckMatrixObservableDecoder` adapter now requires inner errors convertible
  to `DecoderError`, preserving their category.
  `WeightedUnionFindDecoder::new` now returns `Result` and rejects an LLR vector
  that is neither empty nor one entry per bit, and
  `CssUfDecoder::count_intersection_erasures` now returns `Result` and rejects
  syndromes of the wrong length. `CssUfDecoder::x_num_detectors` is new.
  `From<TesseractError> for DecoderError` maps `InvalidConfig` and `InvalidInput`
  to `InvalidConfiguration`; Tesseract detection-array errors are now
  `TesseractError::Dem(DecoderError::InvalidSyndrome)`. The `ObservableDecoder`
  impls for Fusion Blossom, MWPF, PyMatching, Tesseract and weighted union-find
  return typed variants instead of `DecodingFailed`. Wrong lengths are rejected
  by `Decoder::decode` on both Tesseract decoders, `CssUfDecoder::decode_css`,
  the logical-subgraph, windowed logical-subgraph, logical-circuit and
  beam-search decoders, `LogicalAlgorithmDecoder::decode_shot`/`decode_obs`,
  `ParallelLogicalSubgraphDecoder::decode_parallel` and
  `CommittedLogicalSubgraphDecoder::decode_active`/`commit_range`. All of
  these except `ParallelLogicalSubgraphDecoder`, which has no
  `ObservableDecoder` impl, also report their width through
  `ObservableDecoder::num_detectors`. PyMatching
  `decode`, `decode_to_matched_pairs`, `decode_to_edges` and
  `decode_batch_with_config` accept a dense syndrome or stride of
  `num_detectors` to `num_nodes` entries, as upstream PyMatching does, so a
  boundary node below a detector no longer hides the top detectors; other
  lengths are rejected (previously only longer ones). Python
  `PyMatchingDecoder.decode_batch` takes an optional `syndrome_length` keyword,
  defaulting to `num_detectors`, that accepts the same range, and raises
  `ValueError` naming `num_shots` and `syndrome_length` unless the input has
  exactly `num_shots * syndrome_length` entries;
  `decode_into` and `decode_with_buffer` check the syndrome, and
  `decode_with_buffer` also the buffer's width, before writing to the caller's
  buffer. Their observable buffer now holds one byte per observable, like
  `DecodingResult::observable`, and must be at least the new
  `PyMatchingDecoder::num_decoded_observables` bytes, the length `decode`
  returns. Before, it was sized as packed bits, but the result was copied one
  byte per observable, so every observable past the first
  `ceil(num_observables / 8)` was silently dropped. It was also sized from the
  graph's `num_observables`, which `new` and check-matrix decoders pad to 64,
  so `DecodeBuffer` and `decode_with_buffer` results were 64 entries wide
  where `decode` returns the configured count.
  `StreamingLogicalDecoder::feed_dense`, `feed_sparse` and `feed_detection` now
  return `Result` and reject wrong lengths and out-of-range indices; Python
  `LogicalAlgorithmDecoder.feed_dense` and `feed_sparse` raise `ValueError`.
  `LogicalAlgorithmDecoder::new` and `LogicalCircuitDecoder::new` reject a
  descriptor whose detector total differs from their decoder's or strategy's,
  so a windowed `LogicalCircuitDecoder` no longer zero-pads a short descriptor:
  `DecodeStrategy` gains a defaulted `num_detectors`,
  `WindowedLogicalSubgraphStrategy::new` takes the full-DEM detector count, and
  `CommittedLogicalSubgraphDecoder::new` takes only the inner decoder, whose
  width it adopts. A DEM prior above 0.5 is now a configuration error
  (`ValueError`) for Fusion Blossom's DEM constructors (also `k_mwpm`,
  `perturbed_fb_corr` and the `belief_matching` families) and for correlated
  PyMatching; `parse_correlated_dem` rejects one too. Previously a prior of 1.0
  or more on `from_dem`, `from_dem_correlated`, `from_check_matrix_correlated`
  and the spec families built on them, `belief_matching` included, was accepted
  silently, as was a prior above 0.5 with weight factors on
  `from_check_matrix_correlated`, whose negative weight was clamped to a small
  positive one (on `from_parsed_correlated` the double count fixed below made
  it an invalid-graph error instead). Other priors above 0.5 gave a Fusion
  Blossom invalid-graph error, already a `ValueError` when building directly
  but a `RuntimeError` as a logical decoder's inner decoder, or a
  correlated-PyMatching FFI error (`RuntimeError`); the `belief_matching`
  families rejected them in their BP stage, already as `ValueError`, and now
  report the matching prior. Each DEM mechanism's own prior must be at most
  0.5, as upstream PyMatching requires of each instruction when correlations
  are enabled. `DemMatchingGraph::from_dem_str` and commit windows now check
  every mechanism with a one- or two-detector component, and logical-subgraph
  extraction every mechanism with a detector, before parallel mechanisms are
  merged, so two `error(0.7) D0 D1`, whose merged prior is 0.42, are now
  rejected by `FusionBlossomDecoder::from_dem`, the uncorrelated spec Fusion Blossom
  families and `k_mwpm`, the `belief_matching` families, the union-find, A*
  and windowed decoders, and logical-subgraph decoders whatever their inner
  decoder. The correlated Fusion Blossom paths already checked each mechanism.
  Commit windows check every column, so a windowed decoder with an uncorrelated
  PyMatching inner now also rejects a single prior above 0.5, which the
  non-windowed `pymatching_uncorrelated` still accepts. PyMatching
  `decode_batch_with_config` (and Python `decode_batch`) predictions now have
  the width `decode` returns instead of the graph's padded width, and `add_edge`
  and `add_boundary_edge` widen that width to cover any observable index they
  are given; before, flips on such an observable were dropped by `decode`.
  `MwpfDecoder` accepts detectors that no mechanism can flip and models with no
  edges at all (including parallel mechanisms that cancel exactly), which used
  to panic when building the solver, and reports such a detector as the new
  `MwpfError::InvalidSyndrome` only if it fires; a syndrome of the wrong length
  is the new `MwpfError::InvalidDimensions`. Logical decoders raise
  `RuntimeError` when an internally generated sub-DEM fails to build for another
  reason. A Tesseract `decode_detections` or `decode_with_order` index outside
  the model is `InvalidSyndrome` instead of `DecodingFailed`.
  `DecoderError::BatchSizeMismatch` now means a flat batch buffer of the wrong
  byte count, and PyMatching reports that case with it instead of
  `Configuration`. `From<DecoderError> for FusionBlossomError` maps graph,
  syndrome, matrix and decoding variants to the matching `FusionBlossomError`
  variants, and internal ones to a new `Internal` variant; all were previously
  `Configuration`.

- **Fixed:** Logical-subgraph sub-DEMs now declare their full detector and
  observable widths, so spec families no longer reject shots whose last local
  detector has no edges.

- **Fixed:** `FusionBlossomDecoder::from_parsed_correlated` counted the first
  mechanism on each edge twice when merging, so each lone prior p became
  2p - p² (0.1 became 0.19), and any lone prior above about 0.293 was rejected
  as above 0.5 although it was legal; each mechanism now enters the merge once.
  Parallel mechanisms now merge as independent events,
  `p1 * (1 - p2) + p2 * (1 - p1)`, as its documentation and `DemMatchingGraph`
  already did, instead of `p1 + p2 - p1 * p2`, so `error(0.3) D0 D1` with
  `error(0.3) D0 D1 L0` merges to 0.42 and is accepted instead of rejected as
  0.51. `MwpfDecoder` merged parallel mechanisms the same wrong way and now
  also merges them as independent events, so its weights change for DEMs with
  parallel mechanisms.

- **Added:** Independent qubit loss in `GeneralNoiseModel`, configured from Rust, JSON
  and Python: measurement, preparation, idle and gate-event sources; recovery,
  optional reload on prep, partner spreading and lost-state readout. Loss is rejected
  by neo routing, runtime frames and the Selene general-noise adapter.
- **Added:** Core `MeasureZLost` and `MeasureZLeakedLost` herald gates, with alphabets
  `{0, 1, 3}` and `{0, 1, 2, 3}`, and per-flavor general-noise readout matrices
  configurable from Rust, JSON, and Python. Lost rows require configured qubit loss.
- **Changed:** Unsupported runtime-frame and scheduled gate errors now name the gate
  after their existing error prefix. Scheduled Z-herald errors suggest
  `MeasureZLeaked` (which cannot herald loss) or a non-scheduled engine.
- **Fixed:** The QEC fault-injection runner now executes gates its preflight already
  accepted but its simulator dispatch silently skipped: `QAlloc`, Z herald collapses,
  and Clifford-angle rotations such as RX/RY/RZ/RXX/RYY/RZZ/U. This fixes incorrect
  `FaultChecker` results on those circuits; unsupported gates were already rejected
  by the preflight.
- **Fixed:** Raw-measurement sampling no longer lets custom p1 Pauli weights scale
  preparation or MZ measurement noise (or zero it with Z-only weights), and no longer
  applies p1 noise at record-less Z heralds or transparent gates. Batched DAG nodes
  apply p1 channels independently per qubit and p2 channels per pair; single-qubit
  gates no longer use a two-qubit weight lookup just because a node contains two
  qubits. Preparation and idle location batches are also split per
  qubit, and idle residuals identify the correct instance's location.
- **Fixed:** Influence-map samplers reject probability slices with the wrong length
  with a configuration error instead of panicking or silently accepting extra entries.
- **Fixed:** `LookupDecoder` selects custom Pauli weights by gate kind, preserving
  preparation and measurement rates, and enumerates batched gate instances as
  independent channels. Its shared rate computation no longer assigns p1 noise to
  record-less Z heralds or transparent gates.
- **Fixed:** `PerGateTypeNoise::to_neo_channel` returns an error naming an unmapped gate
  instead of panicking. `GeneralNoiseConfig` JSON rejects duplicate object keys at any depth.
- **Breaking:** DEM-built Relay-BP, min-sum BP, BP-OSD, BP-LSD and BeliefFind
  now handle probability-0 and probability-1 mechanisms exactly by reducing
  support and applying fixed syndrome/observable biases. Construction fails when
  no uncertain error mechanism remains after support reduction (including
  `error_rate=0`). A biased syndrome firing dead detectors, including
  declared-but-unused detectors, raises `InvalidSyndrome`, naming the lowest
  index and count; this aborts a batch. Python `DemAwareDecoder` raises
  `ValueError` for empty reduced support and invalid syndromes.
  `StructuredDemDecoder.decode_syndrome`, spec-built paths, `SampleBatch.decode`,
  `DemSampler` decoding and logical decoder constructors and `decode`/`decode_count`
  likewise raise `ValueError` for these input errors, including wrong lengths.
  `SampleBatch.compare_decoders` counts per-shot decode errors as outcomes.
  Wrappers validate syndrome length and binary values before applying biases.
  Raw BP-OSD, BP-LSD, soft-information BP and BeliefFind builders now reject
  endpoint priors and require finite values in `(0, 1)`; see the MBP entry
  above for its prior rule. Product-sum check updates bound saturated tanh
  products so check-to-bit messages remain finite; all other products are
  unchanged. `belief_matching`, experimental BP-trellis, and the `pecos_uf` `bp`
  and `bp_serial` presets retain native ±30 saturation; perturbed ensemble
  members retain their existing prior clamp.
- **Breaking:** Native Relay-BP and min-sum now flip bits whose posterior is
  exactly zero (using `<= 0`, matching relay-bp and ldpc). PECOS always floors
  the stored prior that seeds messages and memory at magnitude `4e-5`, as
  relay-bp does when `min_log_prior_ratio` is set (its default is `None`).
  The sign is preserved except that zero becomes positive, so priors of exactly
  one half no longer sit at a tie. Nothing downstream is floored again.
  Correction costs use raw saturated priors; BP+UF and trellis are unchanged.
  Native Relay-BP and min-sum decoding results can change.
- **Breaking:** Relay-BP now defaults to `gamma0=0.35` instead of 0.65 across
  the Rust (`pecos-relay-bp`, `DecoderSpec`) and Python construction paths.
  Decoding results change with default settings; set `gamma0=0.65` explicitly to
  retain the previous behavior. The low-level `pecos_bp::RelayConfig::default()`
  keeps its paper operating point (gamma0 0.1).

- **Fixed:** A PECOS-managed LLVM whose shared libraries no longer load, such as
  a copy kept across an upgrade to Ubuntu 26.04 (its `libLLVM` needs
  `libxml2.so.2`), is now reported as invalid. `pecos llvm ensure --managed`
  reinstalls it, and `pecos install llvm` asks for `--force`. Validation now runs
  the managed `clang`, because `llvm-config` does not load `libLLVM` and kept
  reporting such a copy as ready.

- **Fixed:** The BP+LSD decoder no longer writes past the end of an OSD candidate
  vector when a cluster has fewer free columns than `lsd_order`. The vendored
  `ldpc` dense OSD now limits its pair search to the cluster size, as PECOS
  already did for the BP+OSD decoder; decoding results are unchanged. GCC 15
  debug builds (Ubuntu 26.04) aborted on this out-of-bounds write.

- **Breaking:** QIS and Selene development/test runtimes now use Cargo-reported
  artifacts instead of implicit Cargo build-directory searches (including on
  Rust 1.100). Use `just build-debug` for Python, `just rstest debug` for Rust,
  or set `PECOS_QIS_FFI_PATH` and `PECOS_SELENE_DIR` to the directory printed by
  `pecos qis-runtime --profile debug` (`--tests` includes the Rust fixture).
  Staged files use canonical platform names regardless of the names Cargo reports.
  `pecos run` and `pecos compile` require explicitly prepared libraries.
  These override directories are searched only for the exact library file
  name, never `deps/` or Cargo hash-suffixed files, and a set
  `PECOS_SELENE_DIR` that lacks the library is now an error instead of falling
  back to the bundled runtime.

- **Deprecated:** Core `GateType::MeasureLeaked` is now `GateType::MeasureZLeaked`
  (wire value 105 is unchanged); its deprecated associated-const alias works in
  values and patterns but cannot be `use`-imported. The builders
  `Gate::measure_leaked` and `ByteMessageBuilder::measure_leakages` are now
  `measure_z_leaked`, with deprecated forwarding aliases. SLR's qubit `Measure`
  is now `MeasureZ`; `Measure` remains a warning-emitting function alias, so
  `isinstance(..., Measure)`, subclassing `Measure`, and class-attribute access
  such as `Measure.csize` no longer work. Pickles referencing the old
  `pecos.slr.qeclib.qubit.measures.Measure` class no longer load. The Steane
  logical `Measure` block is unchanged.
- **Changed:** Serialized trace `gate_type` strings and core gate Display/Debug
  output now say `"MeasureZLeaked"`. Trace readers accept both `"MeasureLeaked"`
  and `"MeasureZLeaked"` for compatibility with saved traces. Gate-symbol-based
  SLR diagnostics (`QGate.sym`) now say `MeasureZ`, and the Print-ordering and
  unused-SCRATCH call-syntax hints now say `MeasureZ(...)`.
- PHIR JSON parsers accept `"MeasureZ"` and canonicalize it to `"Measure"`;
  emitted PHIR and all other generated circuit formats remain unchanged.
  GateType parsers also accept `MeasureZ` for `MZ`, and Python exposes
  `GateType.MeasureZ` alongside `GateType.Measure`. QuantumCircuit gate symbols
  are unchanged.

- Added Python Relay-BP explicit gamma rows and sampling interval setters, plus
  GIL-releasing flat-byte batch decoding for native Relay-BP and min-sum BP.

- **Breaking:** BP+LSD now grows clusters from the most likely bits. The order
  was inverted for every `bits_per_step`, including 0, because insertion order
  fixes the column order, the pivots and the solution. Results change.
- **Breaking:** Every BP+LSD construction path now defaults to the BP+LSD paper
  settings: minimum-sum BP with scaling 0.625, at most 30 iterations, parallel
  scheduling, one bit per growth step, and LSD-0 (`lsd_order=0`, no
  reprocessing). A positive `lsd_order` selects OSD-CS reprocessing of that
  order. The Python `BpLsdBuilder` previously grew clusters to the requested
  positive order but solved them with OSD-0: order affected results without
  reprocessing. The raw Rust builder infers the method unless one is set.
  Both the builder and `BpLsdDecoder::new` reject `Off` at every order and
  reject `Osd0` with a positive order.
- **Breaking:** BP+LSD settings on the Python side: `BpLsdBuilder` gains
  `ms_scaling_factor` (`build` previously used 1.0); `BpLsdDecoder.from_dem`
  gains `bp_method`, `bits_per_step` and `lsd_order`;
  `DemAwareDecoder.from_dem(..., decoder_type="bp_lsd")` gains those and
  `ms_scaling_factor`. On every Python
  BP+LSD path an explicit `ms_scaling_factor=None` selects product-sum, an
  explicit `bp_method` overrides that (`"product_sum"`/`"ps"` ignores the
  scaling, `"minimum_sum"`/`"ms"` with None uses 0.625), and `bits_per_step=0`
  grows all candidates each step. Invalid `bp_method` or `schedule` values on
  `BpLsdBuilder` now raise in the setter rather than in `build`, and a
  non-numeric `ms_scaling_factor` in `from_dem` or the `bp_lsd` spec factory
  raises `ValueError` instead of `TypeError`.
  Non-integer or negative `lsd_order` and `bits_per_step` now raise `ValueError`
  on the builder, DEM constructors and spec factory. Previously, builder
  negatives raised `OverflowError`, non-integers raised `TypeError` on both
  builder and spec factory, and spec negatives already raised `ValueError`.
  The DEM constructors did not accept these keywords before.
- **Breaking:** Named-result measurement identity now comes from a compile-time
  shadow pass instead of read adjacency, so reordered reads and copied arrays
  retain exact measurement IDs. `NamedResultTrace` gains `provenance` and
  `control_dependent`. QIS FFI ABI advances from 7 to 8; rebuild both the host
  and QIS FFI artifacts. DEM consumers reject outputs with unknown provenance,
  and the native DEM builder accepts exact ID permutations while retaining
  bijection and physical-outcome checks. Fixes SZZ final readout binding (#498).

- **Breaking:** Relay-BP, min-sum, BP-OSD and BP-LSD decoders built from a DEM
  merge mechanisms with identical detector and observable sets using
  independent-XOR probabilities. This improves decoding of repeated symptoms,
  such as stim's flattened multi-round DEMs; BP-OSD and BP-LSD results change on such DEMs, and their `max_iter=0`
  ("one iteration per column") counts merged columns. `error_rate` applies to each
  original line before merging. Union-find and other decoders are unchanged.
- **Breaking:** BP-OSD, BP-LSD, soft-information BP, BeliefFind and MBP reject a
  non-finite or out-of-[0, 1] error rate or channel probability (and MBP a
  non-finite or negative XYZ bias): Python DEM constructors raise `ValueError`
  naming `error_rate`, Rust `DecoderSpec` builds return `DecoderError::MatrixError`,
  and the raw LDPC constructors return `LdpcError::InvalidInput` naming `error_rate`,
  the `error_channel` entry or the `xyz_bias` entry (`ValueError` from the Python `BpOsdBuilder` /
  `BpLsdBuilder`). They previously decoded with meaningless priors.
- **Breaking:** The LDPC decoder classes in `pecos_rslib.decoders` (the raw
  builders and decoders, and `DemAwareDecoder`) raise `ValueError` instead of
  `RuntimeError` for input errors that the Rust layer detects
  (`LdpcError::InvalidInput`), such as an invalid prior, a channel of the wrong
  length, or a union-find syndrome of the wrong length. Errors raised by the C++
  core remain `RuntimeError`; BP-OSD and BP-LSD check the syndrome length there.
- **Breaking:** Relay-BP and min-sum decoders now use PECOS's native kernel;
  results change. Relay-BP is deterministic per `(seed, syndrome)`, independent
  of decode order, batch splitting and worker count, enabling parallel batches.
  `gamma0=None` makes only leg zero memoryless; relay legs retain memory.
  When no leg converges, the correction is the first executed leg's hard
  decision (leg 0, or leg 1 when `pre_iter=0`). For `pre_iter >= 1` this matches the
  original relay-bp crate, which returned a stale correction when `pre_iter=0`.
- **Breaking:** The `relay_bp` spec factory, Python `RelayBpBuilder`, and
  `RelayBpDecoder.from_dem` no longer accept `max_iter` (it never affected Relay
  decoding). Rust `RelayBpBuilder::max_iter()` and `RelayBpDecoder::max_iter()`
  are removed, as is the public `max_iter` field of
  `pecos_decoders::RelayBpConfig`. Generic `DemAwareDecoder.from_dem` raises
  `ValueError` for Relay or union-find with explicit `max_iter`; use `pre_iter`
  and `set_max_iter` for Relay. Min-sum keeps `max_iter`.
- **Breaking:** Python `RelayBpDecoder.from_dem` and `MinSumBpDecoder.from_dem`
  require keyword arguments for every option after `dem`, preventing positional
  arguments from silently changing meaning when options are removed.
- **Breaking:** Python Relay/min-sum matrix, prior, configuration and syndrome
  errors now raise `ValueError` instead of `RuntimeError`; internal decode failures
  remain `RuntimeError`. Their DEM constructors reject non-finite `error_rate`
  values or values outside `[0, 1]`, naming the parameter.
- Fixed Relay/min-sum `CheckMatrixDecoder::from_sparse_matrix_with_config`:
  mismatched coordinate counts or out-of-range indices return `MatrixError`
  instead of silently truncating coordinates or panicking.
- **Breaking:** Relay/min-sum require finite `alpha_iteration_scaling_factor > 0`.
  `NConv { stop_after: 0 }`, `stopping("n_conv_0")`, Relay `pre_iter=0` with
  `num_sets=0`, min-sum `max_iter=0`, and non-binary syndromes are rejected.
  Builders now apply `BpGraph` validation: matrices must be binary and priors
  must be finite probabilities in `[0, 1]`, one per column. Graph errors map to
  `InvalidMatrix`; explicit-gamma and other configuration errors map to
  `Configuration` (explicit-gamma errors previously used `InvalidMatrix`).
- **Breaking:** Rust `StoppingCriterion` is PECOS-owned.
  `RelayBpDecoder::new` takes `(check_matrix, error_priors, &RelayConfig)`;
  `RelayConfig` gains `alpha`, `alpha_iteration_scaling_factor`, and `gamma0`.
- Fixed Relay's stale correction with `pre_iter=0`: when no relay leg converged,
  the external decoder could return the previous decode's correction.
- Removed the external `relay-bp` crate, vendored `ndarray-npy` fork, associated
  compatibility dependencies and six related advisory ignores.

- **Breaking:** `pecos-bp` replaces `RelayConfig`'s convergence count and scalar
  alpha with `StopRule` and `Alpha` enums, adding `PreIter` stopping and dynamic
  alpha schedules. Relay-BP now permits `pre_iterations = 0` when relay legs run
  and samples random gammas from one per-shot RNG stream in leg order, changing
  seeded outcomes. `BpGraph::from_dense_check_matrix` validates dense binary
  matrices and per-mechanism error probabilities.

- Fixed generator-certified Guppy DEM builds binding measurements from layout
  order when provenance was missing. Every layout slot now requires independent
  runtime provenance or compiled scalar analysis, with agreement required when
  both are available.

- **Breaking:** Guppy code generation rejects `For` labels that shadow a register,
  allocator, block input or generated temporary. Loop labels, registers,
  allocators and block inputs are also rejected when the same generated function
  both binds the name and calls it (including builtins such as `range`). This rule
  is deliberately conservative: it rejects even when the call comes before the
  binding, without flow analysis. Shadowing unused imports or helpers remains supported.
  A nested `For` that reuses an enclosing loop variable is now rejected in Guppy:
  Python leaves the variable at the inner loop's last value, silently changing
  subsequent operations in the outer loop. Errors name the collision and ask
  the user to rename the loop label, register, allocator or block input.
  User names starting with the generated prefixes `_measurement_`, `_call_ret_`,
  `_repeat_` or `_comprehension_` are now rejected.

- Guppy entry wrappers avoid binding user allocator and return names, so names
  such as `qubit`, `range`, `main`, `array` and `result` do not shadow wrapper calls.

- Guppy `Repeat` counters and array-comprehension variables use reserved temporary
  names, preserving user loop variables such as `_`.

- **Breaking:** Guppy rejects invalid identifiers, Python keywords, `__debug__` and names that
  are not NFKC-normalized when used as register, allocator, block input or loop
  names. The code generation error names the binding and asks the user to rename it.

- QASM code generation renders boolean literals as `1` and `0`, including
  assignments and expressions in the deprecated QASM generator.

- SLR conversion recognizes NumPy boolean scalars as boolean literals rather
  than references to variables named `True` or `False`.

- Guppy supports zero-width classical registers, including literal assignments,
  copies and returns, by preserving the element type of empty bool arrays.

- The deprecated QuantumCircuit generator handles empty `For` loops in both
  range and start/stop forms and preserves outer iteration values after nested loops.

- Guppy single-bit assignment errors name the SLR value and suggest a comparison,
  bit index or valid bit value. Integer-to-bool errors suggest using `0` or `1`.

- **Breaking:** pecos-neo `channel_action` now runs its wrapped channel once per
  operand group per invocation site and stage (#1568). Each stage chooses its
  first eligible member (first leaked member for suppressed groups); that leader
  stays fixed within the stage. Rates change, not only seeds: on a k-member group,
  a wrapped channel with rate p no longer fires at about `1 - (1 - p)^k`. This
  includes wrapped single-qubit channels on multi-operand preparation, measurement
  and idle events (one group of all operands), and nested composites.
  `channel_action` and `ChannelAdapter::new` now return `ValidationResult` and
  reject wrapped channels whose `event_kinds()` omit `AfterGate`, naming the
  channel in the error: adapters only run wrapped channels on gate events.
  Guards around an adapter are decided on the leader's invocation. A wrapped
  skip is recorded by every enclosing sequence at the step that returned it.
  After evaluating that step, the sequence stops only for named members, even if
  their guard bypasses the adapter or an inner sequence; unnamed members, including
  the leader, continue. Earlier steps and the evaluated step retain their effects.
  Skip propagation emits no duplicate targets. `CompositeResponse::Channel(Box<NoiseResponse>)`
  retains all response targets, `SkipGateAlreadyReported` propagates sequence
  stopping without another runner effect, and `CompositeResponse::causes_unleak`
  queries unleak effects. `CompositeResponse::skips_qubit` checks a skip against
  the current member; `skips_gate` remains a qubit-independent query.
  The new `Primitive::reads_operands`, `GateAction::reads_operands` and
  `Condition::reads_operands` capabilities opt into full operand installation
  before geometric single-pass non-gate sampling; undeclared readers see no
  operands. Linear and two-pass paths always install operands, once per group,
  and `CompositeChannel` and `BatchCompositeChannel` set member indices on their
  linear, geometric and two-pass paths. Crosstalk's per-target loop keeps index 0.
  Function conditions can opt in with
  `FnCondition::with_operand_reads`; `FnCondition` now implements `Clone` when its
  callback does, allowing it to be used in `when` and `skip_if`.
  Nested `CompositeCrosstalkChannel` isolates event state so adapters act on each
  crosstalk target. Consequently its primitives no longer see the enclosing
  `current_gate()` or `is_current_gate_suppressed()`.

- **Breaking:** classical registers must be declared with `creg` before their
  first use, and bit indices must fit the declared width, anywhere a
  classical value is read or written: conditions, assignments, operands,
  function arguments and measurement targets. Before, the engine evaluated an
  undeclared name as 0, so `if(i == 0) x q[0];` with no `creg i` ran the gate.
  Errors name the register and explain the required declaration or width:
  move a later declaration before the first reference, or declare it wider;
  undeclared `JOB_shotnum` instead gets the unsupported-built-in error below.
  A gate body referencing a name that is not one of its declared parameters
  is also rejected, even if the gate is unused or a classical register has that
  name. Gate and opaque formal parameters are unaffected.
  `pecos_qasm::bitvec_expression::evaluate_expression_bitvec`
  drops its unused width argument, and `pecos_qasm::dag_bridge::QasmBridgeError`
  gains an `InvalidProgram` variant.

- **Breaking:** a register may be declared only once with `qreg` or `creg`,
  including across kinds. Previously a later declaration of the same kind
  replaced the earlier one, and a `qreg` and a `creg` could share a name.
  Declare each register once, or use a different name.
  The deprecated SLR `QASMGenerator` now emits one declaration per register
  name and raises `ValueError` when one name is declared with different kinds
  or sizes.

- **Breaking:** a QASM statement keyword must be followed by a non-identifier
  character. Glued forms such as `cregc[1];`, previously read as `creg c[1];`,
  are no longer read as keywords. Depending on the surrounding syntax, they
  may instead be read as identifiers or rejected. The version header still
  accepts `OPENQASM2.0;`.

- The PECOS QASM parser recognizes `pi` only at a word boundary, so `pivot`,
  `pi_2` and `pi2` can be used as identifiers in expressions.
  Classical expressions support integer remainder (`%`) with the precedence
  of multiplication and division, including PHIR-JSON export. Gate arguments
  retain floating-point arithmetic for remainder, as they do for division.

- **Breaking:** `pecos_qasm::ast::Operation::ClassicalAssignment` removes
  `is_indexed`. Its `index: Option<usize>` is the sole assignment selector:
  `None` writes the whole register and `Some(index)` writes that bit. Invalid
  indexed assignments can no longer silently write bit 0 or skip the write.

- The PECOS Rust QASM engine rejects an empty classical measurement target
  as an unknown register instead of substituting `c`.

- An undeclared classical reference to `JOB_shotnum` now reports that the PECOS
  Rust QASM engine does not provide the shot-number built-in and says to remove
  the reference, instead of advising a `creg` declaration. Quantum registers,
  gate names and gate parameters named `JOB_shotnum` follow ordinary name
  resolution. An explicitly declared `creg JOB_shotnum` remains an ordinary
  writable register, initially zero.
- **Breaking:** seeded StabVec results change for circuits with non-Clifford
  rotations; `is_deterministic` may report false for a multi-term measurement
  made deterministic only by interference. `set_rng` changes future draws only:
  it preserves the sampled bitstring, so reseeding clones does not decorrelate
  an already sampled branch.
- **Breaking:** `StabVecBuilder::pruning_threshold` now returns `Result`,
  accepting only finite values in `[0.0, 1.0)`; Python raises `ValueError` for
  invalid thresholds. Pruning now uses strict `<`, so terms exactly at the
  cutoff survive.
- **Breaking:** removed StabVec's `mc_threshold` builder option in Rust and
  constructor parameter in Python.
- StabVec now uses exact gate-by-gate sampling for faster multi-term measurement,
  eliminating pairwise Gram overlaps and Monte Carlo measurement approximation.
- Added the `pecos-selene-stab-active` Selene plugin with current and peak active
  width metrics, using the platform maximum width. `StabActive` exposes
  `max_supported_active_width()` and the configured `max_active_width()`.
  `HeisenbergProgram::compile` now accepts T/Tdg as exact +/-pi/4 Z rotations
  (up to global phase).

- `SamplingPlan::run_batch` and `par_run_batch` (StabActive) run many seeded shots
  at once. Shots that agree on every rotation sign and projection value share one
  amplitude vector, and each result is bit-identical to `SamplingPlan::run` for
  its seed. An explicit `lane_budget_bytes` bounds amplitude memory per chunk.
  Per-shot state lives in contiguous arenas, and chunks are also capped at about
  4 MiB of it (at least one shot) so it stays in cache; on random 20-100 qubit circuits with 24 T,
  `run_batch` with a large budget runs 2-3x faster than before (#1611).

- `pecos-simulators` now contains the stabilizer tensor-network simulators (StabMps,
  MAST) as `pecos_simulators::stab_tn`, formerly the unpublished `pecos-stab-tn`
  crate; `rayon` is now always a dependency and `parallel` only selects parallel gate
  execution.

- The Selene plugins `pecos-selene-stabilizer`, `pecos-selene-statevec` and
  `pecos-selene-stab-mps` are now built for PyPI release on the Python release
  train, included in the distribution bundle and published manually.

- **Breaking:** pecos-neo always suppresses gates on leaked operands in all three
  noise builders, including noiseless gates and models with no configured leak
  source (#1574, #1575). Noiseless operations suppress faults, including composite,
  preparation, measurement, crosstalk and idle-after-two-qubit noise, while
  preparation clearing, lifecycle tracking and leaked readout still run.
  Scheduled idle and `BeforeGate` composite primitives remain active.
  `LeakageChannel` partner Pauli noise is now opt-in with
  `with_partner_pauli_probability` (default 0), and the channel no longer flips
  an earlier measurement record before leaked readout. Seeded results shift.
  `NoiseEvent::AfterPreparation`, `BeforeMeasurement` and `AfterMeasurement`
  gained a `gate_type` field holding the scheduled operation.

- **Breaking:** pecos-neo validates operand counts per operation and groups native
  batches by quantum arity (#1442). `AdaptedOp::Gate` execution and batching now
  reject repeated qubits, including `H([q0, q0])`, which previously ran twice.
  `BatchedCircuit::from_resolved` takes `GateDefinitions`, validates angle counts for
  gates with a `GateType`, and returns `Result`. `Batch::General` replaces `MultiAngle`, and `BatchExecutor`
  requires `execute_general`. `ExecutionError` and `ResolutionError` gain variants
  for invalid operands and missing decomposition angle inputs. `PathExplorer`
  now panics on invalid circuit input, including repeated qubits.
  MeasureLeaked, MeasureFree, QAlloc, QFree, PrepX and PrepY gain core specs matching
  `GateRegistry`. Configured category noise now applies when they run as
  `AdaptedOp::Gate`, or as a queued QFree, through an override or decomposition,
  and it draws from the RNG.

- **Breaking:** Guppy code generation checks classical expression types (#1569).
  An operand Guppy cannot accept, such as `d[0] ^ 1.5`, `d[0] < d[1]` or a whole
  register in arithmetic, a condition that is not a boolean or a number, a `For`
  bound that is not an integer, and a literal Guppy cannot write now raise
  `GuppyCodegenError` at `.guppy()`, naming the expression. Before, `.guppy()`
  returned source that failed at `.hugr()`. `&` and `|` on a loop variable also
  raise: they compiled as logical `and` and `or`, which is not what they mean in
  SLR. `d[i] == 1` now compiles, and integer division renders as `//`, like the
  QIR backend's on non-negative values. A whole-register comparison such as
  `If(c == 5)` or `If(c < d)` compiles to the unsigned register value for widths
  up to 63 bits. The other side must be a register or a non-negative literal, or
  a loop variable for `==` and `!=`, because computed Guppy integers are signed.

- **Breaking:** pecos-neo single- and two-qubit gate channels now discard a
  seeping qubit's state with an independent uniform I/X/Y/Z twirl (#1570),
  including seepage after leaked-suppressed gates. The marginal seepage rate
  remains `p * emission_ratio * seepage`; seeded results shift. `unleak()` and
  `NoiseResponse::MarkUnleaked` still clear only the leakage flag.

- **Breaking:** pecos-neo `CompositeNoiseModelBuilder` now registers `CorePlugin`
  (#1571). Preparation clears earlier leakage before preparation faults run;
  leakage drawn by that preparation still sticks. Prepared qubits become active,
  and measured qubits become inactive. This enables the builder's preparation
  and measurement crosstalk on other active, non-leaked qubits, which previously
  never fired, and changes `active()` conditions and seeded results. This crosstalk
  does not measure the affected qubit, so it differs from `GeneralNoiseModel`.

- **Breaking:** PHIR runner results now have a consistent set of keys across shots.
  Every `Result` destination is reported in every shot, including when its Result
  never runs: its final value is reported, initially zero unless another operation
  writes it. Result-created names are hoisted at load like declarations, so other
  operations may read or write them before their Result executes, including when
  that Result is in an unexecuted branch. Declared destinations keep their width
  and signedness without restrictions on source types. An undeclared destination
  takes the largest width contributed by its sources (a whole-register source's
  size, or one bit for an indexed source). Indexed destination writes use unsigned
  64-bit storage, sized to at least `max(32, largest destination index + 1)` across
  the program. Whole-register copies to an undeclared destination keep their
  common source data type, such as `bool` or `i8`; differing source data types use
  `u64` or `i64` according to signedness. Conflicting signedness between
  whole-register sources of an undeclared destination is a load-time error naming
  the destination and sources.
  The native `measurement_` name filter is removed, and quantum registers are
  no longer reported by its all-variables fallback. `HybridEngine` writes
  measurements into user registers beginning with `__`, keeps noise-only
  measurements internal, and raises
  a named shot/key error instead of accumulating ragged columns. Every runner,
  including the native engine, rejects `Measure` without `returns` or with a
  different number of destinations than measured qubits at load time; grouped
  arguments are flattened before counting. Implicit measurement destinations
  (`measurement_N` and `m`) have been removed.

- **Breaking:** `QuantumCircuit.to_phir_json()` handles a measurement with no
  destination (#1497), such as SLR `qb.MeasureZ(q[1])` with no `> c`. It used to
  emit a PHIR `Measure` without `returns`. PHIR validation and `HybridEngine`
  rejected that, and the native PHIR-JSON engine accepted it but reported the
  result under an internal `measurement_N` name, or wrote it into a user register
  named `m`, or failed when that register was too small. Each bare-measured qubit
  now writes to its own bit of an internal `__pecos_scratch` variable, renamed to
  avoid every declared and destination name and split every 64 bits. The program
  then exports every non-empty user classical register unless it already exports,
  so the scratch is never reported, and bare results no longer appear in native
  results.

- **Breaking:** pecos-neo `NoiseEvent::AfterGate` gains `leaked_suppressed` and
  `group_size`; `BeforeGate` gains `group_size`. `AfterGate.qubits` now contains
  executed groups only. Group size is `NonZeroUsize`, shared by every event producer.
  `NoiseContext::set_current_gate` also takes `NonZeroUsize`.

- **Breaking:** pecos-neo `DispatchContext` gains `leaked_suppressed`. Queue
  after-gate handlers receive the same split as noise channels, can receive empty
  `qubits`, and do not run for adapted execution.

- **Breaking:** pecos-neo groups skipped while leaked retain seepage, partner noise,
  healthy-member idle noise and crosstalk source/exclusion effects, but receive
  no gate error. Membership is fixed after before-gate dispatch. All-suppressed
  commands emit; all-dropped non-empty commands do not. Custom channels must opt
  in to suppressed groups. Coherent idle noise now excludes leaked members.

- **Breaking:** pecos-neo composite filters classify by operand-group size and
  rules now fire on batched commands (#1443), including registered custom gates.
  Every processing path supplies group-local partner context. Suppressed groups
  run primitives only on currently leaked members, not healthy partners.
  In geometric and batch processing, stage 2 of a two-stage primitive now runs
  on every operand as a second pass, as linear processing does. All paths finish
  both stages group by group, shifting seeded results for multi-group commands
  and for `BatchCompositeChannel` and geometric `CompositeChannel` models using
  them. A composite channel nested through `channel_action` now keeps the
  enclosing event's gate, suppression marker, and operands for every member.

- **Breaking:** Two-qubit and composite seepage now use the marginal rate
  `p * emission_ratio * seepage`, including angle scaling and excluding leakage
  scale. Two-qubit outer draws are shared per pair; composite draws remain per
  qubit. Seeded results shift.

- **Breaking:** All seven pecos-neo user-handler sites apply leakage marks and
  notify observers once per mark. Before-gate marks are visible to noise channels
  in the same dispatch. Without a noise model, marks return the new
  `ExecutionError::HandlerLeakageWithoutNoise` variant; exhaustive error matches
  must handle it.

- **Breaking:** `bb_memory_circuit` and `coloration_memory_circuit` `detectors`
  metadata no longer contains `fault_sector`. Callers of
  `with_detectors_json(circuit.get_meta("detectors"))` must use
  `with_circuit_metadata(circuit)` in Python, or also supply `measurement_classes`
  in influence-map record order with `with_measurement_classes_json` (Rust callers
  can use `DemBuilder::from_tick_circuit`). Without this change the DEM builds
  with no labels and no error.

- **Breaking:** PHIR `cvar_export` selects the reported classical variables in
  every PECOS runner (#1323): the native PHIR-JSON engine (`sim(PhirJson(...))`),
  the Rust and Python classical interpreters behind `HybridEngine`, and
  `phir_json_to_module`, which used to reject it. Before, runners ignored it
  and used their default output selection. The export set is the union of every
  `cvar_export` in the program, including unexecuted branches; values are read at
  the end of the shot; `to` renames positionally. Programs with exports no longer
  report unexported variables, and an explicitly exported `measurement_*`
  register is reported. Load-time errors name an undeclared exported variable, a
  malformed `to`, an output name used by two sources, an output that equals
  another declared variable or a `Result` destination (exporting a `Result`
  destination under its own name is allowed), and the reserved `_width_`
  prefix. A `cvar_define` or `qvar_define` inside a block is supported only in
  programs that use `cvar_export`; elsewhere it is a load-time error. `qc2phir`
  drops exports of size-0 registers it does not declare. Without `cvar_export`,
  the native engine and module converter retain Result-only output selection
  when Results exist; HybridEngine continues to report all classical variables.

- `belief_find` now gives its Union Find fallback the raw BP log-probability
  ratios. It previously passed a transform that reversed their order, so on
  shots where BP failed to converge the fallback visited the least likely bits
  first. Seeded `belief_find` results can change on those shots.

- **Breaking:** the native Union-Find decoder always peels on a BFS forest.
  `PeelingStrategy` and `UfDecoderConfig::peeling` are removed, and the `fast`,
  `balanced` and `accurate` configurations are now identical. The Prim spanning
  forest gave 2 to 3.6 times more logical errors on rotated surface-code memory
  (d=5 and 7, p=0.003 and 0.005, 100,000 shots). Results can change for
  `pecos_uf_correlated`, `pecos_uf:balanced`, `pecos_uf:accurate`, `pecos_uf:bp`,
  `pecos_uf:bp_serial`, `beamsearch`, `WindowedLogicalSubgraphDecoder`, the Python
  `CssUfDecoder`, and Rust callers that used those configurations. `pecos_uf:fast`
  is unchanged.

- **Breaking:** Guppy code generation lowers a whole-register `CReg` assignment
  from an integer or boolean literal to the matching bits (least significant
  first, truncated to the register width) and an equal-width register copy to a
  copy.
  Before, `c.set(1)` emitted `c = 1` on a bool array, so `.guppy()` returned
  invalid source and `.hugr()` failed. Any other whole-register expression now
  raises `GuppyCodegenError` at `.guppy()` naming the target or the unresolved
  reference. A literal written
  to a loop-indexed bit (`c[i].set(1)`) now renders as a Guppy bool; it used to
  fail at `.hugr()`. A single-bit assignment directly from a whole register, a
  loop variable, a float or arithmetic now raises `GuppyCodegenError` at
  `.guppy()` instead of emitting invalid source. The deprecated
  `QuantumCircuitGenerator` raises on classical `SET`, `Print` and standalone
  classical expressions instead of silently dropping them.

- `SlrConverter.from_quantum_circuit` keeps the qubit register names that
  SLR -> QuantumCircuit records in `qvars` and `qvar_spec` (#1498), so a round
  trip reproduces `qreg data[2]; qreg anc[1];` instead of one `q` register.
  Without that metadata the single `q` register stays. Supplying only one of
  `qvars` and `qvar_spec`, a gate qubit missing from `qvars`, an out-of-range or
  duplicate mapping, or a classical register sharing a quantum register's name
  raises `ValueError`; a non-mapping `qvars` or `qvar_spec` raises `TypeError`.
  With `qvars` and `qvar_spec` present, unused declared quantum registers
  survive, JSON string keys are accepted, and a classical register named `q`
  is accepted when no quantum register is named `q`.
  A bool is no longer accepted as a `cvar_spec` width, a `var`/`var_output`
  index or a qubit location in tuple-tick input; previously `False` and `True`
  counted as 0 and 1.

- The PECOS QASM parser accepts a `//` line comment that ends at end of input
  without a newline (#1518). Before, such a program failed with a syntax error,
  which included SLR-generated QASM ending in a `Comment`.

- **Breaking:** SLR `LoopVar` comparisons (`==`, `!=`, `<`, `>`, `<=`, `>=`)
  and `+`/`-` build SLR expressions (#1517). Before, `i == 0` was a plain
  Python `False`, so `If(i == 0)` inside `For(i, ...)` became a branch that
  never ran in Guppy, QASM and QIR, with no error. Guppy now emits the
  comparison in its `for` loop. QASM and QIR raise `NotImplementedError` for a
  loop variable used as a classical value, since their unrolling does not bind
  it. Stim and QuantumCircuit keep rejecting such conditions. Bitwise and unary
  operators on a `LoopVar` stay a `TypeError`. A `LoopVar` used outside the
  `For` loop that binds it raises `ValueError` during conversion. `LoopVar`
  stays hashable by identity.

- The SLR parallel optimizer, on by default in `SlrConverter`, treats `For` and
  `While` inside a `Parallel` as control flow, like `If` and `Repeat`. Before, it
  flattened their bodies into the parallel group and dropped iterations:
  `Parallel(For("i", 0, 2).Do(X(q[0])), ...)` applied `X` once instead of twice.

- `QuantumCircuit.from_json_str` restores the integer qubit ids and
  `(register, index)` tuples in `qvars`. Before, they came back as strings and
  lists, and `to_phir_dict` on the restored circuit failed with "Couldn't find
  qsym for qid". A malformed `qvars` raises an error naming the bad value.

- **Breaking:** Python simulator wrappers and the public `pecos.HybridEngine`
  validate whole known-gate batches per `run_gate` call and per circuit item
  before changing state, including when `simulate_gate=False`. Registered-gate
  batches are fully decomposed before any step runs. The pre-pass checks each
  step's binding and qubits, plus every outer location's arity from the registry
  definition, distinct operands,
  and bounds against the state's capacity (including unused operands).
  Step failures name the registered gate and failing step; outer-location failures
  name the registered gate. SparseStabPy uses the same pure Clifford rotation
  lowering check for active registered steps' parameters before any step runs;
  plain `run_gate` and HybridEngine leave parameter checks to dispatch.
  With `simulate_gate=False`, locations and registered-step bindings are still
  validated, but rotation parameters are not. Step metadata can disable a step
  (skipping parameter checks and execution), but no longer re-enables a step
  inside a gate whose outer `simulate_gate` is `False`. An unbound registered step now raises even when disabled, where it was
  previously silently skipped. Empty registered decompositions are valid no-ops
  after outer-location validation.
  Malformed locations,
  repeated operands within a location, and out-of-range qubits raise gate-named
  `ValueError`s; some errors previously raised `TypeError`.
  StateVec, CuStateVec, MPS and CudaStateVec require scalar one-qubit locations.
  SparseStabPy accepts singleton sequences for RX, RY, RZ, RXY1Q, R1XY and U1q;
  its other one-qubit gates require scalars. PauliProp/PauliFaultProp accept
  singleton tuples/lists, and DefaultSimulator accepts singleton sized, indexable
  sequences. `I` is a single-qubit gate and follows the same per-state rule as
  `X`; a pair location for `I` is rejected (use `II`), except for CoinToss
  built-in no-op bindings. Integer-like scalars are classified before sequences, and
  unhashable qubit indices are rejected up front, including inside locations.
  Zero-dimensional arrays used as qubit indices inside a batch (including
  operands inside a location) are now rejected, even where Rust-backed bindings
  and SparseStabPy accepted them for non-measuring gates. A bare `np.array(0)`
  batch still skips dispatch in the non-CoinToss wrappers (and CoinToss no-ops).
  Multi-qubit locations must be ordered:
  set/frozenset pairs are rejected, including in SparseStabPy and CudaStateVec
  where they previously ran. Batches may still repeat or overlap qubits and
  execute sequentially.
  Native SparseStab, Stabilizer, StateVec, StabVec, CoinToss and PauliProp expose
  a read-only `gate_capacity` property; PauliProp returns `None` and remains
  growable. CoinToss's `run_circuit` pre-checks
  measurement batches before drawing RNG or recording results.
  Through HybridEngine, every CoinToss measurement binding (including MX/MY/MZ)
  is validated for every iterable batch container; built-in non-measurement
  bindings remain no-ops, while custom bindings execute.

- **Breaking:** CoinToss now measures MX/MY/MZ and iterable measurement batches
  (set, frozenset, list, tuple, and generator) through both `run_circuit` and
  `run_gate`. Previously, `run_gate` discarded measurements; `run_circuit`
  measured prefixed spellings only in sets or as bare Python integers.
  Both methods accept integer-like scalar locations and return nonzero binding
  results under their original location keys. Custom bindings execute,
  including custom measurement callables.
  Built-in measurements and custom bindings with known positive arities or
  measurement prefixes validate the whole batch before dispatch, even with
  `simulate_gate=False`; built-in no-op bindings retain their permissive inputs.
  Custom bindings with unknown or zero arities skip location validation.
  All native measurement spellings have bindings, including `measure X`,
  `measure Y`, and `MZForced`. Native Z measurement spellings honour
  `forced_outcome` (-1 draws a coin, 0/1 return that outcome without a coin);
  `MZForced` requires the parameter. This also changes paths that already
  measured on dev: `Measure`, `measure Z`, and `Measure +Z` in `run_circuit`,
  and Z measurements through HybridEngine, previously drew a coin and ignored
  `forced_outcome`. They now return 0/1 without a coin when forced, and reject
  invalid values before dispatch, including with `simulate_gate=False`.
  This affects the QEC ideal gates in `checks2circuit.py` and
  `color_488/circuit_implementation1.py`, which emit `measure Z` with
  `forced_outcome=0`. MX and `Measure -Z` continue to ignore `forced_outcome`.
  An unbound case-insensitive "measure"-prefixed spelling also measures in
  `run_circuit` and `run_gate`. The public `pecos.HybridEngine` validates these
  unbound prefixed batches before rejecting them as unsupported when enabled.
  Rebinding a prefixed spelling can make it non-measuring.
  Locations execute in container order, including duplicates. Outcomes and
  coin use change for circuits that relied on the old silent skips or ignored
  `simulate_gate=False` or `forced_outcome`.

- Fixed registered simulator gates treating radians as turns and then treating
  decomposed turns as radians, which silently produced incorrect rotations.
  The simulator now converts at the registry boundary, including fixed and
  negated input angles. The Python registry API continues to use turns.
  Registered gates also accept `angle=` for a one-angle gate, as built-in gates
  do, and `angle64` values; non-finite angles raise a gate-named `ValueError`.

- `derive_seed` hashes its purpose string with a fixed SipHash-1-3 instead of
  `std`'s `DefaultHasher`, whose algorithm is unspecified across Rust releases
  (#1496). Every derived seed keeps its current value, so seeded results do not
  change. Component seeds in `MonteCarloEngine` and `HybridEngine`, and so the
  replay of a recorded `SeedReport`, no longer depend on the Rust release.

- SLR registers and allocators declared in a nested `Block` (at any depth,
  including `If`, `For`, `While`, `Repeat` and `Parallel` bodies) are now
  declared in the generated program (#1511). Before, only the outermost
  block's declarations were kept, so QASM wrote to registers it never
  declared, and the QASM swap temporary could take a nested register's name.
  `Vars(a, b)` keeps its arguments; it used to discard them. The parallel
  optimizer keeps the declarations of the regions it regroups.
  Child allocator declarations carry their actual offset within the parent;
  QASM, Stim, QIR and QuantumCircuit resolve parent chains independently of
  declaration order. Noncontiguous child placements raise `ValueError`.
  Hand-built AST child allocators must specify `offset`; older JSON without a
  child offset raises `ValueError` instead of silently aliasing sibling storage.
  **Breaking:** `QAlloc(n, parent=p)` now reserves slots exactly like
  `p.child(n)`, so the parent slots it covers can no longer be used directly
  (it used to reserve nothing). Every declaration, including declarations in Main, must use
  the same storage for a duplicate name (same size and, for child allocators,
  the same parent and offset), or conversion raises `ValueError`.
  Nested `block_inputs` functions cannot introduce registers that exist only
  inside their bodies. They may repeat ordinary-scope declarations or their
  own bound inputs; a root block with `block_inputs` is inlined normally.
  In complete programs (`Main`), QASM rejects undeclared register and allocator
  references, including inline measurement outputs that could collide with swap
  temporaries. Stim, QIR and QuantumCircuit also reject undeclared quantum
  allocators in complete programs. These undeclared-reference errors, and the
  existing ones for QIR undeclared classical storage, unknown `Permute`
  references and unknown `prepare_all` allocators, raise `ValueError` instead
  of `NotImplementedError`. Of the backends that accepted inline measurement outputs on dev,
  only QASM rejects them: every classical register must be declared in the program.
  Stim and QuantumCircuit continue to accept inline outputs and preserve their
  measurement mappings. QIR continues to require declared classical storage;
  Guppy's existing inline-output support is unchanged. Fragments may reference
  caller-owned registers: undeclared quantum names denote root storage at offset
  zero, and QASM, Stim and QuantumCircuit accept caller-owned measurement outputs.
- Guppy code generation raises `GuppyCodegenError` for a classical reference it
  cannot resolve in the current function (#1525). Before, a `block_inputs`
  block that used an outer register with a loop-variable index, such as
  `c[x].set(e[x])`, produced Guppy source with undefined names that failed
  only at HUGR compilation.
- **Breaking:** SLR code generation rejects constructs it previously silently
  dropped (#1189): QASM `While`, dynamic or non-integer `For` bounds, zero steps,
  `Print`, and unsupported `Permute` shapes; QIR non-integer
  `Repeat`; and unresolved block calls in QASM, Stim and QIR. Deprecated
  `StimGenerator` and `QuantumCircuitGenerator` reject `Permute` at every nesting
  level and direct callers to `SlrConverter(...).stim()` or `.quantum_circuit()`.
  QASM now unrolls static integer `For` loops using the same bound resolver as
  Stim, QIR and QuantumCircuit. Repeated QASM permutations compose correctly
  and share their classical swap temporary. QIR preserves global barriers and
  reuses barrier declarations across repeated calls. QASM preparation also
  follows the current permutation. Deprecated QIR retains supported permutations
  but rejects mixed quantum/classical permutations that previously lost the
  classical part. QASM also rejects `For` bodies with unbound loop-variable
  references and element permutations mixing quantum and classical refs. Declared
  registers may share a string `For` variable's name. **Breaking:** explicit
  `LoopVar` names that collide with any register or allocator in the program,
  or with an enclosing block input's name, now raise `ValueError` during AST
  conversion; rename one to avoid ambiguous expressions.
  **Breaking:** quantum register/allocator names (`QReg`, `QAlloc`, including
  children) must be distinct from classical register (`CReg`) names throughout
  the program. AST conversion now raises `ValueError` naming the collision
  and asking callers to rename one, before a classical permutation can be
  mistaken for a qubit relabel. A block input's parameter name is not a
  register name, so library blocks such as Steane `H` (input `q`) still accept
  a `CReg` named `q`. QIR reports loop-variable-indexed assignment targets as
  unsupported instead of as undeclared registers.
  Stim rejects mixed quantum/classical
  permutations while retaining classical-bit permutation provenance invalidation;
  QIR rejects cross-kind permutation pairs with an actionable error.
  Stim invalidates the whole register's measurement provenance after a symbolic
  bit assignment, so later conditions cannot read stale measurement records.
  QASM, Stim, QIR and QuantumCircuit report actionable errors for symbolic
  `Permute` indices. Stim's undeclared `Permute` diagnostic names the missing
  register and directs callers to declare it in Main or an ordinary Block.
  Deprecated `QIRGenerator` now
  rejects `For` and `While` instead of executing their bodies once and directs
  callers to `SlrConverter(...).qir()`. Barrier conversion widens individual
  qubits to their owning allocator, preserving operand order without duplicates.
  Barrier tuples and lists expand recursively; invalid and loop-variable qubit
  operands raise `ValueError`. Barriers do not count as scratch-slot uses or
  definitions in Guppy. QASM barriers use declared root registers and follow the
  current permutation; global barriers in fragments with no declared registers
  now raise instead of disappearing. Empty global barriers in complete Main
  programs remain valid. QASM and QIR deduplicate overlapping parent/child
  barrier operands at the physical-qubit level in first-appearance order.
  Both QASM generators use a legal, collision-free classical swap temporary,
  declared once (#1238).

- **Breaking:** `pecos_engines::byte_message::protocol::MessageFlags` is a plain
  `u8` newtype with `NONE` and `bits()`. The `bitflags`-generated methods and
  operators and the `RESERVED_*` constants are removed; no flag was ever defined.
  The wire format and `MessageHeader::get_flags()` values are unchanged.

- `SamplingEngine::sample_statistics`, and Python `DemSampler.sample_statistics`
  when it counts every `L<n>` output, gave neighbouring parallel chunks
  overlapping random streams for DEMs with at least 50 mechanisms and at least
  1000 shots (#1487). That inflated the run-to-run variance of every count about
  2.6x, so error bars computed from the shot count were too small. Chunks now
  draw independent shots. Seeded results on this path change, and they reproduce
  only for a fixed Rayon thread count.

- `SparseStab`, and therefore `StabilizerEngine` and `Stabilizer`, now use an
  adaptive sparse set. Initial memory is O(n) instead of O(n^2), and tableau
  memory scales with its nonzeros; measured peak memory at 130k qubits fell
  from 13.2 GB to 0.59 GB. This is a breaking change for Rust code that names
  the generator set type; `SparseStabBitSet` and `GensBitSet` retain the old
  type. Typical small-code gate throughput is about 1.25x slower than before.
  Pivot ties now choose the lowest generator id everywhere, changing stored
  generators after measurement, but not outcomes, for the insertion-ordered
  variants `SparseStabUnsortedVecSet`, `SparseStabHybrid`,
  `SymbolicSparseStabVecSet` and `SparseStabYUnsortedVecSet`, and for
  `GensVecSet::refactor`.

- `SparseStab` has an opt-in measurement rule,
  `with_measurement_rule(MeasurementRule::RefactorDecouple)`. The default rule,
  `AaronsonGottesman`, is unchanged. The new rule has two parts:
  - on a deterministic Z measurement with source rows R, it chooses r0 by
    maximizing |S_r| - (|R|-1)|D_r| (ties go to the lowest id) and replaces
    S_r0 by the measured signed Z; with |R| = 1 nothing is replaced;
  - after every Z measurement it isolates the measured qubit as its own
    stabilizer/destabilizer pair.

  Outcomes and the stabilizer group are identical to the default rule; only the
  generators and destabilizers differ. Measured gains:
  - surface-code syndrome extraction does about 2.5x less work per gate, and
    deterministic measurement work becomes nearly constant;
  - a round at 522k qubits runs 2.4x faster;
  - on the 6.6.6 color code at 98k qubits, a round runs about 2.6x faster.

  On typical small codes it is 1.075x slower (geomean). That is why it is
  opt-in for now.

- With destabilizer sign tracking enabled, `SparseStab` now maintains full
  destabilizer phases through measurement, including the default rule's random
  measurement path. `SparseStabGeneric::mz_with_work` measures one qubit and
  also returns `MeasurementWork`, the refactor and decouple work that
  measurement executed, for benchmarking.

- `SparseStab` has an opt-in batch measurement order,
  `with_measurement_batch_order(MeasurementBatchOrder::BitReversed)`. It measures
  batch positions in bit-reversed order and returns results in caller order.
  The outcome distribution is unchanged, but seeded outcomes change. On the
  6.6.6 color code with the refactor rule, touches per gate grow as sqrt(n)
  instead of linearly: at d = 511, 117.6 with bit-reversed order versus 1,134.9
  in caller order (2,856 with the default rule in caller order). On the surface
  code at d = 511, the refactor rule uses 59.3 touches per gate with bit-reversed
  order versus 82.3 in caller order. On the typical small-code workloads
  (surface, color, bivariate bicycle, hypergraph product and tricycle codes),
  refactor plus bit-reversed order is 1.18x slower than the default (geomean),
  so it stays opt-in.

- Python: C4-Helix two-block transversal-CNOT circuits render to certified Guppy
  programs with block-prefixed gadget functions and result tags, using 44 qubits.
  `cnot_definitions` supplies typed parities for `build_dem_from_guppy`.

- Python: C4-Helix two-block circuits apply a transversal CNOT between syndrome
  rounds, with block-prefixed measurement labels and discovered detectors
  (`cnot_circuit`, `cnot_definitions`); measured distance is exactly six.

- Python: C4-Helix logic words render to certified Guppy programs with reusable
  gate gadgets and data relabels. `logic_definitions` supplies typed detectors
  and signed observable references for `build_dem_from_guppy`.

- Python: C4-Helix logical gate gadgets flag all seven physical CZs and compile
  signed two-qubit Cliffords with minimal S0S1 count. Logic circuits discover
  detectors using pulled-back logical conjugates. Distance tests pin the
  gate-only weight-six witness, an exact full-noise Z distance of six, and the
  owner-accepted full-noise X distance of four.

- Python: `pecos.guppy_gen.helix` renders certified C4-Helix memory programs
  with scalar, round-free result tags and `mem_swap` swap-out gadgets.
  `pecos.qec.helix.memory_definitions` supplies typed detectors and observables
  for `build_dem_from_guppy`. Helix lowering supports step-order certification
  alongside ASAP detector discovery through the shared measurement reader.

- **Breaking:** two-qubit gates in `pecos-simulators` now reject repeated-qubit
  pairs in debug and release builds. Such inputs could previously cause undefined
  behaviour or a wrong state in the sparse stabilizers and `DenseStab`, but were
  accepted elsewhere, including correct global-phase RZZ operations in
  `StateVecSoA` and `DensityMatrix` and no-op gates in `CoinToss`.
  Plain Rust gates panic; `CliffordRotation::try_*` returns `Err`. Selene simulator
  plugins and `SeleneAdapter` return an error. The Python `SparseStab`, `Stabilizer`,
  `StateVec`, `StabVec`, and `PauliProp` bindings reject repeated pairs with
  `ValueError` in direct two-qubit calls and `run_gate`, including gate batches
  reached through `run_circuit` and `add_faults` where available. Fixed-register
  versions of these bindings also reject out-of-range qubits in `run_1q_gate`,
  out-of-range pairs in `run_2q_gate`, and out-of-range locations
  before applying a `run_gate` batch; growable native `PauliProp` has no fixed
  register limit. Validation includes `run_gate(..., simulate_gate=False)` and
  the two-qubit identity `"II"`. Native single-qubit batches are also validated
  for shape and bounds before mutation. Malformed locations in native-binding
  `run_gate` batches (including negative indices) raise gate-named `ValueError`s.
  The native `CoinToss` binding's `run_gate_2` likewise rejects repeated and
  out-of-range operands; `run_gate_1` and `run_measure` now also reject
  out-of-range indices.
  Rust batches are checked for repeated pairs before mutation. `identity` and
  `apply_global_phase` on the sparse stabilizer types now also reject out-of-range
  qubits. Sparse and dense stabilizer gates no longer use aliasing `unsafe` borrows.

- PHIR `RZZ(0)` resolves to the two-qubit identity `II`, preserving its pair
  operands and no-op behaviour across `HybridEngine` backends.
- Gate registry decomposition rejects incorrect qubit/angle counts and invalid
  step references with actionable errors instead of panicking. Rust `decompose`
  and builder `step*` methods now return `Result`; builders reject out-of-arity
  qubit positions and incorrect step operand/angle-source counts as steps are added.
  Each step is a single gate (batched operands are rejected); `Custom` steps keep
  a registry-defined angle count.
  Python reports these input errors as
  `ValueError` and reuse of a consumed builder as `RuntimeError`.

- **Breaking:** an SLR multi-qubit gate on whole registers applies element-wise:
  `CX(q, r)` is `CX(q[i], r[i])` for every `i` and requires equally sized
  registers (#1476). It used to become a single gate on the wrong qubits
  (`cx q[0], q[1]`). Arguments that do not define the qubit groups, such as a
  register mixed with single qubits (`CX(q[0], r)`), lists or slices, or a
  qubit count that is not the gate's arity, now raise `ValueError` instead of
  being truncated, and an AST `GateOp` of arity two or more must have exactly
  that many distinct targets. These rules also apply to the deprecated QASM,
  Stim, QuantumCircuit and QIR generators, including `QGate.gen("qasm")`.
  Parallel optimization now tracks register and tuple operands by individual
  qubit, preserving dependencies with gates on their elements; a loop-variable
  qubit counts as its whole register, leaving its rejection to the code
  generators. Single-qubit
  gates expand whole `QAlloc` operands into their available qubits and reject
  non-qubit or empty arguments. Unsupported loop-variable qubit indices now
  raise a `ValueError` naming the gate instead of failing with an attribute
  error or a generic argument-count error.

- Python: `pecos.qec.helix` adds C4-Helix [[20,2,6]] memory gadgets,
  slot-aware ASAP lowering, and memory circuits with discovered detectors and
  two logical observables. `OpType.RELABEL` exchanges two slot bindings without
  applying a gate; surface renderers (Stim, DAG, TickCircuit, and surface Guppy)
  reject it explicitly. `pecos.guppy_gen.helix` renders it as `mem_swap`.

- **Breaking:** SLR block conversion rejects input names that capture unbound
  outer references in the block body. The error identifies the block, input
  and reference; rename the block input to avoid the collision (#1472).

- **Breaking:** SLR to `QuantumCircuit` conversion preserves measurement
  destinations in `var_output` and declares classical register sizes in
  `cvar_spec`, while `qvars` and `qvar_spec` preserve root qubit-register names
  and sizes in PHIR. Running the legacy hybrid engine leaves `cvar_spec` unchanged.
  Unsupported classical assignments, permutations of unknown or classical
  registers (including Block-local CRegs), and unresolved block calls now raise
  instead of being silently dropped. Preparing an undeclared allocator reports
  an actionable error.
  Whole-register preparation resets every slot and applies its basis gates;
  PHIR conversion translates `RESET` to `Init`.
  Operations sharing any qubit use separate ticks, including nested Parallel
  blocks; disjoint operations retain parallel grouping. PHIR conversion reads
  destinations from `Measure` gates and rejects a single `var` for multiple
  targets or incomplete `var_output` metadata (#1473).

- Stim and QIR generation now prepare every slot for allocator-wide preparations,
  applying the same basis gates as explicit-slot preparations instead of silently
  dropping PZ resets (#1473).

- SLR adds `SlrConverter.stim_with_records()` and `ast_to_stim_with_records()`
  to map Stim sample columns to the classical bits written at measurement time,
  including repeated measurements and unstored results. Existing Stim output
  is unchanged (#1465).

- `pecos.qec.discover_detectors(tc, observables=(), conjugates=())` (Rust:
  `pecos_qec::fault_tolerance::detector_discovery::discover_detectors`) finds
  detectors of a Clifford `TickCircuit` from latest deterministic tick suffixes.
  Declared observables are completed with random-source records and require
  conjugate logical operators supplied at tick boundaries. Each conjugate must
  flip only its own completed observable, rejecting dependent declarations.
  Detectors are cleaned of declared logical content relative to those conjugates,
  retaining an independent set that prefers unflipped local detectors. Undeclared
  deterministic logicals remain detectors. Conjugates must commute with every
  measured check: records alone cannot verify this, and a wrong conjugate can
  silently lower the fault distance even when pairing passes.

- `SymbolicSparseStab` and `SymbolicSparseStabVecSet` reset a qubit that is
  entangled with others instead of postselecting it (#1360). Its partners now
  carry the reset's hidden random outcome, so a Bell partner measured later is
  random rather than reported deterministic. `symbolic_measurement_history`,
  `InfluenceBuilder`, the DEM builders and the samplers built on them give
  correct determinism and detectors for such circuits. `MeasureZLeaked` is now
  supported in these record-aligned replays: its outcome stays hidden until a
  recorded measurement observes it. Breaking:
  `MeasurementHistoryError::LeakedMeasurementNotRepresentable` is removed, and
  `SymbolicSign` gains a public `hidden` field (struct literals must set it, and
  equality compares it).

- MX leaves the measured qubit in its X-basis eigenstate everywhere, as
  `CliffordGateable::mx` specifies. The stabilizer, sparse-stabilizer, stab-vec,
  density-matrix and state-vector engines, `CircuitExecutor`, the `pecos-qec`
  replays (`InfluenceBuilder`, `symbolic_measurement_history`, the fault-check
  runner, the DEM builder's crosstalk replay) and the SLR converters from Stim
  and `QuantumCircuit` (MX and MY) previously left it in a Z eigenstate. Outcomes
  change only for circuits that reuse a qubit after MX (or, in the SLR
  converters, MY) without a reset: such reuse now gives the correct outcomes
  and detectors.

- **Breaking:** the SLR converters from Stim and `QuantumCircuit` no longer
  drop, alter or shift gates and measurement records silently (#1370); input
  they cannot convert now raises instead of becoming a comment. From Stim,
  `MR`, `MRX`, `MRY` and inverted targets (`M !0`) are converted, and a
  `REPEAT` block that measures is unrolled so each iteration writes its own
  bits. Unsupported gates (for example `SQRT_X`, `ISWAP`, `MPP`, `MXX`, `MPAD`
  and the heralded channels) and classical-feedback or sweep-bit targets
  (`CX rec[-1] 1`) raise `NotImplementedError`. Noise channels, and the noise
  argument of a measurement, become `// Noise:` comments with the full
  instruction text, and annotations such as `DETECTOR` stay comments with
  their arguments. From `QuantumCircuit`, the long-form measurement symbols
  (`measure X`, `Measure +Y`, ...) are measured in their basis and advance the
  bit offset. Unsupported symbols raise `NotImplementedError`, including `RX`,
  `RY` and `RZ`, which are rotations, and `R`, which is `SY`; all four were
  previously converted to resets. Measurement destinations are honoured: a
  measurement with `var_output` or `var` writes that bit, registers come from
  `cvar_spec` and the named destinations, and a measurement without a
  destination stays bare, so SLR -> `QuantumCircuit` -> SLR keeps every
  destination. A circuit with no destinations and no `cvar_spec` still writes
  its measurements in order to a single `c` register. SLR codegen always emits
  `cvar_spec`, including an empty mapping when no classical registers are
  declared, so bare-only programs round-trip without gaining destinations.
  Classical register names must match `[A-Za-z_][A-Za-z0-9_]*` and must not be
  `q`, which is reserved for the converter's quantum register; invalid names
  raise `ValueError` with a renaming instruction before emission. Other gate
  parameters, malformed destinations, malformed one- or two-qubit locations, negative
  qubit indices and two-qubit gates on one qubit raise `ValueError`. The
  `ParallelOptimizer` also keeps two measurements that write the same bit in
  order. Symbolic result indices conservatively write every bit of their
  register, preserving the clean Guppy/HUGR rejection of symbolic LoopVar
  indexing. Classical operations and operations without qubits act as ordering
  barriers inside `Parallel`, so assignments cannot move ahead of their input
  measurements or past later operations.

- Live scheduled simulation now admits `StabilizerEngine` (`pr.stabilizer()`) with
  checked stochastic noise. Coherent idle rates and unsupported rotations reject
  before current-input execution. Scheduled profiles no longer cap the qubit
  count (previously 1..=16 for StateVec). Per-batch record and spectator counts
  are bounded by the 64 MiB schedule byte budget instead of fixed counts (4096
  operations and 16,384 spectator targets per batch). Spectator IDs passed to
  `ScheduledCrosstalk` are checked against the profile capacity at admission
  rather than a fixed bound. Preparation-crosstalk expansion budgets scale with
  the admitted capacity.

- DEM, DEM-sampler, MEM, and lookup-decoder builders now reject nonzero idle
  noise when the circuit has no `Idle` locations, including `from_circuit`,
  the low-level inferred-annotation helper, the surface tick-circuit helper,
  `DemSamplerBuilder` in both raw and detector modes,
  `SamplingEngine::from_influence_map`, and `LookupDecoder::build`. Nonzero
  per-gate `Idle` rates count as idle noise. The error names the requesting
  settings. Insert idles with explicit durations or disable idle noise. Zero
  idle rates remain valid, and `from_guppy` now accepts them too instead of
  rejecting any supplied idle rate. `LookupDecoder::build` now returns
  `DemBuilderError` and validates gate-rate keys like the other builders.

- A nonzero `Idle` key in `p1_gate_rates` or `p2_gate_rates` is now rejected:
  `Idle` gates take noise only from the idle model, so the key was silently
  ignored. Use `p_idle` (`set_idle`) or per-gate `Idle` rates instead.
  `PerGateTypeNoise::to_neo_channel` likewise rejects these keys and a legacy
  `idle_rz` angle, which the neo channel cannot carry.

- **Breaking:** `NoiseConfig::uniform(p)` and `DemSamplerBuilder::with_uniform_noise(p)`
  (Python `DemSampler.raw_uniform` and `DemSampler.from_influence_map`) no
  longer set idle noise. Circuits with explicit `Idle` gates previously
  received `p_idle = p` from them and now receive no idle noise. To keep it,
  use `.set_idle(p)` or `.with_idle_noise(p)` in Rust, and
  `DemSamplerBuilder(influence_map).with_noise(p, p, p, p, p_idle=p).build()`
  in Python.

- Shot corpus format v2 stores detector fault-sector labels, and `SampleBatch.save`
  accepts a `DetectorErrorModel`. New readers accept v1 (unlabelled) and v2;
  every save writes v2, which older PECOS installations reject. Loaded batches
  report the version on disk; resaving does not mutate the source batch.

### Decoder changes

- Frontier has matching opt-in recovery in Rust and Python calls:
  strict errors, no-path reports, or explicit fallback predictions. `delta_max`
  enables capped doubling retries without changing K. Rust exposes
  `FrontierRecoveryDecoder`; Python uses `FrontierDecoder` method options.
  The `feasible_then_zero` fallback returns a verified DEM explanation when one
  exists, otherwise a flagged zero prediction. `DemFeasibility` in decoder-core
  provides reusable preparation independently of Frontier. The `frontier(...)`
  batch specification accepts the same controls for `SampleBatch.decode` and
  `DemSampler.decode`. Batch results retain recovery and logical-error records;
  fallback predictions are scored against truth, and undecoded shots remain
  explicit holes. Recovery-configured specs use provider protocol v2 to prepare
  the trellis and optional feasibility basis once per decode call, sharing them
  across workers with independent scratch. Their batch adapter uses prediction-only
  attempts; detailed direct calls retain full results. Defaults and provider
  protocol v1 remain unchanged.

- Circuits can supply typed `measurement_classes` metadata to derive detector
  `fault_sector` labels from parity-reduced record support, with explicit-label
  agreement checks during definition resolution and DEM construction. Resolved
  circuit definitions carry the effective labels. Rust CSS memory builders emit
  these classes; Python `DemBuilder.with_circuit_metadata` copies all four DEM
  metadata attributes, checks detectors, observables and the count against the
  circuit, and rejects an influence map whose measurement records differ from the
  circuit's. Manual Rust and Python DEM builders accept class JSON in influence-map
  record order; Guppy builders do not accept positional classes.
- `LogicalCircuitBuilder` detector `fault_sector` labels follow the code's
  stabilizer family across a transversal H; previously post-H detectors were
  labelled with the measured family, which made graph decoders' labelled
  projection misdecode some single faults on transversal-H circuits.
- Graph decoders project raw hyperedges using `fault_sector` labels, with
  `irreducible="refuse"` by default and `"drop"` on request. Already-decomposed
  `^` input whose components are all graphlike is used as given.
- DEMs that `LogicalCircuitBuilder` composes from cached slices keep detector
  `fault_sector` labels, matching the full compile. Rust: `DemSliceDetector` gains
  `fault_sector` and is no longer `Copy`.
- Perturbed ensembles keep zero-probability errors at exactly zero in every
  perturbed copy; previously they were raised to `1e-15`.
- Rust: `DecoderFactory::decode_model` returns `Result<PreparedModel, _>` and
  `DecodeResult` carries `projection`. The `AStar` and `PecosUf` spec variants
  take config structs; `StructuredDem::try_new` takes detector fault sectors.
  `DetectorErrorModel::to_structured_decoder_dem` now parses the model's standard
  text and overlays labels: probabilities are those of the text (rounded, see
  #1260) rather than exact, and tracked-Pauli outputs are omitted rather than
  rejected.

- `windowed` specs with a buffer previously returned the result of a monolithic
  decode by `sandwich_phase2` (correlated PyMatching by default). Callers who want
  that result should request the monolithic decoder directly. `windowed` is now
  a streaming decoder and requires `inner`, `buffer`, and `step`. It commits whole local
  correction components and carries their full detector incidence. The old
  modes and their tuning options have been removed.
- `PyMatchingDecoder`'s edge decode now applies correlations when the decoder
  was built with them.
- `DetailedDecoder::decode_to_edges` for `PyMatchingDecoder` now returns the
  correction edges with their weights and observables. Previously it returned
  matched detection-event pairs with zero weights and no observables.


### Python additions

- `pecos.analysis.circuit_parallelism` measures how densely selected operations
  of an existing `QuantumCircuit` pack into layers that preserve per-qubit and
  condition order, and reports mean operations, active qubits and density for
  all selected layers and for unconditional layers only. Unselected and
  zero-qubit operations are barriers unless explicitly projected out.

- Decode APIs and `build_decoder` accept a `DetectorErrorModel` object as standard
  text plus labels. Graph specs accept the `irreducible` keyword, and results
  expose a `ProjectionReport` via `.projection` when preparation shares a projection.

- Rendered surface-code SZ teleportation uses `correction="physical"` by default
  to execute the conditional logical Z (the Guppy/Helios idiom), or
  `correction="record"` to only record `sz_correction` for frame tracking.
  These string modes replace the boolean switch; other values raise `ValueError`.
  Both modes output the frame bit.
  The builder's observable mask remains the DEM in all cases; exported
  `crossed_teleportations` will support a future executed-run transcription.
  Mask extraction on rows from a program that executed the correction counts it
  twice.

- `t_teleportation_decision_model(patch, rounds_before)` models the first T/TDG
  teleportation correction decision. `detection_events` transcribes a program's
  records into its detectors, and `build_dem` builds its DEM from a native trace
  of a Clifford stand-in, so the DEM's noise matches the program's per native
  gate, including single-qubit noise.
- `make_surface_t_teleportation(..., forced_decision=...)` forces the first T/TDG
  teleportation correction. `TeleportationDecisionModel.run_decoded` runs both
  forced variants through a caller-supplied runner bound to one seed and selects
  each shot by the decoded decision, giving per-shot decoded feed-forward results
  (`DecodedDecisionRun`) at twice the shot cost. `decode_decisions` decodes the
  first decision from program results.

### Python breaking changes

- `SurfaceCircuitStep` is renamed to `CircuitStep` and moves, with `OpType`, to
  `pecos.qec.circuit_steps`; `pecos.qec.surface` and `pecos.qec` export both.
  The old name is removed.

- `LogicalCircuitBuilder.build_dem` returns a `DetectorErrorModel` object; use
  `str(dem)` for text. Graph decoders given the object apply its detectors'
  `fault_sector` labels, so their predictions can differ from decoding the text.
  Python decoder providers take text only: they reject the object, and they
  reject a corpus saved from it when it is decoded with `dem=None`.

- PHIR declaration sizes reject explicit null, including with
  `phir_validate=False`. The PECOS schema is deliberately stricter than upstream
  PHIR, which permits null classical sizes. Omit classical sizes for inference;
  quantum sizes remain required. In PyPHIR and the Python interpreter,
  non-JSON or non-finite declaration fields and oversized Python integers report
  the register or directive and a bounded representation of the invalid value;
  int, str and float subclasses are accepted. Missing or non-string
  declaration names report the declaration kind and offending value before size
  validation. QuantumCircuit export rejects None widths in qvar_spec and cvar_spec
  with instructions to supply a qubit count or a classical width from 0 to 64.

- Signed whole-register PHIR Result copies now sign-extend to i64, agreeing
  with `=` regardless of source backing type. Native output changes: copying
  i8 -8 to u64 now yields 18446744073709551608, rather than 248.
- PHIR bool declarations reject sizes above 1; use size 1 or omit the size.
  Assignment and ffcall returns must name declared classical registers, and
  indexed writes must be below the declared size. Invalid writes raise
  `ValueError` instead of being dropped or creating undeclared targets.
- Malformed Result entries use shared JSON diagnostics: wrong types (including
  bool indices) raise `TypeError`; negative indices raise `ValueError`, on
  native/legacy execution and both HybridEngine interpreters, even when schema
  validation is disabled.

- PHIR measurement destinations must be declared classical registers. The native
  engine (including `sim(PhirJson(...))` and `PhirJsonEngine`) no longer creates
  undeclared destinations. Both HybridEngine interpreters raise `ValueError`
  rather than `KeyError` for undeclared measurement registers, and reject writes
  outside the declared size instead of dropping the bit. Signed register sizes
  exclude the sign bit from measurement destinations. JSON-to-module conversion,
  which supports only straight-line programs, checks each measurement destination
  when it compiles. Native execution and both interpreters check destinations
  when the measurement runs.
- Result rejects quantum destinations, unknown classical sources and out-of-range
  indexed references with named errors. Declare classical sources and use a
  classical destination or a new export name.

- `sim(PhirJson(...))` and `PhirJsonEngine` reject repeated qubit IDs within
  one qop and incorrect angle counts, including angles on gates that take none
  (for example, H with angles). Put sequential uses of a qubit in separate qops
  and supply only the angles specified for that gate. Two-qubit argument groups
  must be pairs. HybridEngine's default Rust interpreter and `cinterp="python"`
  reject empty qop args and repeated qubits, even with `phir_validate=False`.
  Both use native validation and raise the same `ValueError` messages for invalid
  gate names, grouping, counts or targets. Omit zero-target qops.
- Result operations require equally sized, nonempty args and returns arrays;
  mismatched or empty mappings raise `ValueError` instead of silently truncating.
- Seeded noisy samples change for QuantumCircuits with consecutive same-type
  gates on overlapping qubits: qc2phir now keeps them in separate operations.
  Previously, noise was applied after the whole merged operation.

- PyPHIR rejects unknown angle units with `ValueError` (and nonstring units with
  `TypeError`); use `rad`, `pi`, or `deg`.
- The legacy `PhirJsonEngine` uses native validation and execution exclusively.
  Python interpreter fallbacks and pytest-dependent outcome rewriting are removed.
  Scalar measurement outcomes are buffered until the whole native batch is
  available. Deliver all outcomes from `process_program()` before requesting
  the next batch.
  Results that cannot fit its u32 dictionary API now raise `ValueError`.
- Removed `pecos.execute_llvm`; use `pecos_rslib.hugr_lowering.compile_hugr_to_qis`
  for lowering and `pecos.sim` for execution.
- Removed `pecos.compilation_pipeline.compile_guppy_to_llvm`; compose
  `compile_guppy_to_hugr` with `compile_hugr_to_qis` instead.
- Removed `pecos.engines.compile_hugr_to_qis`; use
  `pecos_rslib.hugr_lowering.compile_hugr_to_qis` instead.
- Removed `pecos.engines.get_compilation_backends`; use `compile_hugr_to_qis`
  directly to compile with the required compiler.
- Removed `pecos.get_guppy_backends`; use `pecos.sim` directly to run programs.
- Removed the HUGR converters from `pecos.circuit_converters`: `hugr_to_dag`,
  `guppy_to_dag`, `dag_to_gate_sequence`, `UnsupportedHugrStructureError`,
  `hugr_to_ast` and `guppy_to_ast`. For a DAG, use the QIS trace route
  `trace_program_to_tick_circuit(...).to_dag_circuit()`; to run a program, use
  `pecos.sim`. SLR AST conversion is unchanged.
- Guppy compilation (`compile_guppy_to_hugr`, `pecos.Guppy`, `pecos.sim`) accepts
  only `@guppy` function definitions (`guppylang.defs.GuppyFunctionDefinition`) and
  raises `ValueError` for anything else. Objects returned by `with_opt_level(...)`
  or `with_minimal_opt()` are no longer accepted.
- Removed `pecos.protocols.GuppyCallable`; annotate Guppy definitions with
  `guppylang.defs.GuppyFunctionDefinition` and use `compile_guppy_to_hugr` or `pecos.sim`.

- Seeded samples change for every engine on the shared Monte Carlo loop (including
  QIS/Guppy, QASM and PHIR). A seed now determines each shot from its global index,
  independently of the worker count and random draws in earlier shots.

- Removed `DemBuilder.with_measurement_order` and `DemSamplerBuilder.with_measurement_order`
  from `pecos_rslib.qec`, including their type stubs. Write detector/observable records
  in influence-map (emission) order, or reference stamped `meas_ids` in metadata.
  For a foreign record frame, permute sampled outcomes after sampling.

- `TickCircuit.add_observable` now accepts `reference=0` or `reference=1` to store
  the optional noiseless observable value, with the JSON parser's integer-only validation.
  Omitting it still records an unknown reference, which observable-flip extraction
  refuses. CSS memory producers `bb_memory_circuit` and `coloration_memory_circuit`
  now emit their structurally derived references. Arbitrary Guppy specs and
  coin-toss output inference leave unknown references absent; typed specs preserve
  an explicit `Observable(..., metadata={"reference": value})`.

- `pecos.quantum.hugr_to_dag_circuit`, `hugr_op_to_gate_type`,
  `gate_type_to_hugr_op`, `is_quantum_operation`, and
  `pecos_rslib.HugrConversionError` have been removed, including their
  `pecos_rslib.quantum` and `pecos.quantum` re-exports.
- `pecos.experimental.execute_hugr_symbolic` and `execute_hugr_symbolic_noisy`
  have been removed. Use `trace_program_to_tick_circuit(...).to_dag_circuit()`
  with `execute_dag_circuit_symbolic` or `execute_dag_circuit_symbolic_noisy`.
- `pecos_rslib.resolve_result_tags_for_guppy` now takes the Python-computed
  tag-occurrence map and static measurement count instead of HUGR bytes.
  `extract_result_tag_measurements_for_guppy` and
  `guppy_hugr_has_nontrivial_control_flow` have been removed; static result-tag
  analysis and control-flow checks now run in Python.
- The symbolic circuit executor now accepts rotations at Clifford angles, and
  `QAlloc` prepares the qubit in |0>. Preparation noise applies an X error to
  Z-basis preparations and a Z error to X-basis preparations, after preparation.
  Resets clear incoming faults, and measurement-and-reset operations apply
  measurement noise before reset and preparation noise afterwards. Gate noise
  remains attached to each physical gate before Clifford lowering. Noisy symbolic
  statistics for Guppy programs differ from the removed HUGR route because noise
  now attaches to each native QIS gate: for example, one Guppy `h` becomes two
  native gates. Measurement records follow the circuit's measurement order
  (runtime order for a traced program), including independent measurements.
- `extract_detection_events_and_observables` no longer treats an observable with no
  noiseless reference as having a reference of zero, and raises when its lazy
  observable-flip sequence is accessed. The second result is now a reusable lazy
  `Sequence`; use `list(...)` to materialize it. Detector-only callers can discard it.
  Missing references include observables carried only by circuit annotations, such as one added with
  `TickCircuit.observable`, since an annotation has no reference slot. Previously such
  an observable extracted flips from its raw parity, which is wrong whenever its
  noiseless value is one.
- `extract_detection_events_and_observables` now returns declared observable ids
  rather than positions in the metadata list. Callers using these ids as array
  indices need a width of maximum observable id plus one, not the entry count.
- `extract_detection_events_and_observables` now raises
  `MissingObservableReferenceError` for observable metadata missing `id` or
  `reference`, with non-integer or duplicate ids, or with a reference other than
  integer 0 or 1 (booleans are rejected). Metadata carrying no reference is no
  longer accepted when consuming observable flips; the surface producers
  `LogicalCircuitBuilder.to_tick_circuit` and `TickCircuitRenderer` (including
  `build_memory_circuit` and `generate_tick_circuit_from_patch`) currently emit this field.
- `pecos.qec.empirical_correlation_table` now reports reference-relative observable
  flip rates instead of raw parity rates, uses declared observable ids instead of
  metadata positions in its keys, and raises `MissingObservableReferenceError`
  for reference-free metadata that it previously tabulated. Unlike the empirical
  function, `exact_correlation_table` still reports raw parity rates.
- `MissingObservableReferenceError` is now exported from `pecos.qec` as well as
  `pecos.qec.surface`. `ObservableReferenceDisagreementError` has been removed
  along with the probabilistic two-seed reference check; surface producers
  use one replay to compute a reference. LogicalCircuitBuilder guards determinism;
  TickCircuitRenderer trusts the caller to supply a deterministic readout.
- `pecos_rslib.Hugr` and `pecos_rslib.programs.Hugr` have been removed. Use
  `pecos.Hugr`/`pecos.Guppy` or
  `pecos_rslib.Qis(pecos_rslib.hugr_lowering.compile_hugr_to_qis(...))`.
- `pecos_rslib_llvm.compile_hugr_to_qis` has been removed. Use
  `pecos_rslib.hugr_lowering.compile_hugr_to_qis`.
- Guppy/HUGR programs no longer run on the neo stack: `.stack("neo")` raises
  `ValueError`. HUGR reaches the engines stack as QIS. HUGR-to-QIS lowering now
  happens when `sim()` is called, so compilation errors raise from `sim()`.
- `keep_intermediate_files` now keeps `program.ll`, the QIS source, instead of
  `program.hugr`.
- QIS simulation builders can now be run more than once.
- `sim(Qis(...))` no longer resolves the default Selene runtime or loads the
  program when `sim()` is called. Both happen at the first `run()`, `build()`,
  or `capture_operation_trace()` unless `.classical()` supplies an engine, so a
  missing runtime or an invalid QIS program now raises from that call.
- `.foreign_object()` on QIS programs, including lowered Guppy/HUGR programs,
  is refused pending issue #854.
- `LogicalCircuitBuilder.build_algorithm_descriptor(buffer=0)` now rejects a
  non-terminal segment when its source-tracked detector model requires forward
  look-ahead. Omit `buffer` to derive the safe minimum automatically, or pass at
  least the reported number of rounds. Segment dictionaries now distinguish the
  backward-compatible commit count (`num_detectors`, also available as
  `num_commit_detectors`) from the detector count in the halo-bearing segment DEM
  (`num_window_detectors`).
- `WindowedLogicalSubgraphDecoder(dem, stab_coords, step, buffer)` now requires
  `step` and `buffer`; they previously defaulted to 8 and 4.

- Python bindings that turn a float into an angle raise `ValueError` for NaN or
  infinite input, including `QuantumCircuit.append`, which stays atomic.
- Detector and observable annotations no longer carry a derived Pauli string:
  `annotations()` dicts drop `"pauli"` for detectors and observables, and the
  observable `pauli` field is removed from `circuit_definitions()`. Use
  `measured_pauli(meas_id)` / `measured_paulis(meas_ids)` on `DagCircuit` and
  `TickCircuit` for each measurement's basis and qubit. The plural method returns
  `(basis, qubit)` pairs aligned with its input IDs.
- `PauliProp` no longer has a fixed width; its constructor takes only
  `track_sign`. Pickles of `PauliProp` objects from earlier versions do not load.
- A qubit listed twice in a Pauli string is rejected by every constructor and
  parser, and `to_dense_str(n)` raises when the support does not fit in `n`.
- `QuantumCircuit` raises `QubitConflictError` when a different gate is added on
  a qubit already used in the same tick, instead of dropping the gate.
- `StateVecEngine` keeps the qubit count it was constructed with; addressing a
  higher qubit raises instead of resizing the simulator.

- Simulation `build()` and `run()` map input errors to `ValueError`, with the
  message as `"<context>: <detail>"` (no `Input error:` prefix); genuine
  execution failures remain `RuntimeError`.

### Python bug fixes

- Stabilizer generator products now include the ZX = -XZ reordering phase
  everywhere they are formed. `SparseStabPy` refactoring and `remove_stab`
  previously could give a new or surviving generator the wrong sign.
  `find_logical_signs` gave the wrong sign for a logical operator whose Y count
  is 2 or 3 mod 4. `remove_stab` and `is_not_stabilizer` now test commutation by
  the combined X/Z overlap parity; before, an operator whose X and Z overlaps
  with some stabilizer were both odd (so it commutes) was reported as
  anticommuting. `refactor(state, xs, zs)` with the default `choose` and
  `protected` no longer raises `KeyError`.

- SZZ physical-prefix lowering (`szz_physical_prefixes=True`) folds `F`, `FDG`,
  `SY` and `SYDG` into the pending Clifford. Before, they jumped ahead of the
  pending gates, so Z-basis memories with
  `clifford_frame_policy="global_axis_cycle_f"` had random noiseless detectors;
  they are now deterministic. X-basis memories with that policy, and
  `global_axis_cycle_f2`, still raise because no physical prefix is defined for
  their pending Clifford. Forward-flow analysis and lowering now raise on any
  step they have no rule for.

- `StimRenderer` raises on `PREP`, `F`, `FDG`, `SY`, `SYDG`, `X` and `Z` steps
  instead of silently dropping them. `TickCircuitRenderer` renders all of them.

- The Python PHIR interpreter releases cached Result operations on a full reset.
  Declaration size diagnostics now give quantum or classical size guidance on all
  PHIR paths, including when JSON parses an oversized integer as a float.

- PHIR bool declarations without a size use one bit on all execution paths.
  The converter preserves the inferred size in executable variable declarations.
  The Python interpreter checks declarations and Result reference syntax at load.
  Result counts are checked when the Result executes, like native and the Rust
  interpreter; unexecuted branches do not raise count errors. Successful decoding
  is cached per Result until the next init or full reset, including Results passed
  directly to handle_cops or execute. Later shots avoid JSON/FFI validation for these Results,
  measured bits and declaration resets. Measurement destinations are checked
  against declarations when results arrive, including rejection of bool/float
  indices.
  Direct get_bit calls do not require program declaration metadata.
- PyPHIR classical-input validation leaves angles and metadata untouched,
  accepting scalar metadata in parsed PHIR dictionaries without requiring the
  entire program to be JSON-serializable. Structural errors remain the schema
  or parser's responsibility; validation projections skip malformed structures.
- `run_phir_sim` retains `ValueError("Failed to parse PHIR: ...")` for ordinary
  parse failures. The legacy bridge retains ValueError for unrelated external
  failures; only malformed Result references use the documented shared
  TypeError/ValueError classification.

- PyPHIR parses bool declarations, and the Python interpreter supports their
  one-bit measurement and assignment storage. Optional schema validation accepts
  bool declarations and valid indexed Result references.

- Both PHIR interpreters preserve indexed Result sources and destinations and
  narrow whole-register copies to the destination width. Indexed copies no
  longer disappear or copy the entire register.

- `QuantumCircuit.to_phir_json()` merges consecutive quantum operations only
  when all targets are disjoint. Repeated H/Measure operations and CX ladders
  retain their order and measurement destinations across ticks. Compaction no
  longer crashes with `KeyError('args')` when an export precedes a quantum
  operation, or `KeyError('returns')` when an unnamed measurement precedes a named
  one. Tracking accumulated qubits makes compaction linear in the number of targets.
  Zero-target quantum gates are omitted so both HybridEngine interpreter paths
  accept the exported circuit.

- The legacy PHIR-JSON bridge now uses the native command generator, preserving
  all targets and pairs in broadcast gates and all measurement destinations.
- PyPHIR converts degree angles to radians consistently with the native engine.
- `quantum-pecos` now requires `tket~=0.15.9` and `selene-hugr-qis-compiler~=0.4.3`
  (also the floor of `pecos-rslib`'s `hugr` extra). Earlier tket releases fail to
  compile some Guppy programs that convert a measurement result to a number and use
  it as a gate parameter, such as `rz(q, angle(0.5 * float(int(measure(a).read()))))`,
  with a `PyTK1DecodeError` while decoding a pytket `Barrier`. The fixed tket needs a
  newer `hugr`, whose float operations `selene-hugr-qis-compiler` 0.4.2 cannot load.

- Fixed Guppy result tags binding to the wrong measurement when HUGR node order
  differed from runtime order, such as with inlined helpers. Tags now bind from
  the lowered program that is executed. Errors for uncertifiable `result_tags` /
  `result_ref` programs have changed text: they previously mentioned runtime loops
  and now explain how to use positional records or measurement IDs instead.

- `StateVecEngine` no longer resets every qubit mid-shot when a later batch
  addresses a higher qubit (#1252).
- Weighted two-qubit noise labels (`p2_weights`) apply `"AB"` as `A` on the
  gate's first operand and `B` on its second; the sampling engine previously
  read them by absolute qubit index and dropped weighted two-qubit noise for
  gates not on qubits 0 and 1.
- `PauliStabilizerGroup` rejects generator sets that generate -I, and group
  membership, order and element enumeration account for dependent generators.
- A single-qubit PHIR-JSON gate listing several qubits applies to every listed
  qubit in the Rust PHIR-JSON engine, not only the first.

### Rust breaking changes

- pecos-neo decompositions are instantiated once per operand group, sized by
  the gate's registered qubit arity. Only a gate with no `GateSpec`, or one
  registered with arity zero, is still decomposed over its whole operand slice;
  `GateSpec::new` defaults to an arity of 1, so a user gate registered without
  `with_quantum_arity` whose decomposition uses operand index 1 or higher now
  needs an explicit arity. A decomposition whose operand indices exceed the
  registered arity, or a gate whose operand count is not a nonzero multiple of a
  positive registered arity, now returns
  `ExecutionError::DecompositionIndexOutOfRange` /
  `ExecutionError::DecompositionQubitArity` (or
  `ResolutionError::IndexOutOfRange` / `ResolutionError::QubitArity`) instead
  of running on a truncated or whole slice. `DecompOp::qubit_indices` is now
  exactly the indices given; constructors no longer pad it with zeros, so a
  manually built `DecompOp` must not include padding. `CircuitResolver` groups
  by `GateDefinitions` arities (core gates by default, user gates via the new
  `with_definitions`), reports decomposition cycles as
  `ResolutionError::CircularDependency`, and bounds nesting with the new
  `ResolutionError::MaxDepthExceeded` (the same default depth limit
  as `CircuitRunner`). `GateDefinitions` now has core specs
  for `ISWAP`, `CCZ`, and `CSWAP`, so category noise applies to them and these
  names are reserved: a user gate registered under one of them is no longer
  found reliably by name.
  `StabilizerMeasurementAdaptor` and `StabilizerPreparationAdaptor` now require
  exactly one qubit pair instead of ignoring additional pairs.

- pecos-neo `NoiseResponse::SkipGate` now carries `SmallVec<[QubitId; 4]>`:
  operand groups containing a listed qubit are suppressed; list all operands to
  skip a whole command. `should_skip_gate()` is replaced by `skipped_qubits()`,
  which returns the union of skipped qubits across combined responses.

- `Environment::copy_variable` preserves destination widths (narrowing when
  required) and rejects quantum destinations. Whole signed Result/copy_variable
  copies sign-extend to i64 as specified by PHIR, matching assignment. Native
  output for widening a negative source no longer depends on its backing type.
- Bool classical declarations reject sizes greater than 1. Assignment and
  ffcall destinations must be declared; indexed writes outside their declared
  size now error instead of being dropped. Undeclared targets are not created.
- Result reference errors now quote the offending JSON value consistently;
  malformed references are validated before AST decoding. Noninteger unary
  module operands report an input validation error rather than an internal error.

- Native PHIR-JSON measurements no longer create undeclared destination
  registers. Native execution, the Rust interpreter and JSON-to-module conversion
  reject unknown classical destinations and bit indices outside the declared
  size, including a signed register's sign-bit position. Declare measurement
  registers with `cvar_define` and use indices below their declared size.
- Result rejects quantum destinations, unknown classical sources and indexed
  references outside the declared size with named errors. This also prevents
  indexed writes from silently disappearing beyond a destination's width.
- JSON-to-module exports retain register widths: exports above 32 bits use U64,
  and programs without Result export all declared classical registers.

- The native PHIR-JSON engine rejects repeated qubit IDs within one qop,
  incorrect angle counts (including H with angles), and two-qubit argument
  groups that are not pairs. Split sequential qubit uses into separate qops,
  provide the specified angles, and use one two-qubit pair per argument group.
- The Rust-backed Python `PhirJsonEngine` has no Python fallback interpreter;
  its scalar measurement adapter buffers outcomes per native batch. Supply every
  outcome before advancing `process_program()`.
- `phir_json_to_module` errors on unsupported blocks (including qparallel and
  if), machine/meta operations, data directives and classical operations instead
  of silently dropping them. Use the native PHIR-JSON engine for supported PHIR
  programs that need these operations.
  Known limitation ([#1323](https://github.com/PECOS-packages/PECOS/issues/1323)):
  `cvar_export` remains unsupported by this converter. The native engine currently
  ignores it; lowering it to Result would change which registers are returned.
- JSON-to-module conversion rejects CPhase, matching the other PHIR paths;
  lower it to supported gates before emitting PHIR JSON. Lower-level PHIR IR
  CPhase support is unchanged.
- All PHIR execution paths reject empty or mismatched Result argument/return
  arrays. Supply one destination for each source, with at least one pair.

- `phir_to_mlir` returns errors for unsupported operations and terminators instead
  of emitting TODO comments or silently omitting operations. Supported operations
  reject incorrect arity.
- The PHIR processor rejects incorrect operand and result counts, including
  previously ignored extra operands on Measure, Reset, preparations and Dealloc.
  Custom, ControlFlow and Parsing operations retain their lowering-stage skip
  contract and do not consume operands or results.

- Seeded samples change for every engine on the shared Monte Carlo loop. Each shot
  is reseeded from the run seed and its global index before resetting the engine.
- `WorkerSeedRecord.seed` is replaced by `first_shot`, the worker's first global
  shot index. `SeedReport.base_seed` now drives replay; `root_seed` is provenance
  only. Old serialized reports must be regenerated. Shot-seed derivation is stable.

- Removed `DemBuilder::with_measurement_order`,
  `DemSamplerBuilder::with_measurement_order`, `MemBuilder::with_measurement_order`, `DemStabSimBuilder::measurement_order`,
  `MemStabSimBuilder::measurement_order`, `MeasurementNoiseModel::with_measurement_order`,
  `MeasurementNoiseModel::set_measurement_order`, and the public
  `MeasurementNoiseModel::im_to_tc_order` field. Write detector/observable records in
  influence-map order (emission order for circuit-built maps), or reference stamped
  `meas_ids` in metadata. For a foreign record frame, permute sampled outcomes after sampling.

- `DagCircuit::as_dag_mut` has been removed; use the gate APIs to preserve
  circuit bookkeeping.
- The `pecos-hugr` crate and `pecos_quantum::hugr_convert` module have been
  removed, including `SimpleHugr`, `SimpleGate`, `HugrConvertError`,
  `NotSimpleError`, `hugr_to_dag_circuit`, `dag_circuit_to_hugr`,
  `hugr_op_to_gate_type`, `gate_type_to_hugr_op`, and `is_quantum_operation`.
  The `pecos-quantum` and `pecos` feature `hugr`, the `pecos_quantum::Hugr`
  re-export, and the `pecos::quantum` HUGR re-exports have also been removed.
  PECOS Rust crates no longer read HUGR; Python lowers Guppy/HUGR programs to QIS.
- The symbolic circuit executor accepts Clifford-angle rotations, prepares |0>
  for `QAlloc`, and applies preparation noise after reset in the preparation
  basis, with incoming faults cleared by resets.
- `pecos_programs::Hugr` and `Program::Hugr` have been removed. Rust accepts QIS;
  HUGR is lowered to QIS at the Python boundary.
- The unused `pecos_qis::ProgramType` enum has been removed.
- The `pecos-hugr-qis` crate, the `pecos-qis` feature `hugr`, and the `pecos`
  feature `hugr-qis` have been removed.
- `QisEngineBuilder::platform` and `QSystemPlatform` have been removed. Select
  Sol at the Python boundary with `compile_hugr_to_qis(..., platform="sol")`.
- In `pecos-experimental`, `hugr_executor`, `execute_hugr`, and
  `HugrExecutionError` have been renamed to `symbolic_executor`,
  `execute_circuit_symbolic`, and `SymbolicExecutionError`. The executor accepts
  circuits and no longer reads HUGR. CY now has the correct phase, and MX leaves
  the measured qubit in its X-basis eigenstate, including during fault propagation.
- Symbolic execution and noisy history building now take `&DagCircuit` and use
  `DagCircuit::insertion_stable_topological_order` to preserve measurement record
  positions. Gate insertion keys survive removal and node-index reuse,
  and are preserved when cloning a circuit. Pass replacements inherit the
  original key with a replacement index appended; nested replacements extend
  that path again. This preserves their original position relative to other
  gates and keeps metadata history consistent with the same ordering.
  This opt-in traversal costs O(E + D V log V), where D is one plus replacement
  nesting depth (O(E + V log V) for bounded depth); `topological_order` and
  `iter_gates_topo` retain their fast O(V + E) traversal for other consumers.
- `DagCircuit::connect` and `connect_all` return `DagWireError` (re-exported from
  `pecos_quantum` and `pecos::quantum`, along with `DagGateError`) instead of
  `DagWouldCycleError`. Besides cycles, they now reject a missing gate and an
  exact duplicate `(from, to, qubit)` wire; `connect_all` checks every shared
  qubit before adding any wire. Python's `DagCircuit.connect` and `connect_all`
  raise `ValueError` for these.
- `DagCircuit::remove_gate` bridges each qubit wire through the removed gate,
  so its predecessor and successor stay ordered. Code that removed a gate and
  then reconnected its neighbours with `connect` now gets
  `DagWireError::Duplicate`; drop the reconnection.
- Auto-wired insertion (`add_gate_auto_wire` and the gate builders) wires each
  new gate after every gate in its qubits' append frontier. `add_gate` leaves
  the frontier unchanged; `connect` from a frontier gate moves it to the tails
  of the destination's chain; removing a frontier gate puts its predecessors
  back. `.meta()` and `last_added_node` follow auto-wired insertion history,
  survive removal, and are not moved by unwired insertion. Auto-wiring errors
  are returned as `DagGateError::Wiring` instead of being discarded.
- The pecos-phir HUGR functions `compile_hugr_via_phir`,
  `compile_hugr_bytes_via_phir`, `hugr_to_phir_mlir`, and
  `PhirEngineBuilder::from_hugr_bytes` have been removed, along with the
  `pecos_phir::Pipeline`, `pecos_phir::InputFormat`, `pecos_phir::prelude::execute_hugr`,
  and `pecos_phir::prelude::execute_guppy` stubs.
- The `pecos::quantum::read_hugr_envelope` re-export has been removed.
- `CliffordGateable::apply_global_phase` replaces the former
  `ArbitraryRotationGateable::apply_global_phase` hook. This is source-breaking
  for out-of-tree implementors that override or call the hook through the old
  trait. Projective backends with `*_up_to_phase` reads retain the no-op
  default; backends exposing exact amplitudes must implement it.

- Float-to-angle conversion is fallible only: `Angle::from_radians`,
  `from_turns`, `epsilon_from_radians`, `epsilon_from_turns`,
  `abs_diff_eq_radians`, `abs_diff_eq_turns` and `impl From<f64> for Angle` are
  removed in favour of `try_from_radians` / `try_from_turns` (which return
  `NonFiniteAngleError`) and the compile-time `radians!` / `turns!` macros.
  `from_turn_ratio` rejects ratios above one full turn at every width.
- Ordinary ByteMessage batches now use version 8 with an 8-byte gate header
  and a `u32` qubit count. Version 5 batches used a one-byte count and are rejected;
  they must be re-encoded, not patched by changing only the version byte.
- ByteMessage gate payloads encode angles as exact `u64` fractions (introduced
  in version 5); scheduled batches and events retain versions 6 and 7. Older
  versions are rejected with an error naming the expected version. A `Custom`
  gate with non-angle parameters is rejected by `Gate::validate`.
- Every simulator has a fixed qubit count: `StateVectorEngine` no longer grows,
  `StateVectorSimulator::create_with_rng` is removed, and `QuantumEngineBuilder`
  has a required `num_qubits()` accessor. `SimBuilder` and the `MonteCarloEngine`
  convenience constructors return an error when a dynamic classical engine
  reports 0 qubits before execution, and `SimBuilder` rejects a simulation qubit
  count that differs from the quantum builder's. `pecos run` takes `--qubits N`,
  required for QIS programs.
- `MonteCarloEngine::new_with_defaults` / `new_with_depolarizing_noise` and the
  `with_depolarizing_noise` setters of `MonteCarloEngineBuilder` and
  `HybridEngineBuilder` return `Result`. Hybrid and Monte Carlo builder setters
  replace only the component they name; `HybridEngineBuilder` composes a fresh
  `QuantumSystem` at build (`QuantumSystem::into_components` is new).
- `PauliString` stores sorted, identity-free, distinct-qubit entries.
  `with_phase_and_paulis` and `from_decomposed` return `Result`;
  `ParsePauliStringError` is an enum with `DuplicateQubit`;
  `pauli_str(Option<usize>)` / `to_dense_str(Option<usize>)` become `pauli_str()`
  / `to_dense_str()` plus fallible `*_width(n)` forms. Pauli group order,
  element and centralizer queries, generator removal and multiplication,
  `StabilizerCode::distance` / `logical_operators` and controlled-rotation
  lowerings (including `TickHandle::crz`) are fallible.
  `PauliString::to_flat_matrix` returns `Result`, rejecting unsupported widths
  and support outside the width.
- `PauliAnnotation.pauli` is removed (`AnnotationKind::TrackedPauli { pauli }`
  carries a tracked Pauli), and `DemOutputMetadata.pauli` is
  `Option<PauliString>`.
- pecos-neo probability-, weight-, angle- and rate-valued constructors, setters
  and builders return `ValidationResult` and reject out-of-range or NaN values
  instead of clamping them; `clamp_probability` is removed. `OverRotation`
  scales the gate's signed principal rotation; angle-dependent probabilities
  use its signed principal magnitude. A positive `p_meas_crosstalk_local` without
  a neighbour function now returns a build `ValidationError` instead of warning
  and ignoring the setting. At-most-one Pauli rate sums allow only accumulated
  floating-point rounding (`n * f64::EPSILON` for `n` terms), replacing the
  previous `1e-9` tolerance; individual rates remain strictly validated.
- pecos-engines depolarizing and biased-depolarizing probability errors name the
  invalid parameter and its value, including uniform probabilities.
- Foreign C API: all `pecos_circuit_*` gate appenders
  return `int32_t` (`0` on success, `-1` on invalid input).
- `try_asin` / `try_acos` return `InverseTrigError`, distinguishing non-finite
  input from finite values outside [-1, 1]. Parsing integer multiples of pi
  wraps exactly, including multiples greater than a full turn.
- QuiZX export uses a 2^61 half-turn grid to keep simplifier arithmetic in range.
  Fractions divisible by four are exact; others round by at most two ticks,
  with ties away from zero on the signed principal representative.

### Rust bug fixes

- `GensGeneric::refactor` gives the new generator the full product phase,
  including the ZX = -XZ reordering term. `GensGeneric` now records its
  `PauliConvention` (new; set with `GensGeneric::with_convention`, read with
  `convention()`; `new` and `from_parts` build the `SparseStab` convention), so
  `generator`, `generators`, `compute_product_sign`, `find_pauli_sign` and
  `refactor` return correct phases for `SparseStabY` tableaus as well as
  `SparseStab`; they previously applied the `SparseStab` rule to `SparseStabY`'s
  Y entries. `compute_product_sign` multiplies in forward iteration order, which
  changes results only for anticommuting index sets, never for stabilizer
  products. `pecos-zx`'s `gens_to_pauli_strings` now converts stored XZ pairs to
  Y, so generators whose Y count is 2 or 3 mod 4 no longer get the wrong sign.

- pecos-neo decompositions apply to every operand group of a batched gate. This
  covers registered decompositions in `CircuitRunner`, `CircuitResolver`
  (including the built-in SWAP and iSWAP decompositions), and the CCX
  rotation-executor path, which previously acted on the first group only.
  `DecompOp` keeps every qubit index, so a two-qubit operation whose second
  index is 0, such as the `CX(1, 0)` step of the SWAP and iSWAP decompositions,
  no longer loses its second qubit. A self-referential decomposition in
  `CircuitRunner::execute_gate` now stops at the decomposition depth limit
  instead of overflowing the stack.

- pecos-neo gate suppression applies per operand group in batched commands,
  including adapted circuits and importance sampling. `LeakageChannel` injects
  partner Pauli noise only within pairs containing exactly one leaked qubit.

- Gate commands with more than 255 qubits no longer panic. PHIR-JSON broadcasts
  use one command per operation, retaining individual preparation/measurement
  commands. The C API no longer rejects more than 255 operands or 127 pairs,
  and the Selene adapter no longer rejects crosstalk payloads above 255 qubits.

- Native PHIR-JSON loading, the Rust interpreter, shared input validation and
  JSON-to-module conversion use the same declaration-size decoder. Negative,
  string, fractional, boolean and JSON null sizes produce a named input error.
  Only an absent size field means omitted: classical sizes are inferred and
  quantum sizes remain required.
  Existing zero-size and register-width checks are unchanged.
- The public `ResultReferenceError` implements `std::error::Error`.

- Omitted-size bool declarations infer one bit in the native PHIR-JSON engine,
  Rust interpreter and JSON-to-module converter. Shared input validation uses
  the same size inference. Malformed Result references are `PecosError::Input`
  (with the standard `Input error:` display prefix), preserving Python's
  wrong-type/bad-value distinction. Converter Result diagnostics use JSON quoting
  for register names; assignment and measurement diagnostics name their operation.

- The PHIR processor stores U8/U16 integer results and evaluates their shifts
  and bitwise operations. JSON-to-module measurements and Result narrowing now
  work for every supported classical type, including u8/u16 and bool.
- JSON-to-module conversion supports the spec's indexed Result sources and
  destinations. Native execution and the Rust interpreter share Result copying
  and validation, preserving bit indices, source order and destination widths.
  Whole signed copies sign-extend to i64 before destination-width masking,
  as required by the PHIR spec; native, converter and Python paths agree.
- The converter uses one register metadata store for type and declared size;
  signed measurement bounds no longer include the extra sign bit.

- JSON-to-module conversion splits multi-entry Results into individual named
  exports, preserving copy order, register widths and values captured before
  later measurements. Repeated bit writes replace earlier bits, including zero.
  Native Result processing continues to subsequent operations instead of emitting
  an empty batch that could signal premature completion.
- Quantum register resolution precedes signature checks on all PHIR paths, so
  inputs with both an invalid index and invalid angle count report the same error.

- Native PHIR-JSON, the Rust classical interpreter, and JSON-to-module conversion
  share validation and actionable errors for malformed two-qubit argument groups
  (including RXYXY2Q) and repeated qubit IDs. RXYXY2Q gate validation now runs at
  execution/conversion, like other gates, rather than during AST deserialization.
- JSON-to-module Result conversion rejects entries that are neither register
  names nor `[name, bit]` references instead of silently dropping them, and
  requires args/returns arrays.
  Unsupported block, machine and meta
  operation names are printed without JSON quotes.

- The native PHIR-JSON engine and JSON-to-module converter now support every
  quantum gate and alias in PHIR v0.1, including CZ, RZZ/ZZPhase, CY, SWAP,
  RX/RY, RXX/RYY, SY/SYdg, SZ/SZdg, F/Fdg, T/Tdg and identity. Broadcasts
  preserve all targets and pairs, including across byte-message payload limits.
  Quantum operations reject repeated qubit IDs and incorrect angle counts.

- PHIR-JSON conversion splits broadcast gates, preparations and measurements into
  instructions of canonical arity, preserving angles, pair order and classical
  measurement destinations. RZ and preparation conversion are now supported.

- GPU simulators reject out-of-range qubit indices before narrowing, packing, or GPU work,
  including fused gates, compiled circuits, measurements, and Pauli queries.
  `CircuitExecutor` checks operands before applying any gates only for simulators with
  a fixed capacity; Pauli trackers grow to accommodate operands.
  `GpuNoisySampler::sample` returns `Err` for invalid operands.
  `GpuStab` and `GpuStabMulti` automatically flush their gate queues at 262144 and
  65536 gates, respectively, instead of panicking or dropping gates.
  `GpuStabMulti` executes queued measurements before a gate capacity flush,
  preserving their position in the circuit.
  `GpuStab` preserves each batch-mode dispatch's upload instead of executing the
  last upload repeatedly, and `begin_batch` preserves accumulated work.
  Compiled circuits execute after previously queued gates, and reset discards
  pending fused gates so they cannot affect the new state. Deferred measurement
  queues support more than 32768 results. Gate dispatch memory stays bounded by
  limiting recorded passes and dispatches, including in batch mode with parallel
  execution. Parallel gate partitions serialize S/Sdg phase updates so disjoint
  phase gates cannot race on shared stabilizer signs.

- Gates appended to a `DagCircuit` after `remove_gate`, or after converting from
  a `TickCircuit`, could be placed before existing gates on the same qubit.
  After a removal an append could also panic, or wire from an unrelated gate
  that reused the freed slot. Removing a gate also dropped the order between its
  neighbours.
- `DagCircuit::wires` reported the same qubit for every parallel wire between
  two gates.
- `CancelInverses`, `MergeAdjacentRotations`, and `PeepholeOptimize` no longer
  rewrite across a manual bypass wire. `SimplifyRotations` rewires every wire of
  a gate it splits into per-qubit gates, and does not split a gate that has
  manual wires labeled outside its qubits.
- The surface-code `DagCircuitRenderer` added SX, SXdg, T, and Tdg without
  wires, so they could be ordered out of program order. Python `DagCircuit` now
  has `sx` and `sxdg` builders.
- Dense rotation-family matrices now use the signed `(-pi, pi]` angle
  representative and agree exactly with the simulators. This changes
  `ToMatrix` output by a global `-1` for stored negative rotation angles,
  negative `theta` in `RXY1Q` and `U3`, composites containing those rotations,
  and the named `SXXdg`, `SYYdg`, and `SZZdg` gates.
- The `CliffordGateable` default decompositions now deliver their residual
  global phases through `apply_global_phase`. Exact-amplitude backends that
  inherit these defaults therefore change state by the required global phase;
  projective backends continue to use the no-op hook.
- `StateVecSoA::g` and `gdg` were the only two-qubit kernels missing the
  `flush_two_qubit` prologue, so they read stale amplitudes whenever a
  single-qubit gate was still queued. Because gate fusion is enabled by
  default, this produced wrong states on the common path.
- `Angle::to_radians_signed`, `to_turns_signed`, and
  `to_half_turns_signed` now choose the principal-value sign from the stored
  fraction instead of a rounded floating-point value. Exactly `HALF_TURN`
  remains positive and maps to `+pi`, `+0.5`, and `+1.0`, respectively; stored
  fractions strictly above it map to the negative representative.

- Angle conversion from floats is exact (correctly rounded) for every width and
  both signs; negative inputs were less precise than positive ones (#1304).
  Internal QASM, PHIR and scheduled-transport pipelines no longer round-trip
  angles through `f64`.
- NaN or infinite angles at QASM, PHIR-JSON, textual IR, QIS, scheduled-noise
  and Selene ingress return errors instead of panicking (#1296).
- pecos-neo idle-noise configurations whose rate could overflow over an idle
  duration are rejected (#1298), and out-of-range probabilities raise instead of
  being clamped (#1299).
- Builders seeded from an existing `HybridEngine` kept only its classical engine,
  replacing the quantum engine with a state vector and dropping the noise model.

### Python batch decoding

The legacy batch-decode entry points have been removed in favor of the unified
`SampleBatch.decode(...)` and `DemSampler.decode(...)` APIs:

- `SampleBatch.decode_count(dem, decoder)` becomes `SampleBatch.decode(dem, decoder).num_errors`.
- `SampleBatch.decode_each(dem, decoder)` becomes
  `SampleBatch.decode(dem, decoder, predictions=True).predictions`.
- `SampleBatch.decode_count_parallel(dem, decoder, num_workers=N)` becomes
  `SampleBatch.decode(dem, decoder, workers=N).num_errors`.
- `SampleBatch.decode_count_batch(dem)` becomes
  `SampleBatch.decode(dem, pymatching(correlated=False)).num_errors`.
- `SampleBatch.decode_stats(dem, decoder)` becomes
  `SampleBatch.decode(dem, decoder, timing=True)`; read counts from the result and timing from `.stats`.
- `SampleBatch.decode_stats_parallel(dem, decoder, num_workers=N)` becomes
  `SampleBatch.decode(dem, decoder, workers=N, timing=True)`.
- `DemSampler.sample_decode_count(dem, shots, decoder, seed=seed)` becomes
  `DemSampler.decode(dem, shots, decoder, seed=seed).num_errors`.
- `DemSampler.sample_decode_count_parallel(dem, shots, decoder, seed=seed, num_workers=N)` becomes
  `DemSampler.decode(dem, shots, decoder, seed=seed, workers=N).num_errors`.

`DemSampler.decode` uses a new canonical sampling ABI. A fixed seed therefore
produces a deliberately different shot stream from the removed sampling
methods, so seeded results are not comparable across this change. In return,
the new stream is reproducible independently of worker count.

The legacy `"pymatching"` type string continues to mean correlated matching.
The typed `pymatching(correlated=...)` factory requires callers to choose the
correlation mode explicitly.
