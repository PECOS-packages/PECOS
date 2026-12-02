# PECOS Trellis Decoder

Trellis dynamic-programming engine for logical coset-mass decoding.
The `bp_trellis` module provides PECOS's BP-guided preset.

## PECOS BP Trellis Decoder

PECOS's degeneracy-aware BP-guided trellis decoder is an approximate logical
maximum-likelihood decoder that is exact in the unpruned limit. Its optimality
is relative to the supplied detector error model, not the underlying physics,
and pruned results have no certified bound on discarded posterior mass. Belief
propagation guides only which states pruning retains; it does not change branch
probabilities or mass arithmetic. This is not a wrap or port of an external
project.

**Experimental** (`exp/`): the defaults and optional no-path escalation ladder
remain provisional pending broader validation. The `bp_trellis` module holds
PECOS's configuration and decoder facade on the engine in this crate.

The optional `pecos-rslib-exp` package provides `pecos_rslib_exp.bp_trellis(...)`
for `SampleBatch.decode` and `DemSampler.decode`, including parallel Rust workers.
Both ladder forms and all native configuration options are exposed. Standard `pecos-rslib` and
`pecos-decoders` do not depend on this crate. The direct
`pecos_rslib_exp.BpTrellisDecoder` API additionally returns detailed per-shot
confidence and retry telemetry.

Rust callers use `BpTrellisConfig::escalation: Vec<EscalationRung>` with one model
and `decode_outcome` / `decode_batch_outcomes` for explicit outcomes; `decode`,
`decode_batch`, and `ObservableDecoder` stay strict. See the
[BP-Trellis user guide](../../docs/user-guide/decoders.md#rust-backed-bp-trellis-batch-decoding)
for Python ladder forms, no-path reporting, and telemetry.

## Exact runtime fast paths

The float binary kernel emits paired branches together, merges equal keys as
they are emitted through a reusable hash table, and groups suffix scoring
without reassociating its floating-point additions. A key receives at most two
branches per column and their two-term mass fold is commutative; with
`incremental_score`, the merged state keeps the carried score of the branch
whose parent key is smaller, and of the untoggled branch when both share a
parent. Results therefore do not depend on the order in which states are
stored. The N-ary and integer kernels
merge through compact sort records whose keys include the arrival index,
preserving full detector/logical key order and the order in which equal-key
masses fold.
Scratch records and prefix plans trade additional retained memory for less
per-column work. Unsupported key shapes use the general comparison path. Fixed-lag streams
cache scoring-prefix ends for their configured schedule; delayed advances use
the original prefix discovery whenever the cached range does not match.

These paths are shared by native Frontier and the bare-WASM adapter. Decoder
settings, scheduling defaults, and public result semantics are unchanged.
Native timings do not establish the speed of another compiler or WASM runtime.

Unit tests compare the fast paths with scalar references, including exact mass
and score bits. Exactness covers the validated models the decoder accepts:
probabilities are never NaN, and Rust does not specify which NaN payload an
operation returns. To enable the expensive comparisons throughout integration
workloads as well:

```console
cargo test -p pecos-trellis -p pecos-frontier -p pecos-frontier-wasm --features pecos-trellis/runtime-checks
```

`pecos rust test` runs this command in CI. `runtime-checks` is disabled by
default. It is a validation feature and should not be enabled in production or
used for latency measurements.
