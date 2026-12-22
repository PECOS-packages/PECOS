# benchmarks

`benchmarks` is an **internal crate** to provide benchmarking of Rust code.

This is not intended for external use.

## Running Benchmarks

For best performance, use the pecos CLI which enables native CPU optimizations (AVX2, etc.):

```bash
# Run all benchmarks
pecos rust bench

# Run specific benchmarks
pecos rust bench "SoA Comparison"
pecos rust bench "DOD"
```

Alternatively, run manually with:

```bash
RUSTFLAGS="-C target-cpu=native" cargo bench -p benchmarks
```

## Rotated surface-code memory

The CPU stabilizer, W versus Y, and optional Rust versus C++ comparisons
use the same rotated surface-code X memory circuit at distances 5, 11 and
17. The `rotated_x_d{distance}_r{rounds}` case names distinguish these
measurements from the earlier synthetic timings.

```bash
# Check valid and deliberately modified schedules
cargo test --locked -p benchmarks --test rotated_schedule

# Exercise the circuits and their untimed checks once
cargo test --locked -p benchmarks --bench benchmarks -- 'rotated_x_d' --test

# Time the column-only dense simulator at distance 11 over ten rounds
cargo bench --locked -p benchmarks --bench benchmarks -- 'CPU Stabilizer Comparison/DenseStabColOnly/rotated_x_d11_r10'

# Include the optional C++ comparison
cargo test --locked -p benchmarks --features cppsparsestab --bench benchmarks -- 'rotated_x_d' --test
```

Each iteration times one `CircuitExecutor::run`, including its qubit
capacity checks and gate validation, preparation, ancilla reinitialization,
both check types and final data readout. Circuit construction, simulator
allocation, schedule checks and the clean and fault-injection shots described
below happen outside timing.
Throughput counts individual gates in the scheduled circuit, including
preparations and measurements. A CX pair counts once. For example, the
distance-11 ten-round circuit contains 7,042 operations.

During setup, the benchmark checks that the circuit prepares every data
qubit in the X basis once at the start and each ancilla in its own basis
before every round's CX gates. Each round's directed CX pairs must match
the X and Z parity-check matrices, even for a single round. The circuit
must read the Z ancillas, then the X ancillas each round, and finally all
data qubits in the X basis. Each selected backend runs a clean shot. All
detectors, including those that use the final readout, and the logical X
observable must have even parity.

A separate shot inserts Z on the first data qubit before the first CX. The
X checks must match the affected rows of the parity-check matrix. For
multiple rounds, another shot inserts X after round one. Later Z checks
must match the first round with exactly the affected rows flipped. Each
shot supplies its own first-round Z outcomes because those outcomes are random.

## Historical synthetic workloads

The groups labeled `Synthetic` retain the older H, CX and MZ sequence for
simulator, noise and sampler comparisons. Here `d` controls the register
size. Ancillas carry over between rounds and the circuit does not extract
both types of surface-code checks. Use `rotated_x_d` for memory results.
Simulation throughput counts the actual input gate sequence, including
the initial H gates. The original d=11 ten-round sequence has 5,791
operations. Sampling throughput counts measurement results across shots.
The `Synthetic - Sampling APIs` group compares raw and wrapped results
and different random number generators. Both result formats use SIMD.

Run `cargo test --locked -p benchmarks --lib synthetic` to check register
sizes, connectivity, gate counts, measurement history and sampling.

## Fault Catalog Benchmarks

The fault-catalog suite covers rotated surface-code memory circuits at
distances 3, 5, 7, 9, and 11. It measures structural catalog construction,
noise re-parameterization, raw-mechanism materialization, and noise-sweep
strategies.

```bash
# Full fault-catalog suite
just bench native "" "fault_catalog/"

# Structural construction only
just bench native "" "fault_catalog/from_circuit"

# Compare direct rebuild, cloned parameterization, and mutable with_noise sweeps
just bench native "" "fault_catalog/noise_sweep"
```

For parameter sweeps that do not need to keep independent catalog snapshots,
prefer building one structural catalog and calling `with_noise()` for each
noise point. Use `parameterized()` when the code needs independent catalogs
alive at the same time.
