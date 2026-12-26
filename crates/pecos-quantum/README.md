# pecos-quantum

Quantum circuit representation data structures.

## Purpose

Provides quantum circuit representation data structures for PECOS, including DAG-based and tick-based circuit representations.

## Key Types

- `DagCircuit` - Quantum circuit as a directed acyclic graph
- `TickCircuit` - Quantum circuit as sequences of parallel time slices
- `Circuit`, `CircuitMut` - Circuit traits
- `Gate`, `GateType` - Gate representations

## Packed binary matrices

`F2Matrix::mul` and `F2Matrix::transpose` use [packed kernels](src/pauli_sequence/packed.rs).
Run `just verus` from the repository root to check their [proofs](verification/packed.rs).
Each input row must contain exactly enough 64-bit words for its declared
width. The kernels ignore unused high bits and clear them in the output.
Transpose reads each input word once in tiles of up to 64 rows and 64
columns. It masks off padding before visiting the set bits of a word.
Multiplication combines pairwise word products (bitwise AND) with XOR,
then counts set bits once per dot product to obtain its parity. Empty
products return the zero matrix with the requested dimensions. The
transpose supplies zero padding for the right operand of each dot
product. A 1×1 right operand with clear padding is already its
own transpose, so multiplication can borrow it directly.

`F2Matrix::first_odd_overlap` checks whether every row of one matrix is
orthogonal to every row of a second matrix of the same width. It stops
at the first odd dot product in row-major order and returns the two row
indices. CSS checks use this to report the first offending X/Z pair
without building a transpose or product matrix.

The proofs cover the kernels for compatible dimensions. Rust tests exercise
the public methods, including the panic on incompatible dimensions.

### Benchmarking

Run the [benchmark](examples/packed_matrix_bench.rs) from the repository root.
Use the same nonzero seed and build profile for both revisions. To compare
with a revision that predates the example, copy the example into the same
path in a separate checkout of that revision.

```sh
cargo run --locked --release -p pecos-quantum --example packed_matrix_bench -- 42
RUSTFLAGS="-Ctarget-cpu=native" cargo run --locked --profile native -p pecos-quantum --example packed_matrix_bench -- 42
```

The CSV reports median nanoseconds per call across seven timed batches,
rounded to three decimal places after dividing by the batch size.
Input construction and warmup are excluded. Each call includes output
allocation and destruction. Multiplication includes the cost of transposing
the right operand when needed.
A shape of `m×n×p` multiplies an `m×n` matrix by an `n×p` matrix. Dense and
sparse inputs use bit probabilities of 1/2 and 1/64, respectively. The
`ones` cases exercise transposes with every bit set. The `bits-xy` cases
multiply the one-bit values `x` and `y` in 1×1 matrices. The `empty` cases
measure operations with a zero dimension. Dense products with two or three
output columns exercise long dot products. Compare individual shapes as
well as any averages.

## Usage

```rust
use pecos_quantum::{DagCircuit, Gate, QubitId};

let mut circuit = DagCircuit::new();
let h = circuit.add_gate(Gate::h(&[0]));
let cx = circuit.add_gate(Gate::cx(&[(0, 1)]));
circuit.connect(h, cx, QubitId::from(0)).unwrap();
```

### Gate validation

`Gate` constructors check native angle arity, and DAG insertion and mutation
validate gate payloads. `Gate` fields remain public: these checks do not make
malformed states unrepresentable. Full encapsulation of both the gate type and
angles is separate work.

## Binary row reduction and right kernels

`F2Matrix::row_reduce()` and `F2Matrix::kernel()` share a
[packed GF(2) reducer](src/pauli_sequence/elimination.rs). To compute the
right kernel of A, reduce `[Aᵀ | I]` once. Rows with pivots in the right
block have a zero left block. Their right halves form a basis in increasing
pivot order. For a matrix with zero rows and n columns this gives the n
rows of the identity. A matrix with zero columns has an empty basis.

Run `just verus` from the repository root to check the
[proof](verification/elimination.rs). It covers the production reducer and
kernel extraction for rows of exactly `ceil(width / 64)` words and an
augmented width that fits in `usize`. It also proves that if unused bits
are initially zero, row reduction keeps them zero. This matters because
`is_zero_row()` and equality compare entire words.

The basis contract identifies a unit pivot column for each output vector
and proves that a vector solves `A v = 0` exactly when its pivot coordinates
reconstruct it from the basis.
Run `cargo test --locked -p pecos-quantum --test f2_kernel` to exercise the
public methods independently.

## Affine systems over GF(2)

`F2Matrix::solve_augmented()` consumes a matrix `[A | b]` with one
right-hand-side column. A pivot in that column means the equations are
inconsistent and the method returns `None`. Otherwise it returns a dense
point and a packed direction matrix. XOR any subset of direction rows
into the point to obtain a solution. Every solution arises exactly once.

The [solver](src/pauli_sequence/affine.rs) uses one reduction. The point
sets all free variables to zero. Each direction ends at its free column,
and these columns increase from row to row. This convention can give a
different basis from `kernel()`. A unique solution has zero directions
and the matrix retains its variable width.

The solver reduces its input in place and allocates the entire solution
basis. For `n` variables and `f` free variables, the point takes `n` bytes
and the direction rows contain `f * ceil(n / 64)` words of 64 bits, plus
row storage overhead. With no equations, all variables are free and the
direction matrix is the full `n × n` identity.

The [proof](verification/affine_spec.rs) checks the dense point, the packed
directions including zero padding, and the full solution set under the same
packed shape assumptions as the reducer. Run `just verus` for the proof and
`cargo test --locked -p pecos-quantum --test f2_affine` for the public API.

## Circuit diagrams

Both circuit types provide `to_svg()`, `to_tikz()`, `to_dot()`, `to_ascii()`, and
`to_unicode()`. They return strings and require no Python, notebook, plotting
library, or external renderer. Save SVG directly with `std::fs::write`; TikZ
and DOT exports are source for use in external tools.

Use `DiagramStyle` and `render_with` for styling:

```rust
use pecos_quantum::{AngleUnit, DiagramStyle, TickCircuit};

let mut circuit = TickCircuit::new();
circuit.tick().h(&[0]);
circuit.tick().cx(&[(0, 1)]);
let style = DiagramStyle::builder()
    .color(false)
    .angle_unit(AngleUnit::Turns)
    .build();
let svg = circuit.render_with(&style).svg();
let tikz = circuit.render_with(&style).tikz();
```

For source-aware inspection, `circuit.inspect(&style)` returns an owned SVG and
records for its stored gate batches or DAG nodes. `inspection.to_html()` exports
a standalone interactive inspector with batch highlighting, keyboard selection,
and operation details. It works offline, with all assets embedded. The same
Rust viewer supports Python notebook embedding. IDs are scoped to the unchanged
source circuit; a stored batch can contain several gate instances.

Run the standalone export example with an output directory:

```sh
cargo run -p pecos-quantum --example circuit_exports -- /tmp/pecos-diagrams
```

Its `circuit-inspector.html` demonstrates interactive operation inspection.

The [inspector regression suite](tests/inspector/README.md) tests freshly exported
HTML for selection, search, trace linking, and viewport navigation. Its DOM and
modeled geometry checks run in CI; browser visual checks remain separate.

For annotated examples covering controls, interactions, measurement identities,
leakage-aware readout, ranges, and angle formatting, generate the visual gallery:

```sh
cargo run -p pecos-quantum --example circuit_gallery -- /tmp/pecos-gallery
```

Open its `index.html` locally to inspect SVGs and follow links to TikZ, DOT, and
text exports. The combined `gallery.tex` can also be compiled with LaTeX and the
TikZ, `geometry`, and `graphicx` packages. Both examples replace their named
outputs when rerun.

`TickCircuit` diagrams use explicit ticks; `DagCircuit` diagrams use dependency
layers. Neither axis represents physical time. DOT output renders the wire
diagram rather than exporting the original DAG's complete edge structure.

### Atomic tick insertion and lookup

`Tick::try_add_gates` checks the complete request, including overlaps between its
batches, before inserting any gate. It preserves command boundaries and returns
indices for attaching per-command metadata. Single-batch typed broadcasts use
`try_add_gate`, which likewise validates the entire batch before mutation.

`Tick::gate_on_qubit` uses a maintained per-qubit index to locate an occupying
batch in O(log n) time. Insertions, replacements, splitting, coalescing and
removals maintain that index; callers can read the returned batch and its
attributes without cloning the tick. These operations support Python's prepared
requests: only free batches are committed after native fields and decoded views
have established that every overlap is an identical application.

Single removal deletes the removed qubits and scans the index to decrement shifted
batch indices when removing before the last batch. Removing the last batch does
not scan the remaining index, including when a merge has already reassigned its
qubits to a surviving batch. Bulk removal (including discard and optimization
passes) compacts commands and attributes together and remaps the qubit index once.

Custom gate signatures are checked without mutation before insertion and are
registered only when the gate is accepted, in both typed and Python builders.
