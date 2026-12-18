# pecos-core

Core types and utilities for PECOS.

## Purpose

Provides fundamental types used across the PECOS ecosystem.

## Key Types

- `QubitId` - Qubit identifier
- `Gate` - Gate representation
- `Pauli`, `PauliString` - Pauli operators
- `Bit`, `BitSet`, `BitVec` - Bit manipulation
- `Angle` - Angle representations
- `Phase`, `Sign` - Phase utilities

This is an internal crate. Most users should use the `pecos` meta-crate.

## Verifying Pauli phases

Run `just verus` from the repository root with the Verus release and Rust toolchain
pinned in [the Verus workflow](../../.github/workflows/verus.yml). Both drivers
import production Rust and require the full phase contract at the call site.
Neither proof tool is required for normal builds.

### Basis action

The driver in
[`verification/basis_action.rs`](verification/basis_action.rs) imports the same
word loops that Vec and SmallVec use. It checks indexing, arithmetic and the
phase against the single-qubit action table for arbitrary slice lengths.

Run `just kani --harness basis_action` to check the returned state and phase
through the public Rust API for u128 and Vec inputs up to two words per plane.
The ordinary bitmask tests also exercise larger inputs and SmallVec storage.

### Ordered multiplication

With Y = iXZ, the product of two labels has XOR planes and a phase of
`i^e`. XY, YZ and ZX contribute one quarter turn each. XZ, YX and ZY
contribute three each. All other site products contribute zero.

[`verification/product_phase.rs`](verification/product_phase.rs) checks this
table against applying the right factor first. It proves the exact sum for
the 128-bit kernel and the phase modulo four for the shared Vec and SmallVec
slice loop, including zero padding, skipped identity words and unequal lengths.
Allocation and the construction of the returned label are outside that proof.

Run `just kani --harness phase_masks_match_product_table` to check both
outputs of the public u128 product and the 64-bit word adapter. The broader
`just kani --harness pauli_bitmask` suite includes independent eight-qubit
arithmetic checks and the Vec phase adapter with up to two words per plane.
