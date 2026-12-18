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

## Verifying Pauli basis action

Run `just verus` from the repository root with the Verus release and Rust toolchain
pinned in [the Verus workflow](../../.github/workflows/verus.yml). The driver in
[`verification/basis_action.rs`](verification/basis_action.rs) imports the same
word loops that Vec and SmallVec use. It checks indexing, arithmetic and the
phase against the single-qubit action table for arbitrary slice lengths.
The driver also calls the kernel and requires the full phase result. Removing
the kernel's contract or weakening it to a range check makes this call fail
verification.

Run `just kani --harness basis_action` to check the returned state and phase
through the public Rust API for u128 and Vec inputs up to two words per plane.
The ordinary bitmask tests also exercise larger inputs and SmallVec storage.
Neither proof tool is required for normal builds.
