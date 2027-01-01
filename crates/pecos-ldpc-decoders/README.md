# pecos-ldpc-decoders

LDPC decoder implementations for PECOS.

## Purpose

Provides LDPC (Low-Density Parity-Check) based decoders including belief propagation and related algorithms.

## Available Decoders

- `BpOsdDecoder` - Belief Propagation with Ordered Statistics Decoding
- `BpLsdDecoder` - Belief Propagation with Localised Statistics Decoding
- `SoftInfoBpDecoder` - Soft Information BP decoder
- `FlipDecoder` - Bit-flipping decoder
- `UnionFindDecoder` - Union-Find decoder
- `BeliefFindDecoder` - BP + Union-Find hybrid
- `MbpDecoder` - MBP decoder for quantum codes

## LDPC 3 CPU decoders

Enable the Cargo feature `ldpc-v3` on a 64-bit target with CMake 3.18+ and
a C++20 compiler. The build downloads the pinned 3.0.0 source archive and
compiles the upstream CPU kernels with SIMD dispatch and without OpenMP.
The original builders still use the pinned v2 implementation. This preserves
their schedules, precision, repair decisions, statistics and decoders that
[upstream removed](https://github.com/qec-codes/ldpc/blob/v3.0.0/docs/from_v2.md).

```rust
use pecos_ldpc_decoders::{SparseMatrix, v3};

let checks = SparseMatrix::from_coo(2, 3, vec![0, 0, 1, 1], vec![0, 1, 1, 2]).unwrap();
let mut decoder = v3::Decoder::uniform(&checks, 0.05, v3::Config::default()).unwrap();
let shot = decoder.decode_syndrome(&[1, 0]).unwrap();
assert_eq!(shot.decoding, [1, 0, 0]);
assert!(shot.converged);
```

The default is Vibe on the whole matrix. Set `Config::algorithm` to
`Algorithm::Bp`, `Algorithm::BpLsd` or `Algorithm::BpOsd` for a single BP
path. For per-column probabilities use `Decoder::new(&checks, &priors, config)`.
Pass a vector of syndrome rows to `decode_batch` for correction rows in order.
Use `decode_syndrome` when you need the iteration count, BP success
(`bp_converged`) or final syndrome satisfaction (`converged`).

## Acknowledgements

This crate wraps [ldpc](https://github.com/qec-codes/ldpc), a high-performance LDPC decoder library developed by Joschka Roffe and collaborators.

**Paper:**
- Roffe, J., White, D. R., Burton, S., & Campbell, E. T. (2020). "Decoding Across the Quantum LDPC Code Landscape." Physical Review Research, 2(4), 043423. [arXiv:2005.07016](https://arxiv.org/abs/2005.07016)
