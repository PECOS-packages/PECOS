// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// Overflow-safe ceil(bits / 64). Verus lacks a contract for usize::div_ceil.
#[cfg_attr(verus_keep_ghost, verus_spec(count =>
    ensures count == (bits + 63) / 64,
))]
pub(super) fn word_count(bits: usize) -> usize {
    if bits == 0 { 0 } else { (bits - 1) / 64 + 1 }
}
