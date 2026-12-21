// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0

/// Scan four words per comparison while retaining an early exit for random
/// measurements. The last group can be incomplete.
#[inline]
pub(super) fn has_x(words: &[u64]) -> bool {
    let (groups, tail) = words.as_chunks::<4>();
    tail.iter().any(|&word| word != 0) || groups.iter().any(|group| *group != [0; 4])
}
