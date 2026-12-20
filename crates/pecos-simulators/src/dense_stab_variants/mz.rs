// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0

#[cfg(verus_keep_ghost)]
use super::*;

/// Return the paired stabilizer sign only for a single selected generator.
/// A singleton suffices only after the caller has ruled out random outcomes.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires selected@.len() == minus@.len(),
    ensures result == single(selected@, minus@)
))]
pub(super) fn single_sign(selected: &[u64], minus: &[u64]) -> Option<bool> {
    let mut sign = None;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant w <= selected.len(), selected@.len() == minus@.len(),
            weight(selected@, w as int) <= 1,
            sign.is_some() == (weight(selected@, w as int) == 1),
            sign == Some(true) <==> negative(selected@, minus@, w as int),
    ))]
    for w in 0..selected.len() {
        let bits = selected[w];
        #[cfg(verus_keep_ghost)]
        proof! { nonempty(bits, minus[w as int]); }
        if bits != 0 {
            if sign.is_some() || bits.count_ones() != 1 {
                #[cfg(verus_keep_ghost)]
                proof! { monotone(selected@, w + 1, selected@.len() as int); }
                return None;
            }
            sign = Some(bits & minus[w] != 0);
        }
    }
    sign
}
