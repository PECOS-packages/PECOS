// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

#[cfg(not(verus_keep_ghost))]
use super::collapse;
#[cfg(verus_keep_ghost)]
use super::*;

#[cfg_attr(verus_keep_ghost, verus_spec(ensures zero(final(x)@), final(x).len() == old(x).len()))]
fn clear(x: &mut [u64]) {
    collapse::clear_row(x, 0, x.len());
}

// Row and column views of the identity have identical packed layouts.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires w == width(n as int), i < n, identity(old(x)@, n as int, i as int),
    ensures identity(final(x)@, n as int, i + 1)
))]
fn set_diagonal(x: &mut [u64], n: usize, w: usize, i: usize) {
    debug_assert!(i < n);
    #[cfg(verus_keep_ghost)]
    proof! { layout(n, w, i, x.len()); }
    x[i * w + i / 64] = 1u64 << (i % 64);
    #[cfg(verus_keep_ghost)]
    proof! { diagonal(old(x)@, x@, n as int, i as int); }
}

/// Initialize both generator sets, even when resetting a dirty tableau.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        w == width(n as int),
        old(sx).len() == old(sz).len() == old(dx).len() == old(dz).len() == n * w,
        old(rx).len() == old(rz).len() == old(tx).len() == old(tz).len() == n * w,
        old(sm).len() == old(si).len() == old(dm).len() == old(di).len() == w,
    ensures initial(state(n as int,
        planes_of(final(sx)@, final(sz)@, final(sm)@, final(si)@),
        planes_of(final(dx)@, final(dz)@, final(dm)@, final(di)@)),
        rows(final(rx)@, final(rz)@), rows(final(tx)@, final(tz)@))
))]
pub(super) fn initialize(
    n: usize,
    w: usize,
    rx: &mut [u64],
    rz: &mut [u64],
    sx: &mut [u64],
    sz: &mut [u64],
    sm: &mut [u64],
    si: &mut [u64],
    tx: &mut [u64],
    tz: &mut [u64],
    dx: &mut [u64],
    dz: &mut [u64],
    dm: &mut [u64],
    di: &mut [u64],
) {
    clear(rx);
    clear(rz);
    clear(sx);
    clear(sz);
    clear(sm);
    clear(si);
    clear(tx);
    clear(tz);
    clear(dx);
    clear(dz);
    clear(dm);
    clear(di);
    #[cfg(verus_keep_ghost)]
    proof! {
        start(rx@, n as int);
        start(sx@, n as int);
        start(tz@, n as int);
        start(dz@, n as int);
        start(rz@, n as int);
        start(sz@, n as int);
        start(tx@, n as int);
        start(dx@, n as int);
    }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            i <= n, w == width(n as int),
            identity(rz@, n as int, i as int), identity(sz@, n as int, i as int),
            identity(tx@, n as int, i as int), identity(dx@, n as int, i as int)
    ))]
    for i in 0..n {
        set_diagonal(rz, n, w, i);
        set_diagonal(sz, n, w, i);
        set_diagonal(tx, n, w, i);
        set_diagonal(dx, n, w, i);
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        establish(state(n as int, planes_of(sx@, sz@, sm@, si@), planes_of(dx@, dz@, dm@, di@)),
            rows(rx@, rz@), rows(tx@, tz@));
    }
}
