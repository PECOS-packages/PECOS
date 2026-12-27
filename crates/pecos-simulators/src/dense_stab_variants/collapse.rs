// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Column-only random Z measurement. Keep the pivot intact until both
//! signed products have consumed its support and original phase.
#[cfg(not(verus_keep_ghost))]
use super::mz_pivot as kernel;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(not(verus_keep_ghost))]
use crate::dense_stab::pivot as update;
#[cfg(verus_keep_ghost)]
use crate::pivot as update;

#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        q < n, p < n, w == (n+63)/64, old(plane)@.len() == n*w,
    ensures written(old(plane)@, final(plane)@, n as int, p as int, q as int, value)
))]
pub(in super::super) fn write(
    plane: &mut [u64],
    n: usize,
    w: usize,
    p: usize,
    q: usize,
    value: bool,
) {
    debug_assert!(q < n);
    #[cfg(verus_keep_ghost)]
    proof! { layout(n, w, q, plane.len()); }
    let index = q * w + p / 64;
    let mask = 1u64 << (p % 64);
    let word = if value {
        plane[index] | mask
    } else {
        plane[index] & !mask
    };
    #[cfg(verus_keep_ghost)]
    proof! { write_bit(plane@, n as int, p as int, q as int, value, word); }
    plane[index] = word;
}

// Clear only the sites collected while copying the pivot.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        p < n, w == (n+63)/64, old(plane)@.len() == n*w,
        valid_sites(old(plane)@, sites@, w as int),
        forall|j:int| 0 <= j < n ==>
            #[trigger] entry(old(plane)@, n as int, j, p as int) == listed(sites@, sites@.len() as int, j as usize),
    ensures installed(old(plane)@, final(plane)@, n as int, p as int, n as int)
))]
pub(in super::super) fn clear_support(
    plane: &mut [u64],
    n: usize,
    w: usize,
    p: usize,
    sites: &[usize],
) {
    let mut j = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            p < n, w == (n+63)/64, old(plane)@.len() == n*w,
            valid_sites(old(plane)@, sites@, w as int), j <= sites.len(),
            clearing(old(plane)@, plane@, sites@, n as int, p as int, j as int),
        decreases sites.len() - j
    ))]
    while j < sites.len() {
        let site = sites[j];
        #[cfg(verus_keep_ghost)]
        let before = snapshot(plane);
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(site < n) by (nonlinear_arith)
                requires w > 0, site * w + w <= n * w;
        }
        write(plane, n, w, p, site, false);
        #[cfg(verus_keep_ghost)]
        proof! { clear_step(old(plane)@, before@, plane@, sites@, n as int, p as int, j as int); }
        j += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! { finish_clear(old(plane)@, plane@, sites@, n as int, p as int); }
}

// Snapshot the measured X column before changing any X site. Excluding
// the pivot protects both its original row and the newly copied dual.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        p < n, q < n, w == (n+63)/64, old(mask)@.len() == w,
        packed(planes_of(old(x)@, old(z)@, old(minus)@, old(imag)@), n as int),
        valid_sites(old(x)@, sites.0@, w as int), valid_sites(old(z)@, sites.1@, w as int),
        sites.0@.no_duplicates(), sites.1@.no_duplicates(),
    ensures
        masked(planes_of(old(x)@, old(z)@, old(minus)@, old(imag)@),
               planes_of(final(x)@, final(z)@, final(minus)@, final(imag)@),
               n as int, q as int, p as int, final(mask)@, sites.0@, sites.1@, f)
))]
fn multiply(
    n: usize,
    w: usize,
    q: usize,
    p: usize,
    x: &mut [u64],
    z: &mut [u64],
    minus: &mut [u64],
    imag: &mut [u64],
    sites: (&[usize], &[usize]),
    f: (bool, bool),
    mask: &mut [u64],
) {
    debug_assert!(q < n);
    #[cfg(verus_keep_ghost)]
    proof! { layout(n, w, q, x.len()); }
    let base = q * w;
    let any = kernel::other_rows(&x[base..base + w], p, mask);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|i:int| 0 <= i < 64*w implies #[trigger] selected(mask@, i) ==
            (i != p && entry(x@, n as int, q as int, i)) by {
            column_bit(x@, n as int, q as int, i);
        }
    }
    if any {
        update::multiply_selected(minus, imag, x, z, mask, sites, f);
    }
}

/// Collapse onto the requested branch of a random measurement. The caller
/// supplies a valid tableau with a nonempty stabilizer X column at q.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(verus_keep_ghost, verus_spec(p =>
    requires
        q < n, w == (n+63)/64, old(mask)@.len() == w,
        sound(state(n as int, planes_of(old(sx)@, old(sz)@, old(sm)@, old(si)@),
            planes_of(old(dx)@, old(dz)@, old(dm)@, old(di)@))),
        !clear(column(old(sx)@, n as int, q as int)),
    ensures
        result(state(n as int, planes_of(old(sx)@, old(sz)@, old(sm)@, old(si)@),
                    planes_of(old(dx)@, old(dz)@, old(dm)@, old(di)@)),
               state(n as int, planes_of(final(sx)@, final(sz)@, final(sm)@, final(si)@),
                    planes_of(final(dx)@, final(dz)@, final(dm)@, final(di)@)),
               q as int, p as int, outcome),
        final(mask)@.len() == w
))]
pub(super) fn apply(
    n: usize,
    w: usize,
    q: usize,
    outcome: bool,
    sx: &mut [u64],
    sz: &mut [u64],
    sm: &mut [u64],
    si: &mut [u64],
    dx: &mut [u64],
    dz: &mut [u64],
    dm: &mut [u64],
    di: &mut [u64],
    xs: &mut Vec<usize>,
    zs: &mut Vec<usize>,
    mask: &mut [u64],
) -> usize {
    #[cfg(verus_keep_ghost)]
    let s = snapshot_group(sx, sz, sm, si);
    #[cfg(verus_keep_ghost)]
    let d = snapshot_group(dx, dz, dm, di);
    #[cfg(verus_keep_ghost)]
    proof! { packed_column(sx@, n as int, q as int); }
    let p = kernel::select(n, w, q, sx, sz, None);

    // Collect the sparse X and Z sites while copying the pivot. Its
    // original phase stays in the stabilizer until the last step.
    kernel::copy_support(n, w, p, sx, dx, xs);
    kernel::copy_support(n, w, p, sz, dz, zs);
    let f = (
        (sm[p / 64] >> (p % 64)) & 1 != 0,
        (si[p / 64] >> (p % 64)) & 1 != 0,
    );
    let sites = (xs.as_slice(), zs.as_slice());
    #[cfg(verus_keep_ghost)]
    let copied_dual = snapshot_group(dx, dz, dm, di);
    #[cfg(verus_keep_ghost)]
    proof! {
        copy_valid(state(n as int, s@, d@), copied_dual@, p as int);
        assert(f == phase(s@, p as int));
    }
    multiply(n, w, q, p, sx, sz, sm, si, sites, f, mask);
    #[cfg(verus_keep_ghost)]
    let h = snapshot_group(sx, sz, sm, si);
    #[cfg(verus_keep_ghost)]
    proof! { products(s@, h@, s@, n as int, q as int, p as int, mask@); }
    multiply(n, w, q, p, dx, dz, dm, di, sites, f, mask);
    #[cfg(verus_keep_ghost)]
    let k = snapshot_group(dx, dz, dm, di);
    #[cfg(verus_keep_ghost)]
    proof! {
        products(copied_dual@, k@, s@, n as int, q as int, p as int, mask@);
        after_product(s@, h@, n as int, q as int, p as int, xs@, zs@);
    }

    // Both products excluded p. Replace its old support with Z(q).
    clear_support(sx, n, w, p, xs);
    clear_support(sz, n, w, p, zs);
    #[cfg(verus_keep_ghost)]
    let empty = snapshot(sz);
    write(sz, n, w, p, q, true);
    update::replace_phase(sm, si, dm, di, p, outcome);
    #[cfg(verus_keep_ghost)]
    proof! {
        install_z(h@.z, empty@, sz@, n as int, q as int, p as int);
        let a = state(n as int, s@, d@);
        let b = state(n as int, planes_of(sx@, sz@, sm@, si@), planes_of(dx@, dz@, dm@, di@));
        assert(row(tableau(a), p as int, false)[q as int].x);
        refine(a, copied_dual@, state(n as int, h@, k@), b, q as int, p as int, outcome);
        preserve(a, b, q as int, p as int, outcome);
    }
    p
}
