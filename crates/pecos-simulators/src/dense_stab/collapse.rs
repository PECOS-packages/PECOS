// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Random Z measurement with packed rows and columns. The destabilizer
//! pass transfers the pivot before the stabilizer pass replaces it.

#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(not(verus_keep_ghost))]
use super::{pivot as update, xor};
#[cfg(not(verus_keep_ghost))]
use crate::dense_stab_variants::{collapse as single, mz_pivot as kernel};

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires 64 * r.len() <= usize::MAX,
    ensures final(out)@ == sites(r@, 64 * r.len())
))]
fn collect(r: &[u64], out: &mut Vec<usize>) {
    out.clear();
    let mut j = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant j <= r.len(), 64 * r.len() <= usize::MAX, out@ == sites(r@, 64 * j),
        decreases r.len() - j
    ))]
    while j < r.len() {
        let mut m = r[j];
        #[cfg(verus_keep_ghost)]
        proof! { progress(r@, j as int, m, 0); }
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                j < r.len(), 64 * r.len() <= usize::MAX,
                scanning(r@, j as int, m, out@),
            decreases m
        ))]
        while m != 0 {
            #[cfg(verus_keep_ghost)]
            proof! { scan_step(r@, j as int, m, out@); }
            out.push(j * 64 + m.trailing_zeros() as usize);
            m &= m - 1;
        }
        #[cfg(verus_keep_ghost)]
        proof! { scan_step(r@, j as int, m, out@); }
        j += 1;
    }
}

#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires base + src.len() <= old(plane).len(),
    ensures xor_at(old(plane)@, final(plane)@, src@, base as int)
))]
fn xor_at_row(plane: &mut [u64], base: usize, src: &[u64]) {
    xor::row(&mut plane[base..base + src.len()], src);
}

#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        padded(mask@, n as int), 0 < n, 64 * mask.len() <= usize::MAX,
        px.len() == pz.len() == mask.len(),
        old(x).len() == old(z).len() == n * mask.len(),
    ensures
        swept(old(x)@, final(x)@, px@, mask@, n as int, mask.len() as int, 0),
        swept(old(z)@, final(z)@, pz@, mask@, n as int, mask.len() as int, 0)
))]
fn sweep(n: usize, mask: &[u64], x: &mut [u64], z: &mut [u64], px: &[u64], pz: &[u64]) {
    let w = mask.len();
    debug_assert_eq!(x.len(), n * w);
    #[cfg(verus_keep_ghost)]
    proof! { empty_mask(); }
    let mut u = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            u <= w == mask.len(), padded(mask@, n as int), 0 < n, 64 * w <= usize::MAX,
            swept(old(x)@, x@, px@, mask@, n as int, u as int, 0),
            swept(old(z)@, z@, pz@, mask@, n as int, u as int, 0),
        decreases w - u
    ))]
    while u < w {
        let mut m = mask[u];
        #[cfg(verus_keep_ghost)]
        proof! {
            start(old(x)@, x@, px@, mask@, n as int, u as int);
            start(old(z)@, z@, pz@, mask@, n as int, u as int);
        }
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                u < w == mask.len(), padded(mask@, n as int), 0 < n, 64 * w <= usize::MAX,
                swept(old(x)@, x@, px@, mask@, n as int, u + 1, m),
                swept(old(z)@, z@, pz@, mask@, n as int, u + 1, m),
            decreases m
        ))]
        while m != 0 {
            #[cfg(verus_keep_ghost)]
            proof! { destination(mask@, n, u, m); }
            let g = 64 * u + m.trailing_zeros() as usize;
            #[cfg(verus_keep_ghost)]
            proof! { layout(n, w, g, x.len()); }
            let base = g * w;
            #[cfg(verus_keep_ghost)]
            let bx = snapshot(x);
            #[cfg(verus_keep_ghost)]
            let bz = snapshot(z);
            xor_at_row(x, base, px);
            xor_at_row(z, base, pz);
            #[cfg(verus_keep_ghost)]
            proof! {
                sweep_step(old(x)@, bx@, x@, px@, mask@, n as int, u as int, m, g as int);
                sweep_step(old(z)@, bz@, z@, pz@, mask@, n as int, u as int, m, g as int);
            }
            m &= m - 1;
        }
        u += 1;
    }
}

// Use the same snapshot for both row planes and the sign calculation.
// Only the column update includes the pivot.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        p < n, q < n, w == (n + 63) / 64, 64 * w <= usize::MAX,
        packed(planes_of(old(x)@, old(z)@, old(minus)@, old(imag)@), n as int),
        old(rx).len() == old(rz).len() == n * w,
        px.len() == pz.len() == old(mask).len() == w,
        valid_sites(old(x)@, xs@, w as int), valid_sites(old(z)@, zs@, w as int),
        xs@.no_duplicates(), zs@.no_duplicates(),
    ensures
        final(mask).len() == w,
        processed(planes_of(old(x)@, old(z)@, old(minus)@, old(imag)@),
            planes_of(final(x)@, final(z)@, final(minus)@, final(imag)@),
            n as int, q as int, p as int, rows(old(rx)@, old(rz)@), rows(final(rx)@, final(rz)@),
            rows(px@, pz@), xs@, zs@, f, final(mask)@)
))]
fn process(
    n: usize,
    w: usize,
    q: usize,
    p: usize,
    x: &mut [u64],
    z: &mut [u64],
    minus: &mut [u64],
    imag: &mut [u64],
    rx: &mut [u64],
    rz: &mut [u64],
    px: &[u64],
    pz: &[u64],
    xs: &[usize],
    zs: &[usize],
    f: (bool, bool),
    mask: &mut [u64],
) {
    #[cfg(verus_keep_ghost)]
    proof! { layout(n, w, q, x.len()); }
    let base = q * w;
    kernel::other_rows(&x[base..base + w], p, mask);
    #[cfg(verus_keep_ghost)]
    let m = snapshot(mask);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|i: int| 0 <= i < 64 * w implies #[trigger] selected(m@, i) ==
            (i != p && entry(x@, n as int, q as int, i)) by {
            column_bit(x@, n as int, q as int, i);
        }
        assert(others(x@, n as int, q as int, p as int, m@));
    }
    update::multiply_columns(minus, imag, mask, x, zs, f);
    sweep(n, mask, rx, rz, px, pz);
    mask[p / 64] |= 1u64 << (p % 64);
    #[cfg(verus_keep_ghost)]
    proof! { include(m@, mask@, p as int); }
    update::xor_support(x, mask, xs);
    update::xor_support(z, mask, zs);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(masked_updates(planes_of(old(x)@, old(z)@, old(minus)@, old(imag)@),
            planes_of(x@, z@, minus@, imag@), n as int, q as int, p as int,
            rows(old(rx)@, old(rz)@), rows(rx@, rz@), rows(px@, pz@), xs@, zs@, f, mask@, m@));
    }
}

// Retire the old paired lane before the column XOR copies the pivot into it.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires p < n, w == (n + 63) / 64, 64 * w <= usize::MAX,
        transposed(n as int, r@, old(x)@),
    ensures installed(old(x)@, final(x)@, n as int, p as int, n as int)
))]
fn retire(n: usize, w: usize, p: usize, r: &[u64], x: &mut [u64], scratch: &mut Vec<usize>) {
    #[cfg(verus_keep_ghost)]
    proof! { layout(n, w, p, r.len()); }
    let row = &r[p * w..p * w + w];
    collect(row, scratch);
    #[cfg(verus_keep_ghost)]
    proof! {
        project(r@, x@, n as int, p as int);
        collected(row@, x@, n as int, p as int, scratch@);
    }
    single::clear_support(x, n, w, p, scratch);
}

#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires base + width <= old(r).len(),
    ensures changed(old(r)@, final(r)@, base as int, Seq::new(width as nat, |_: int| 0u64))
))]
pub(super) fn clear_row(r: &mut [u64], base: usize, width: usize) {
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant j <= width, base + width <= old(r).len(),
            changed(old(r)@, r@, base as int, Seq::new(j as nat, |_: int| 0u64))
    ))]
    for j in 0..width {
        r[base + j] = 0;
    }
}

#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires base + w <= old(z).len(), q / 64 < w,
    ensures changed(old(z)@, final(z)@, base as int,
        Seq::new(w as nat, |j: int| if j == q / 64 { 1u64 << (q % 64) as u32 } else { 0u64 }))
))]
fn install_z(z: &mut [u64], base: usize, w: usize, q: usize) {
    clear_row(z, base, w);
    z[base + q / 64] = 1u64 << (q % 64);
}

/// Select before changing either family. A pending frame needs both
/// original X columns and the same pivot that the collapse will use.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(p =>
    requires
        q < n, w == (n + 63) / 64,
        clean(sx@, n as int), sz.len() == n * w, !clear(column(sx@, n as int, q as int)),
        transposed(n as int, rx@, sx@), transposed(n as int, rz@, sz@),
    ensures chosen(n as int, q as int, sx@, sz@, p as int)
))]
pub(super) fn choose_pivot(
    n: usize,
    w: usize,
    q: usize,
    sx: &[u64],
    sz: &[u64],
    rx: &[u64],
    rz: &[u64],
) -> usize {
    #[cfg(verus_keep_ghost)]
    proof! { packed_column(sx@, n as int, q as int); }
    kernel::select(n, w, q, sx, sz, Some((rx, rz)))
}

/// Collapse a paired tableau. The two passes read the pivot from the
/// opposite row plane so every XOR has disjoint source and destination.
#[inline]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(verus_keep_ghost, verifier::spinoff_prover)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        q < n, w == (n + 63) / 64, old(mask).len() == w,
        chosen(n as int, q as int, old(sx)@, old(sz)@, p as int),
        ({
            let a = state(n as int, planes_of(old(sx)@, old(sz)@, old(sm)@, old(si)@),
                planes_of(old(dx)@, old(dz)@, old(dm)@, old(di)@));
            &&& sound(a)
            &&& aligned(a, rows(old(rx)@, old(rz)@), rows(old(tx)@, old(tz)@))
            &&& !clear(column(a.s.x, a.n, q as int))
        }),
    ensures
        final(mask).len() == w,
        ({
            let a = state(n as int, planes_of(old(sx)@, old(sz)@, old(sm)@, old(si)@),
                planes_of(old(dx)@, old(dz)@, old(dm)@, old(di)@));
            let b = state(n as int, planes_of(final(sx)@, final(sz)@, final(sm)@, final(si)@),
                planes_of(final(dx)@, final(dz)@, final(dm)@, final(di)@));
            &&& result(a, b, q as int, p as int, outcome)
            &&& updated_views(a, b, rows(old(rx)@, old(rz)@), rows(old(tx)@, old(tz)@),
                rows(final(rx)@, final(rz)@), rows(final(tx)@, final(tz)@), q as int, p as int)
        })
))]
pub(super) fn apply(
    n: usize,
    w: usize,
    q: usize,
    p: usize,
    outcome: bool,
    sx: &mut [u64],
    sz: &mut [u64],
    sm: &mut [u64],
    si: &mut [u64],
    dx: &mut [u64],
    dz: &mut [u64],
    dm: &mut [u64],
    di: &mut [u64],
    rx: &mut [u64],
    rz: &mut [u64],
    tx: &mut [u64],
    tz: &mut [u64],
    xs: &mut Vec<usize>,
    zs: &mut Vec<usize>,
    mask: &mut [u64],
) {
    #[cfg(verus_keep_ghost)]
    let s = snapshot_group(sx, sz, sm, si);
    #[cfg(verus_keep_ghost)]
    let d = snapshot_group(dx, dz, dm, di);
    #[cfg(verus_keep_ghost)]
    let r = snapshot_rows(rx, rz);
    #[cfg(verus_keep_ghost)]
    let t = snapshot_rows(tx, tz);
    #[cfg(verus_keep_ghost)]
    proof! {
        layout(n, w, p, rx.len());
        assert(pivot(tableau(state(n as int, s@, d@)), q as int, p as int));
        assert(64 * w <= usize::MAX);
    }
    let base = p * w;
    let f = (
        (sm[p / 64] >> (p % 64)) & 1 != 0,
        (si[p / 64] >> (p % 64)) & 1 != 0,
    );

    // Remove stale sites of the old dual, reusing the same scratch list.
    retire(n, w, p, tx, dx, xs);
    retire(n, w, p, tz, dz, xs);
    #[cfg(verus_keep_ghost)]
    let cleared = snapshot_group(dx, dz, dm, di);
    let px = &rx[base..base + w];
    let pz = &rz[base..base + w];
    collect(px, xs);
    collect(pz, zs);
    #[cfg(verus_keep_ghost)]
    proof! {
        let a = state(n as int, s@, d@);
        assert(input(a, cleared@, p as int, true));
        project(r@.x, s@.x, n as int, p as int);
        project(r@.z, s@.z, n as int, p as int);
        collected(px@, s@.x, n as int, p as int, xs@);
        collected(pz@, s@.z, n as int, p as int, zs@);
        assert(f == phase(s@, p as int));
    }
    process(n, w, q, p, dx, dz, dm, di, tx, tz, px, pz, xs, zs, f, mask);
    #[cfg(verus_keep_ghost)]
    let td = snapshot_rows(tx, tz);
    #[cfg(verus_keep_ghost)]
    let hd = snapshot_group(dx, dz, dm, di);
    tx[base..base + w].copy_from_slice(px);
    tz[base..base + w].copy_from_slice(pz);
    #[cfg(verus_keep_ghost)]
    proof! {
        let a = state(n as int, s@, d@);
        combine(a, cleared@, hd@, q as int, p as int, true, t@, td@, rows(tx@, tz@), r@, mask@);
    }

    // The new dual now holds the old pivot. Read it while updating S.
    let px = &tx[base..base + w];
    let pz = &tz[base..base + w];
    process(n, w, q, p, sx, sz, sm, si, rx, rz, px, pz, xs, zs, f, mask);
    #[cfg(verus_keep_ghost)]
    let rs = snapshot_rows(rx, rz);
    #[cfg(verus_keep_ghost)]
    let hs = snapshot_group(sx, sz, sm, si);
    clear_row(rx, base, w);
    install_z(rz, base, w, q);
    single::write(sz, n, w, p, q, true);
    update::replace_phase(sm, si, dm, di, p, outcome);
    #[cfg(verus_keep_ghost)]
    proof! {
        let a = state(n as int, s@, d@);
        let b = state(n as int, planes_of(sx@, sz@, sm@, si@), planes_of(dx@, dz@, dm@, di@));
        let q = q as int;
        let p = p as int;
        combine(a, s@, hs@, q, p, false, r@, rs@, rows(rx@, rz@), r@, mask@);
        conclude(a, state(n as int, hs@, hd@), b, q, p, outcome);
        row_views::preserve_view(a, b, q, p, outcome, false, false, r@.x, r@.x, rx@);
        row_views::preserve_view(a, b, q, p, outcome, false, true, r@.z, r@.z, rz@);
        row_views::preserve_view(a, b, q, p, outcome, true, false, t@.x, r@.x, tx@);
        row_views::preserve_view(a, b, q, p, outcome, true, true, t@.z, r@.z, tz@);
        usable(b, q);
    }
}
