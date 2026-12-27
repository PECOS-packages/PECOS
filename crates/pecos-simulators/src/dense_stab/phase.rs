// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Signed updates that leave the X plane unchanged.
#[cfg(verus_keep_ghost)]
use super::*;

#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Clone, Copy)]
pub(super) enum Kind {
    X,
    Y,
    Z,
    S,
    Sdg,
    Cz,
}

// In X-before-Z order, multiplying by i carries when the i bit is
// already set. Multiplying by -i carries when the i bit is clear.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        operands(op, q as int, t as int, n as int), w == width(n as int),
        packed(planes_of(x@, z@, old(m)@, old(f)@), n as int),
    ensures phase_prefix(planes_of(x@, z@, old(m)@, old(f)@), final(m)@, final(f)@,
        gate(op, q as int, t as int), n as int, w as int)
))]
unsafe fn signs(
    n: usize,
    w: usize,
    q: usize,
    t: usize,
    op: Kind,
    x: &[u64],
    z: &[u64],
    m: &mut [u64],
    f: &mut [u64],
) {
    debug_assert!(q < n && t < n);
    #[cfg(verus_keep_ghost)]
    proof! {
        layout(n, w, q, x.len());
        layout(n, w, t, x.len());
    }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            j <= w, w == width(n as int), operands(op, q as int, t as int, n as int),
            q * w + w <= x.len(), t * w + w <= x.len(),
            packed(planes_of(x@, z@, old(m)@, old(f)@), n as int),
            phase_prefix(planes_of(x@, z@, old(m)@, old(f)@), m@, f@,
                gate(op, q as int, t as int), n as int, j as int)
    ))]
    for j in 0..w {
        #[cfg(verus_keep_ghost)]
        let (minus, imag) = (snapshot(m), snapshot(f));
        // SAFETY: q and t select complete columns and both sign slices have w words.
        unsafe {
            let a = *x.get_unchecked(q * w + j);
            let (flip, rotate) = match op {
                Kind::X => (*z.get_unchecked(q * w + j), 0),
                Kind::Y => (a ^ *z.get_unchecked(q * w + j), 0),
                Kind::Z => (a, 0),
                Kind::S => (a & *f.get_unchecked(j), a),
                Kind::Sdg => (a & !*f.get_unchecked(j), a),
                Kind::Cz => (a & *x.get_unchecked(t * w + j), 0),
            };
            *m.get_unchecked_mut(j) ^= flip;
            *f.get_unchecked_mut(j) ^= rotate;
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            sign_step(planes_of(x@, z@, old(m)@, old(f)@), minus@, imag@, m@, f@,
                n as int, j as int, q as int, t as int, op);
        }
    }
}

/// XOR X at c into Z at t in the column layout.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        c < n, t < n, w == width(n as int),
        clean(x@, n as int), clean(old(z)@, n as int),
    ensures
        columns(x@, old(z)@, final(z)@, n as int, c as int, t as int, 64 * w),
        clean(final(z)@, n as int)
))]
unsafe fn shear(n: usize, w: usize, c: usize, t: usize, x: &[u64], z: &mut [u64]) {
    debug_assert!(c < n && t < n);
    #[cfg(verus_keep_ghost)]
    proof! {
        layout(n, w, c, x.len());
        layout(n, w, t, z.len());
    }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            j <= w, w == width(n as int), c < n, t < n,
            c * w + w <= x.len(), t * w + w <= z.len(),
            columns(x@, old(z)@, z@, n as int, c as int, t as int, 64 * j)
    ))]
    for j in 0..w {
        #[cfg(verus_keep_ghost)]
        let before = snapshot(z);
        // SAFETY: the source and destination columns each contain w words.
        unsafe {
            *z.get_unchecked_mut(t * w + j) ^= *x.get_unchecked(c * w + j);
        }
        #[cfg(verus_keep_ghost)]
        proof! { column_step(x@, old(z)@, before@, z@, n as int, c as int, t as int, j as int); }
    }
}

/// Apply one or both directions in a single pass over the rows.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        w == width(n as int), c < n, t < n, rx.len() == old(rz).len() == n * w,
    ensures row_prefix(rx@, old(rz)@, final(rz)@, n as int, c as int, t as int, n as int)
))]
unsafe fn update_rows(n: usize, w: usize, c: usize, t: usize, rx: &[u64], rz: &mut [u64]) {
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            i <= n, w == width(n as int), c < n, t < n,
            row_prefix(rx@, old(rz)@, rz@, n as int, c as int, t as int, i as int)
    ))]
    for i in 0..n {
        #[cfg(verus_keep_ghost)]
        proof! { layout(n, w, i, rx.len()); }
        #[cfg(verus_keep_ghost)]
        let before = snapshot(rz);
        // SAFETY: i selects a complete row and both qubits lie within it.
        unsafe {
            let src = *rx.get_unchecked(i * w + c / 64);
            let cm = 1u64 << (c % 64);
            let tm = 1u64 << (t % 64);
            #[cfg(verus_keep_ghost)]
            proof! {
                bit_mask(src, (c % 64) as u32, (t % 64) as u32);
                no_change(rz@, i * w + t / 64);
            }
            if c == t {
                *rz.get_unchecked_mut(i * w + t / 64) ^= src & tm;
            } else if src & cm != 0 {
                *rz.get_unchecked_mut(i * w + t / 64) ^= tm;
            }
        }
        #[cfg(verus_keep_ghost)]
        let mid = snapshot(rz);
        if c != t {
            // SAFETY: the same row and qubit bounds apply in reverse.
            unsafe {
                let src = *rx.get_unchecked(i * w + t / 64);
                #[cfg(verus_keep_ghost)]
                proof! {
                    bit_mask(src, (t % 64) as u32, (c % 64) as u32);
                    no_change(rz@, i * w + c / 64);
                }
                if src & (1u64 << (t % 64)) != 0 {
                    *rz.get_unchecked_mut(i * w + c / 64) ^= 1u64 << (c % 64);
                }
            }
        }
        #[cfg(verus_keep_ghost)]
        proof! { row_step(rx@, old(rz)@, before@, mid@, rz@, n as int, c as int, t as int, i as int); }
    }
}

/// Apply one gate to either generator family. Single-site gates use t = q.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        operands(op, q as int, t as int, n as int), w == width(n as int),
        views(planes_of(x@, old(z)@, old(m)@, old(f)@), rows(rx@, old(rz)@), n as int),
    ensures applied(gate(op, q as int, t as int),
        planes_of(x@, old(z)@, old(m)@, old(f)@), planes_of(x@, final(z)@, final(m)@, final(f)@),
        rows(rx@, final(rz)@), n as int)
))]
unsafe fn apply(
    n: usize,
    w: usize,
    q: usize,
    t: usize,
    op: Kind,
    rx: &[u64],
    rz: &mut [u64],
    x: &[u64],
    z: &mut [u64],
    m: &mut [u64],
    f: &mut [u64],
) {
    // Pauli gates only touch signs. Give the compiler constant trip
    // counts for the short columns common in small registers.
    // SAFETY: both columns and sign vectors have w words.
    unsafe {
        match (op, w) {
            (Kind::X | Kind::Y | Kind::Z, 1) => signs(n, 1, q, t, op, x, z, m, f),
            (Kind::X | Kind::Y | Kind::Z, 2) => signs(n, 2, q, t, op, x, z, m, f),
            (Kind::X | Kind::Y | Kind::Z, 3) => signs(n, 3, q, t, op, x, z, m, f),
            _ => signs(n, w, q, t, op, x, z, m, f),
        }
    }
    match op {
        // SAFETY: the two in-range sites select complete rows and columns.
        Kind::S | Kind::Sdg | Kind::Cz => unsafe {
            shear(n, w, q, t, x, z);
            update_rows(n, w, q, t, rx, rz);
        },
        Kind::X | Kind::Y | Kind::Z => {}
    }
    #[cfg(verus_keep_ghost)]
    let mid = snapshot(z);
    if let Kind::Cz = op {
        // SAFETY: the same bounds apply in the reverse direction.
        unsafe {
            shear(n, w, t, q, x, z);
        }
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        if op is Cz || op is S || op is Sdg {
            finish(x@, old(z)@, mid@, z@, rx@, old(rz)@, rz@, n as int, q as int, t as int);
        }
        combine(planes_of(x@, old(z)@, old(m)@, old(f)@), planes_of(x@, z@, m@, f@),
            rows(rx@, rz@), n as int, op, q as int, t as int, mid@);
    }
}

/// Update stabilizers and destabilizers with the same signed action.
///
/// # Safety
/// q and t are in range. Each matrix has n rows of w = ceil(n/64)
/// words and each phase vector has w words.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        w == width(n as int), operands(op, q as int, t as int, n as int),
        valid_dual(state(n as int,
            planes_of(old(sx)@, old(sz)@, old(sm)@, old(si)@),
            planes_of(old(dx)@, old(dz)@, old(dm)@, old(di)@)),
            rows(old(rx)@, old(rz)@), rows(old(ux)@, old(uz)@)),
    ensures result(gate(op, q as int, t as int),
        state(n as int,
            planes_of(old(sx)@, old(sz)@, old(sm)@, old(si)@),
            planes_of(old(dx)@, old(dz)@, old(dm)@, old(di)@)),
        state(n as int,
            planes_of(final(sx)@, final(sz)@, final(sm)@, final(si)@),
            planes_of(final(dx)@, final(dz)@, final(dm)@, final(di)@)),
        rows(final(rx)@, final(rz)@), rows(final(ux)@, final(uz)@))
))]
pub(super) unsafe fn both(
    n: usize,
    w: usize,
    q: usize,
    t: usize,
    op: Kind,
    rx: &mut [u64],
    rz: &mut [u64],
    sx: &mut [u64],
    sz: &mut [u64],
    sm: &mut [u64],
    si: &mut [u64],
    ux: &mut [u64],
    uz: &mut [u64],
    dx: &mut [u64],
    dz: &mut [u64],
    dm: &mut [u64],
    di: &mut [u64],
) {
    // SAFETY: the caller supplies valid operands and two complete generator families.
    unsafe {
        apply(n, w, q, t, op, rx, rz, sx, sz, sm, si);
        apply(n, w, q, t, op, ux, uz, dx, dz, dm, di);
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        preserve(gate(op, q as int, t as int),
            state(n as int,
                planes_of(old(sx)@, old(sz)@, old(sm)@, old(si)@),
                planes_of(old(dx)@, old(dz)@, old(dm)@, old(di)@)),
            state(n as int,
                planes_of(sx@, sz@, sm@, si@),
                planes_of(dx@, dz@, dm@, di@)),
            rows(rx@, rz@), rows(ux@, uz@));
    }
}
