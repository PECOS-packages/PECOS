// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! The compiler is additive over Pauli products modulo phase. Two
//! histories may overlap at any number of slots, including readout.
use super::*;
use crate::mz_selection::plus as xor;

verus! {

spec fn product(p: Label, q: Label, r: Label, n: int) -> bool {
    p.len() == q.len() == n && r == xor(p, q)
}

spec fn mask(t: Terms, n: int) -> Label {
    inject(target(n, n), t, t.len() as int)
}

spec fn combined(b: SyndromeFaults, c: SyndromeFaults, d: SyndromeFaults, w: Circuit, n: int) -> bool {
    &&& d.readout_flip == (b.readout_flip != c.readout_flip)
    &&& forall|i:int| 0 <= i <= w.len() ==> product(
        mask(#[trigger] slot(b, i), n), mask(slot(c, i), n), mask(slot(d, i), n), n)
}

proof fn inject_xor(p: Label, t: Terms, k: int)
    requires valid(t, p.len() as int), 0 <= k <= t.len(),
    ensures ({
        let z = inject(target(p.len() as int, p.len() as int), t, k);
        z.len() == p.len() && inject(p, t, k) == xor(p, z)
    }),
    decreases k,
{
    let z = inject(target(p.len() as int, p.len() as int), t, k);
    if k > 0 { inject_xor(p, t, k-1); }
    assert(inject(p, t, k) =~= xor(p, z));
}

proof fn added(p: Label, q: Label, r: Label, u: Terms, v: Terms, w: Terms, n: int)
    requires product(p, q, r, n), valid(u, n), valid(v, n), valid(w, n),
        product(mask(u, n), mask(v, n), mask(w, n), n),
    ensures product(inject(p, u, u.len() as int), inject(q, v, v.len() as int), inject(r, w, w.len() as int), n),
{
    inject_xor(p, u, u.len() as int);
    inject_xor(q, v, v.len() as int);
    inject_xor(r, w, w.len() as int);
    assert(xor(r, mask(w, n)) =~= xor(xor(p, mask(u, n)), xor(q, mask(v, n))));
}

proof fn linear_gate(p: Label, q: Label, r: Label, g: Gate, n: int)
    requires product(p, q, r, n), legal(g, n),
    ensures product(act(g, p), act(g, q), act(g, r), n),
{
    assert(act(g, r) =~= xor(act(g, p), act(g, q))) by {
        assert forall|j:int| 0 <= j < n implies
            #[trigger] act(g, r)[j] == xor(act(g, p), act(g, q))[j] by {
            match g {
                Gate::Cz(a, b) | Gate::Cx(a, b) => {
                    assert(r[a] == xor(p, q)[a] && r[b] == xor(p, q)[b]);
                },
                _ => {},
            }
        }
    }
}

proof fn linear_check(p: Label, q: Label, r: Label, a: QubitId, w: Circuit,
    b: SyndromeFaults, c: SyndromeFaults, d: SyndromeFaults, n: int, k: int)
    requires product(p, q, r, n), safe(w, a, n), 0 <= k <= w.len(),
        well_formed(b, w, n), well_formed(c, w, n), well_formed(d, w, n), combined(b, c, d, w, n),
    ensures product(propagate(p, w, a, b, k), propagate(q, w, a, c, k), propagate(r, w, a, d, k), n),
    decreases k,
{
    let u = slot(b, k);
    let v = slot(c, k);
    let t = slot(d, k);
    if k == 0 { added(p, q, r, u, v, t, n); }
    else {
        linear_check(p, q, r, a, w, b, c, d, n, k-1);
        let x = propagate(p, w, a, b, k-1);
        let y = propagate(q, w, a, c, k-1);
        let z = propagate(r, w, a, d, k-1);
        let g = unit(w[k-1], a);
        linear_gate(x, y, z, g, n);
        added(act(g, x), act(g, y), act(g, z), u, v, t, n);
    }
}

spec fn bitwise(x: Bits, y: Bits, z: Bits, k: int) -> bool {
    x.len() == y.len() == z.len() == k && forall|j:int| 0 <= j < k ==> #[trigger] z[j] == (x[j] != y[j])
}

spec fn together(t: Checks, b: Seq<SyndromeFaults>, c: Seq<SyndromeFaults>, d: Seq<SyndromeFaults>, n: int) -> bool {
    forall|j:int| 0 <= j < t.len() ==> combined(#[trigger] b[j], c[j], d[j], circuit(t[j].paulis@), n)
}

proof fn linear_row(p: Label, q: Label, r: Label, a: QubitId, t: Checks,
    b: Seq<SyndromeFaults>, c: Seq<SyndromeFaults>, d: Seq<SyndromeFaults>, n: int, k: int)
    requires product(p, q, r, n), a.0 < n, accepted(t, n), data(t, a.0 as int), 0 <= k <= t.len(),
        valid_row(t, b, n), valid_row(t, c, n), valid_row(t, d, n), together(t, b, c, d, n),
    ensures ({
        let (u, x) = row(p, a, t, b, k);
        let (v, y) = row(q, a, t, c, k);
        let (w, z) = row(r, a, t, d, k);
        product(u, v, w, n) && bitwise(x, y, z, k)
    }),
    decreases k,
{
    if k > 0 {
        let j = k-1;
        linear_row(p, q, r, a, t, b, c, d, n, j);
        let (u, x) = row(p, a, t, b, j);
        let (v, y) = row(q, a, t, c, j);
        let (w, z) = row(r, a, t, d, j);
        let plan = circuit(t[j].paulis@);
        safe_check(t[j].paulis@, a, n);
        linear_check(u, v, w, a, plan, b[j], c[j], d[j], n, plan.len() as int);
        let l = at_read(u, a, t[j], b[j]);
        let m = at_read(v, a, t[j], c[j]);
        let h = at_read(w, a, t[j], d[j]);
        assert(discard(h, a) =~= xor(discard(l, a), discard(m, a)));
        assert(h[a.0 as int] == xor(l, m)[a.0 as int]);
        assert forall|i:int| 0 <= i < k implies #[trigger] row(r, a, t, d, k).1[i] ==
            (row(p, a, t, b, k).1[i] != row(q, a, t, c, k).1[i]) by {
            if i < j { assert(z[i] == (x[i] != y[i])); }
        }
    }
}

proof fn superposition(n: int, a: QubitId, t: Checks, b: Faults, c: Faults, d: Faults, k: int)
    requires ready_noise(t, b, n, a), ready_noise(t, c, n, a), ready_noise(t, d, n, a),
        0 <= k <= b.len() == c.len() == d.len(),
        forall|j:int| 0 <= j < b.len() ==> together(t, (#[trigger] b[j])@, c[j]@, d[j]@, n),
    ensures ({
        let (p, x) = track(n, a, t, b, k);
        let (q, y) = track(n, a, t, c, k);
        let (r, z) = track(n, a, t, d, k);
        &&& product(p, q, r, n)
        &&& x.len() == y.len() == z.len() == k
        &&& forall|i:int| 0 <= i < k ==> bitwise(x[i], y[i], #[trigger] z[i], t.len() as int)
    }),
    decreases k,
{
    if k == 0 { assert(target(n, n) =~= xor(target(n, n), target(n, n))); }
    else {
        let j = k-1;
        superposition(n, a, t, b, c, d, j);
        let (p, x) = track(n, a, t, b, j);
        let (q, y) = track(n, a, t, c, j);
        let (r, z) = track(n, a, t, d, j);
        linear_row(p, q, r, a, t, b[j]@, c[j]@, d[j]@, n, t.len() as int);
        assert forall|i:int| 0 <= i < k implies bitwise(track(n, a, t, b, k).1[i],
            track(n, a, t, c, k).1[i], #[trigger] track(n, a, t, d, k).1[i], t.len() as int) by {
            if i < j { assert(bitwise(x[i], y[i], z[i], t.len() as int)); }
        }
    }
}
} // verus!
