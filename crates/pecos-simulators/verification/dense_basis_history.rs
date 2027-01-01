// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Match a change of basis to the signed frames emitted by H or H S H.
//! One H frame covers the whole batch. Each S has its own frame.
use super::*;

verus! {

pub(super) proof fn h_row(f: Ket, p: Signed, qs: Sites, dg: bool)
    requires sites_ok(qs, p.0.len() as int), fixes(f, p),
    ensures fixes(layer(f, qs, Op::H(dg)), step(Effect::Unitary(Gate::H(qs)), p)),
    decreases qs.len(),
{
    let t = step(Effect::Unitary(Gate::H(qs)), p);
    if qs.len() == 0 {
        assert(t.0 =~= p.0);
    } else {
        let n = p.0.len() as int;
        let s = qs.drop_last();
        shorter(qs, n);
        h_row(f, p, s, dg);
        split::h_last(p, qs, qs.len() as int);
        assert(qs.take(qs.len() as int) =~= qs);
        assert(qs.take(qs.len()-1) =~= s);
        let r = step(Effect::Unitary(Gate::H(s)), p);
        rows::transfer(layer(f, s, Op::H(dg)), r, qs.last(), Op::H(dg));
    }
}

proof fn next(h: Seq<Frame>, j: int, g: Gate)
    requires chain(h), 1 <= j < h.len(), h[j].effect == Effect::Unitary(g),
    ensures
        sound(h[j].a), h[j].a.n == h[j-1].a.n,
        forall|i: int| 0 <= i < h[j-1].a.n ==> #[trigger] generator(h[j].a, i, false) ==
            step(Effect::Unitary(g), generator(h[j-1].a, i, false)),
{
    let a = h[j-1].a;
    let b = h[j].a;
    assert(transition(a, h[j]));
    assert forall|i: int| 0 <= i < a.n implies #[trigger] generator(b, i, false)
        == step(Effect::Unitary(g), generator(a, i, false)) by {
        assert(row(tableau(b), i, false) == act(g, row(tableau(a), i, false)));
        assert(phase(group(b, false), i) ==
            signed(g, row(tableau(a), i, false), phase(group(a, false), i)));
    }
}

proof fn hadamards(h: Seq<Frame>, j: int, qs: Sites, dg: bool, f: Ket)
    requires
        chain(h), 1 <= j < h.len(), h[j].effect == Effect::Unitary(Gate::H(qs)),
        sites_ok(qs, h[j-1].a.n), represents(h[j-1].a, f),
    ensures
        sound(h[j].a), h[j].a.n == h[j-1].a.n,
        represents(h[j].a, layer(f, qs, Op::H(dg))),
{
    let a = h[j-1].a;
    next(h, j, Gate::H(qs));
    layers::norm_layer(f, qs, a.n, Op::H(dg));
    assert forall|i: int| 0 <= i < a.n implies
        #[trigger] fixes(layer(f, qs, Op::H(dg)), generator(h[j].a, i, false)) by {
        h_row(f, generator(a, i, false), qs, dg);
    }
}

spec fn phases_at(h: Seq<Frame>, start: int, qs: Sites, dg: bool) -> bool {
    forall|i: int| 0 <= i < qs.len() ==> #[trigger] h[start+i].effect ==
        Effect::Unitary(Gate::S(qs[i].0 as int, dg))
}

proof fn phases(h: Seq<Frame>, start: int, qs: Sites, dg: bool, f: Ket)
    requires
        chain(h), 1 <= start, start+qs.len() <= h.len(), phases_at(h, start, qs, dg),
        sites_ok(qs, h[start-1].a.n), represents(h[start-1].a, f),
    ensures
        h[start+qs.len()-1].a.n == h[start-1].a.n,
        represents(h[start+qs.len()-1].a, layer(f, qs, Op::S(dg))),
    decreases qs.len(),
{
    if qs.len() > 0 {
        let n = h[start-1].a.n;
        let s = qs.drop_last();
        let op = Op::S(dg);
        let j = start+qs.len()-1;
        let t = qs.last();
        shorter(qs, n);
        assert forall|i: int| 0 <= i < s.len() implies #[trigger] h[start+i].effect ==
            Effect::Unitary(Gate::S(s[i].0 as int, dg)) by {
            assert(h[start+i].effect == Effect::Unitary(Gate::S(qs[i].0 as int, dg)));
        }
        phases(h, start, s, dg, f);
        assert(h[start+(qs.len()-1)].effect == Effect::Unitary(Gate::S(t.0 as int, dg)));
        next(h, j, Gate::S(t.0 as int, dg));
        layers::norm_layer(f, qs, n, op);
        assert forall|i: int| 0 <= i < n implies
            #[trigger] fixes(layer(f, qs, op), generator(h[j].a, i, false)) by {
            rows::transfer(layer(f, s, op), generator(h[j-1].a, i, false), t, op);
        }
    }
}

pub(super) proof fn rotate(h: Seq<Frame>, start: int, qs: Sites, y: bool, dg: bool, f: Ket)
    requires
        chain(h), changed(h, start, qs, y, dg),
        sites_ok(qs, h[start-1].a.n), represents(h[start-1].a, f),
    ensures ({
        let t = h[start+width_of(qs, y)-1].a;
        t.n == h[start-1].a.n && sound(t) && represents(t, change(f, qs, y, dg))
    }),
{
    let t = schedule(seq![], qs, y, dg);
    assert(actions(h)[start] == t[0]);
    assert(h[start].effect == Effect::Unitary(Gate::H(qs)));
    hadamards(h, start, qs, dg, f);
    if y {
        assert forall|i: int| 0 <= i < qs.len() implies
            #[trigger] h[start+1+i].effect == Effect::Unitary(Gate::S(qs[i].0 as int, dg)) by {
            assert(actions(h)[start+1+i] == t[1+i]);
            let op = if dg { Kind::Sdg } else { Kind::S };
            let list = Seq::new(qs.len(), |j: int| Effect::Unitary(gate(op, qs[j].0 as int, qs[j].0 as int)));
            assert(t[1+i] == list[i]);
        }
        let a = layer(f, qs, Op::H(dg));
        phases(h, start+1, qs, dg, a);
        let j = start+1+qs.len();
        assert(actions(h)[j] == t.last());
        hadamards(h, j, qs, dg, layer(a, qs, Op::S(dg)));
    }
}

} // verus!
