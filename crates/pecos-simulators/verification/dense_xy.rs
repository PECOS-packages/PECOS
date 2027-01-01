// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! X and Y measurements in the input basis, for entire batches.
//!
//! public::measure checks both extracted trait methods. Its contract
//! public::law uses only the input, output, operands and reported results.
//! conditional proves both probabilities after each prefix. collapse_batch
//! checks the returned state and density::posterior proves the normalized
//! matrix identity, including every off-diagonal entry.
use super::*;

#[path = "dense_evolution.rs"]
mod evolution;

#[cfg(pecos_verus_dispatch)]
#[path = "dense_xy_public.rs"]
mod public;

#[path = "dense_xy_density.rs"]
mod density;

#[path = "dense_basis_history.rs"]
mod history;

#[path = "dense_basis_layers.rs"]
mod layers;

#[path = "dense_basis_rows.rs"]
mod rows;

#[path = "dense_basis_norm.rs"]
mod isometry;

#[path = "dense_basis_action.rs"]
mod local;

verus! {

type Sites = Seq<QubitId>;

enum Axis { X, Y, Z }
enum Op {
    H(bool), // inverse uses the conjugate global phase
    S(bool),
    Project(Axis, bool),
}

spec fn axis(y: bool) -> Axis { if y { Axis::Y } else { Axis::X } }

spec fn add(a: C, b: C) -> C { (a.0+b.0, a.1+b.1) }
spec fn half(a: C) -> C { (a.0/2real, a.1/2real) }

// x is the *output* bit. At x=0 the off-diagonal entry of Y is -i.
// The false outcome selects the +1 eigenspace in all three bases.
spec fn row_value(op: Op, x: bool, a: C, b: C) -> C {
    match op {
        Op::Project(Axis::Z, m) => if x == m { a } else { zero() },
        Op::Project(Axis::X, m) => half(add(a, turn((m, false), b))),
        Op::Project(Axis::Y, m) => half(add(a, turn((m == x, true), b))),
        Op::S(dg) => if x { turn((dg, true), a) } else { a },
        // Use exp(±i pi/4) H so all arithmetic is rational in each
        // component. These mutually inverse choices give the same
        // Pauli conjugation as H. Their global phases cancel on return.
        Op::H(dg) => {
            let z = add(turn((x, false), a), b);
            half(add(z, turn((dg, true), z)))
        },
    }
}

spec fn toggle(x: Bits, q: int) -> Bits { x.update(q, !x[q]) }

// Use identity outside the register so pointwise equalities are
// equalities of total functions. All physical indices are in range.
spec fn on(f: Ket, q: int, op: Op) -> Ket {
    |x: Bits| if 0 <= q < x.len() {
        row_value(op, x[q], f(x), f(toggle(x, q)))
    } else { f(x) }
}

spec fn inverse(op: Op) -> Op {
    match op {
        Op::H(d) => Op::H(!d),
        Op::S(d) => Op::S(!d),
        _ => op,
    }
}

spec fn rotation(op: Op) -> bool { op is H || op is S }

spec fn layer(f: Ket, qs: Sites, op: Op) -> Ket
    decreases qs.len(),
{
    if qs.len() == 0 { f } else {
        on(layer(f, qs.drop_last(), op), qs.last().0 as int, op)
    }
}

spec fn change(f: Ket, qs: Sites, y: bool, dg: bool) -> Ket {
    let g = layer(f, qs, Op::H(dg));
    if y { layer(layer(g, qs, Op::S(dg)), qs, Op::H(dg)) } else { g }
}

spec fn projected(f: Ket, qs: Sites, ms: Seq<MeasurementResult>, y: bool, k: int) -> Ket
    decreases k,
{
    if k <= 0 { f } else {
        on(projected(f, qs, ms, y, k-1), qs[k-1].0 as int, Op::Project(axis(y), ms[k-1].outcome))
    }
}

spec fn distinct(qs: Sites) -> bool {
    forall|i: int, j: int| 0 <= i < j < qs.len() ==> #[trigger] qs[i] != #[trigger] qs[j]
}

spec fn absent(qs: Sites, q: int) -> bool {
    forall|j: int| 0 <= j < qs.len() ==> (#[trigger] qs[j]).0 != q
}

proof fn shorter(qs: Sites, n: int)
    requires qs.len() > 0,
    ensures
        distinct(qs) ==> distinct(qs.drop_last()) && absent(qs.drop_last(), qs.last().0 as int),
        sites_ok(qs, n) ==> sites_ok(qs.drop_last(), n) && qs.last().0 < n,
        forall|j: int| 0 <= j < qs.len()-1 ==> #[trigger] qs.drop_last()[j] == qs[j],
{
    assert forall|j: int| 0 <= j < qs.len()-1 implies #[trigger] qs.drop_last()[j] == qs[j] by {}
}

spec fn width_of(qs: Sites, y: bool) -> int {
    if y { qs.len() as int + 2 } else { 1int }
}

spec fn schedule(t: Word, qs: Sites, y: bool, dg: bool) -> Word {
    if y {
        if dg { plan::sxdg(t, qs) } else { plan::sx(t, qs) }
    } else { plan::h(t, qs) }
}

spec fn changed(h: Seq<Frame>, start: int, qs: Sites, y: bool, dg: bool) -> bool {
    let end = start + width_of(qs, y);
    &&& 1 <= start && end <= h.len()
    &&& actions(h).subrange(start, end) == schedule(seq![], qs, y, dg)
}

spec fn window(h: Seq<Frame>, start: int, qs: Sites, ms: Seq<MeasurementResult>, y: bool) -> bool {
    let j = start + width_of(qs, y);
    &&& chain(h)
    &&& changed(h, start, qs, y, false)
    &&& reports(h, j, qs, ms)
    &&& changed(h, j + qs.len(), qs, y, true)
    &&& distinct(qs)
    &&& sites_ok(qs, h[start-1].a.n)
}

spec fn end(start: int, qs: Sites, y: bool) -> int {
    start + 2*width_of(qs, y) + qs.len()
}

// The numerator is computed solely from the original ket and X or Y.
// No tableau or rotated-basis value occurs in this definition.
spec fn weight_at(f: Ket, n: int, y: bool, q: int, b: bool) -> real {
    norm(on(f, q, Op::Project(axis(y), b)), n) / norm(f, n)
}

proof fn commute(f: Ket, qs: Sites, ms: Seq<MeasurementResult>, y: bool, k: int)
    requires distinct(qs), 0 <= k <= qs.len() == ms.len(),
    ensures
        change(projected(f, qs, ms, y, k), qs, y, false) ==
            sample::projected(change(f, qs, y, false), qs, ms, k),
    decreases k,
{
    hide(change); hide(on); hide(project);
    if k > 0 {
        commute(f, qs, ms, y, k-1);
        layers::transport(projected(f, qs, ms, y, k-1), qs, y, k-1, ms[k-1].outcome);
    }
}

proof fn prefix_state(h: Seq<Frame>, start: int, qs: Sites, ms: Seq<MeasurementResult>,
    y: bool, f: Ket, k: int)
    requires
        window(h, start, qs, ms, y), represents(h[start-1].a, f), 0 <= k <= qs.len(),
    ensures ({
        let n = h[start-1].a.n;
        let j = start + width_of(qs, y);
        let g = projected(f, qs, ms, y, k);
        &&& 1 <= j && j+k <= h.len() && h[j+k-1].a.n == n
        &&& represents(h[j+k-1].a, change(g, qs, y, false))
        &&& norm(g, n) > 0real
        &&& sample::likelihood(ms, k) == norm(g, n) / norm(f, n)
        &&& sample::likelihood(ms, k) > 0real
    }),
{
    hide(change); hide(projected); hide(sample::projected); hide(represents);
    let n = h[start-1].a.n;
    let j = start + width_of(qs, y);
    let g = projected(f, qs, ms, y, k);
    history::rotate(h, start, qs, y, false, f);
    sample::sequence(h, j, qs, ms, change(f, qs, y, false), k);
    commute(f, qs, ms, y, k);
    layers::isometry(f, qs, n, y);
    layers::isometry(g, qs, n, y);
    reveal(represents);
}

// For every prefix, including those with deterministic correlations,
// identify both probabilities in the basis of the input register.
proof fn conditional(h: Seq<Frame>, start: int, qs: Sites, ms: Seq<MeasurementResult>,
    y: bool, f: Ket, k: int, b: bool)
    requires window(h, start, qs, ms, y), represents(h[start-1].a, f), 0 <= k < qs.len(),
    ensures ({
        let n = h[start-1].a.n;
        let g = projected(f, qs, ms, y, k);
        &&& norm(g, n) > 0real
        &&& weight_at(g, n, y, qs[k].0 as int, b) == probability(ms[k], b)
    }),
{
    hide(change); hide(projected); hide(on); hide(project); hide(represents);
    let n = h[start-1].a.n;
    let j = start + width_of(qs, y);
    let g = projected(f, qs, ms, y, k);
    let q = qs[k].0 as int;
    prefix_state(h, start, qs, ms, y, f, k);
    assert(h[j+k].effect == Effect::Read(q, ms[k]));
    sample::frame(h, j+k, q, ms[k]);
    let v = change(g, qs, y, false);
    measurement(h[j+k-1].a, h[j+k].a, q, ms[k], v);
    assert(born(v, n, q, b) == probability(ms[k], b));
    layers::transport(g, qs, y, k, b);
    layers::isometry(g, qs, n, y);
    layers::isometry(on(g, q, Op::Project(axis(y), b)), qs, n, y);
}

// The actual frame *after* the undo rotation represents exactly
// P_last ... P_first f. The joint weight is its squared norm ratio.
proof fn collapse_batch(h: Seq<Frame>, start: int, qs: Sites, ms: Seq<MeasurementResult>, y: bool, f: Ket)
    requires window(h, start, qs, ms, y), represents(h[start-1].a, f),
    ensures ({
        let n = h[start-1].a.n;
        let g = projected(f, qs, ms, y, qs.len() as int);
        let t = h[end(start, qs, y)-1].a;
        &&& end(start, qs, y) <= h.len() && t.n == n && sound(t)
        &&& represents(t, g)
        &&& sample::likelihood(ms, ms.len() as int) == norm(g, n) / norm(f, n)
        &&& sample::likelihood(ms, ms.len() as int) > 0real
        &&& forall|v: Ket| #[trigger] represents(t, v) ==> ray::same_ray(v, g, n)
    }),
{
    hide(change); hide(projected); hide(represents); hide(sample::likelihood);
    let g = projected(f, qs, ms, y, qs.len() as int);
    let t = h[end(start, qs, y)-1].a;
    prefix_state(h, start, qs, ms, y, f, qs.len() as int);
    history::rotate(h, start + width_of(qs, y) + qs.len(), qs, y, true, change(g, qs, y, false));
    layers::restore(g, qs, y);
    assert forall|v: Ket| #[trigger] represents(t, v) implies ray::same_ray(v, g, t.n) by {
        ray::unique(t, v, g);
    }
}

} // verus!
