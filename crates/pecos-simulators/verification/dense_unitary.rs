// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Exact local unitaries of the primitive sequences checked at dispatch.
//! Use Z[i] numerators and one denominator sqrt(2)^k per matrix.
use super::*;

verus! {

type Gaussian = (int, int);
type Vector = (Gaussian, Gaussian, Gaussian, Gaussian);
type Matrix = (Vector, Vector, Vector, Vector);

struct Scaled {
    m: Matrix,
    k: int,
}

spec fn plus(a: Gaussian, b: Gaussian) -> Gaussian { (a.0+b.0, a.1+b.1) }
spec fn conj(a: Gaussian) -> Gaussian { (a.0, -a.1) }
spec fn times(a: Gaussian, b: Gaussian) -> Gaussian {
    (a.0*b.0 - a.1*b.1, a.0*b.1 + a.1*b.0)
}

spec fn dot(a: Vector, b: Vector) -> Gaussian {
    plus(plus(times(a.0, b.0), times(a.1, b.1)), plus(times(a.2, b.2), times(a.3, b.3)))
}

spec fn transpose(a: Matrix) -> Matrix {
    ((a.0.0, a.1.0, a.2.0, a.3.0), (a.0.1, a.1.1, a.2.1, a.3.1),
     (a.0.2, a.1.2, a.2.2, a.3.2), (a.0.3, a.1.3, a.2.3, a.3.3))
}

spec fn products(row: Vector, cols: Matrix) -> Vector {
    (dot(row, cols.0), dot(row, cols.1), dot(row, cols.2), dot(row, cols.3))
}

spec fn mul(a: Scaled, b: Scaled) -> Scaled {
    let cols = transpose(b.m);
    Scaled {
        m: (products(a.m.0, cols), products(a.m.1, cols),
            products(a.m.2, cols), products(a.m.3, cols)),
        k: a.k + b.k,
    }
}

spec fn conjugate(v: Vector) -> Vector {
    (conj(v.0), conj(v.1), conj(v.2), conj(v.3))
}

spec fn adjoint(a: Scaled) -> Scaled {
    let m = transpose(a.m);
    Scaled { m: (conjugate(m.0), conjugate(m.1), conjugate(m.2), conjugate(m.3)), k: a.k }
}

spec fn pow2(n: int) -> int
    decreases n,
{
    if n <= 0 { 1 } else { 2 * pow2(n-1) }
}

spec fn scale_row(c: Gaussian, v: Vector) -> Vector {
    (times(c, v.0), times(c, v.1), times(c, v.2), times(c, v.3))
}

spec fn scale(c: Gaussian, m: Matrix) -> Matrix {
    (scale_row(c, m.0), scale_row(c, m.1), scale_row(c, m.2), scale_row(c, m.3))
}

// Equal parities leave the same residual sqrt(2). Cross-multiply
// the remaining powers of two, including the normalization of H.
spec fn equal(a: Scaled, b: Scaled) -> bool {
    a.k >= 0 && b.k >= 0 && a.k % 2 == b.k % 2 &&
        scale((pow2(b.k/2), 0), a.m) == scale((pow2(a.k/2), 0), b.m)
}

// U tensor I for the high bit, I tensor U for the low bit.
spec fn embed(q: int, a: Gaussian, b: Gaussian, c: Gaussian, d: Gaussian, k: int) -> Scaled {
    let o = (0int, 0int);
    Scaled { k, m: if q == 0 {
        ((a,o,b,o), (o,a,o,b), (c,o,d,o), (o,c,o,d))
    } else {
        ((a,b,o,o), (c,d,o,o), (o,o,a,b), (o,o,c,d))
    } }
}

spec fn id() -> Scaled { embed(0, (1,0), (0,0), (0,0), (1,0), 0) }

// exp(i*pi*e/4) times the identity. Odd eighth turns carry sqrt(2).
spec fn scalar(e: int) -> Scaled {
    let c: Gaussian = match (e % 8) as u8 {
        0 => (1,0), 1 => (1,1), 2 => (0,1), 3 => (-1,1),
        4 => (-1,0), 5 => (-1,-1), 6 => (0,-1), _ => (1,-1),
    };
    Scaled { m: scale(c, id().m), k: e % 2 }
}

// Only local singleton operations have a denotation here. In
// particular no unknown operation or measurement becomes identity.
spec fn primitive(e: Effect) -> Option<Scaled> {
    let o = (0int, 0int);
    let p = (1int, 0int);
    let n = (-1int, 0int);
    let i = (0int, 1int);
    let j = (0int, -1int);
    match e {
        Effect::Unitary(Gate::H(q)) if q.len() == 1 && q[0].0 < 2 =>
            Some(embed(q[0].0 as int, p, p, p, n, 1)),
        Effect::Unitary(Gate::S(q, dg)) if 0 <= q < 2 =>
            Some(embed(q, p, o, o, if dg { j } else { i }, 0)),
        Effect::Unitary(Gate::Pauli(q, x, z)) if 0 <= q < 2 && (x || z) =>
            Some(if x && z { embed(q, o, j, i, o, 0) }
                else if x { embed(q, o, p, p, o, 0) }
                else { embed(q, p, o, o, n, 0) }),
        Effect::Unitary(Gate::Cz(q, t)) if (q == 0 && t == 1) || (q == 1 && t == 0) =>
            Some(Scaled { k: 0, m: ((p,o,o,o),(o,p,o,o),(o,o,p,o),(o,o,o,n)) }),
        Effect::Cx(ps) if ps == seq![(QubitId(0), QubitId(1))] =>
            Some(Scaled { k: 0, m: ((p,o,o,o),(o,p,o,o),(o,o,o,p),(o,o,p,o)) }),
        Effect::Cx(ps) if ps == seq![(QubitId(1), QubitId(0))] =>
            Some(Scaled { k: 0, m: ((p,o,o,o),(o,o,o,p),(o,o,p,o),(o,p,o,o)) }),
        _ => None,
    }
}

spec fn evaluate(t: Seq<Effect>, k: int) -> Option<Scaled>
    decreases k,
{
    if k == 0 { Some(id()) }
    else if k < 0 || k > t.len() { None }
    else {
        match (primitive(t[k-1]), evaluate(t, k-1)) {
            (Some(last), Some(prev)) => Some(mul(last, prev)),
            _ => None,
        }
    }
}

spec fn unitary(a: Scaled) -> bool {
    equal(mul(adjoint(a), a), id()) && equal(mul(a, adjoint(a)), id())
}

// Interpret a two-site row in the simulator's X-before-Z convention.
// The sign and imaginary bits give (-1)^minus i^imag independently
// of the support. In particular XZ has no implicit factor of i.
type Signed = (Label, (bool, bool));

spec fn site(q: int, a: Site) -> Scaled {
    let o = (0int, 0int);
    let p = (1int, 0int);
    let s = if a.z { (-1int, 0int) } else { p };
    if a.x { embed(q, o, s, p, o, 0) } else { embed(q, p, o, o, s, 0) }
}

spec fn pauli(p: Signed) -> Scaled {
    let c: Gaussian = match p.1 {
        (false, false) => (1,0), (false, true) => (0,1),
        (true, false) => (-1,0), (true, true) => (0,-1),
    };
    Scaled { k: 0, m: scale(c, mul(site(0, p.0[0]), site(1, p.0[1])).m) }
}

spec fn replay(t: Seq<Effect>, k: int, p: Signed) -> Signed
    decreases k,
{
    if k <= 0 { p } else {
        let prev = replay(t, k-1, p);
        match t[k-1] {
            Effect::Unitary(g) => (act(g, prev.0), signed(g, prev.0, prev.1)),
            Effect::Cx(ps) => (batch::actions(prev.0, ps, ps.len() as int), prev.1),
            _ => (seq![], (false, false)),
        }
    }
}

spec fn conjugates(t: Seq<Effect>, u: Scaled, p: Signed) -> bool {
    let image = replay(t, t.len() as int, p);
    &&& image.0.len() == 2
    &&& equal(mul(u, pauli(p)), mul(pauli(image), u))
}

spec fn input(i: int) -> Signed {
    (seq![Site { x: i % 2 == 1, z: i / 2 % 2 == 1 },
          Site { x: i / 4 % 2 == 1, z: i / 8 % 2 == 1 }],
        (i / 16 % 2 == 1, i / 32 % 2 == 1))
}

spec fn all_inputs(t: Seq<Effect>, u: Scaled, k: int) -> bool
    decreases k,
{
    k <= 0 || (conjugates(t, u, input(k-1)) && all_inputs(t, u, k-1))
}

spec fn implements(t: Seq<Effect>, eighths: int, target: Scaled) -> bool {
    match evaluate(t, t.len() as int) {
        Some(raw) => all_inputs(t, target, 64) && unitary(target) && unitary(scalar(eighths)) &&
            equal(mul(scalar(eighths), raw), target),
        None => false,
    }
}

// Turn the exact finite calculation into an assertion about arbitrary
// rows, including all four phases and non-Hermitian Paulis.
proof fn select_input(t: Seq<Effect>, u: Scaled, k: int, i: int)
    requires 0 <= i < k, all_inputs(t, u, k),
    ensures conjugates(t, u, input(i)),
    decreases k,
{
    hide(conjugates);
    if i < k-1 { select_input(t, u, k-1, i); }
}

proof fn encode(p: Signed) -> (i: int)
    requires p.0.len() == 2,
    ensures 0 <= i < 64, input(i) == p,
{
    let a = p.0[0];
    let b = p.0[1];
    let index = (a.x as int) + 2*(a.z as int) + 4*(b.x as int) + 8*(b.z as int)
        + 16*(p.1.0 as int) + 32*(p.1.1 as int);
    assert(index / 32 == p.1.1 as int);
    assert(index / 16 == p.1.0 as int + 2*(index / 32));
    assert(index / 8 == b.z as int + 2*(index / 16));
    assert(index / 4 == b.x as int + 2*(index / 8));
    assert(index / 2 == a.z as int + 2*(index / 4));
    assert(index == a.x as int + 2*(index / 2));
    assert(input(index).0[0] == a);
    assert(input(index).0[1] == b);
    assert(input(index).0 =~= p.0);
    assert(input(index) == p);
    index
}

proof fn every_row(t: Seq<Effect>, u: Scaled, p: Signed)
    requires p.0.len() == 2, all_inputs(t, u, 64),
    ensures conjugates(t, u, p),
{
    hide(conjugates);
    hide(all_inputs);
    let index = encode(p);
    select_input(t, u, 64, index);
}

spec fn generator(a: State, i: int, dual: bool) -> Signed {
    (row(tableau(a), i, dual), phase(group(a, dual), i))
}

spec fn unitary_trace(t: Seq<Effect>, k: int) -> bool {
    forall|j: int| 0 <= j < k ==> {
        let e = #[trigger] t[j];
        e is Unitary || e is Cx
    }
}

proof fn evaluated(t: Seq<Effect>, k: int)
    requires 0 <= k <= t.len(), evaluate(t, k).is_some(),
    ensures unitary_trace(t, k), evaluate(t, k).unwrap().k >= 0,
    decreases k,
{
    if k > 0 {
        evaluated(t, k-1);
        assert(primitive(t[k-1]).is_some());
        assert(primitive(t[k-1]).unwrap().k >= 0);
        assert forall|j: int| 0 <= j < k implies {
            let e = #[trigger] t[j];
            e is Unitary || e is Cx
        } by { if j == k-1 {} }
    }
}

// Match the interpreter to the actual signed transitions of both row
// families. The local and full-register proofs both exclude reads and resets.
proof fn follow(h: Seq<Frame>, start: int, t: Seq<Effect>, k: int, i: int, dual: bool)
    requires
        chain(h), 1 <= start, start + t.len() <= h.len(), 0 <= k <= t.len(),
        actions(h).subrange(start, start + t.len()) == t, unitary_trace(t, k),
        0 <= i < h[start-1].a.n,
    ensures
        h[start+k-1].a.n == h[start-1].a.n,
        generator(h[start+k-1].a, i, dual) == replay(t, k, generator(h[start-1].a, i, dual)),
    decreases k,
{
    if k > 0 {
        follow(h, start, t, k-1, i, dual);
        let j = start+k-1;
        let a = h[j-1].a;
        let b = h[j].a;
        assert(transition(a, h[j]));
        assert(actions(h)[j] == t[k-1]);
        assert(h[j].effect == t[k-1]);
        match t[k-1] {
            Effect::Unitary(g) => {
                assert(result(g, a, b, h[j].r, h[j].d));
                assert(row(tableau(b), i, dual) == act(g, row(tableau(a), i, dual)));
                assert(phase(group(b, dual), i) ==
                    signed(g, row(tableau(a), i, dual), phase(group(a, dual), i)));
            },
            Effect::Cx(ps) => {
                assert(batch::paired_run(a, b, h[j].r, h[j].d, ps, ps.len() as int));
                assert(row(tableau(b), i, dual) ==
                    batch::actions(row(tableau(a), i, dual), ps, ps.len() as int));
                assert(phase(group(b, dual), i) == phase(group(a, dual), i));
            },
            _ => { assert(false); },
        }
    }
}

// For a local command interval anywhere in a two-qubit history, the
// signed row P' actually produced by the kernels satisfies U P = P' U.
proof fn physical(h: Seq<Frame>, start: int, t: Seq<Effect>, u: Scaled, e: int, i: int, dual: bool)
    requires
        chain(h), 1 <= start, start + t.len() <= h.len(), h[start-1].a.n == 2, 0 <= i < 2,
        actions(h).subrange(start, start + t.len()) == t, implements(t, e, u),
    ensures
        equal(mul(u, pauli(generator(h[start-1].a, i, dual))),
              mul(pauli(generator(h[start+t.len()-1].a, i, dual)), u)),
{
    hide(equal); hide(pauli); hide(mul); hide(unitary);
    evaluated(t, t.len() as int);
    follow(h, start, t, t.len() as int, i, dual);
    every_row(t, u, generator(h[start-1].a, i, dual));
}

} // verus!

// Keep the targets separate from the plans. Each overridden default
// below must implement exactly the same matrix as its DenseStab path.
macro_rules! prove {
    (single { $($one:ident $single_target:ident $phase:expr,)* }
     pair { $($two:ident $pair_target:ident $scalar:expr,)* }) => {
        pub(super) mod turns {
            use super::*;
            verus! {
                $(pub(crate) open spec fn $one() -> int { $phase })*
                $(pub(crate) open spec fn $two() -> int { $scalar })*
            }
        }
        verus! {
            $(
                proof fn $one(t: Seq<Effect>, q: Seq<QubitId>, lane: int)
                    ensures
                        implements(plan::$one(seq![], seq![QubitId(0)]), turns::$one(), target::$single_target()),
                        projection::isolated(q, lane) ==> implements(
                            projection::on_site(q, lane, plan::$one(t, q).skip(t.len() as int)),
                            turns::$one(), target::$single_target()),
                {
                    hide(implements);
                    if projection::isolated(q, lane) { projection::single_word(t, q, lane); }
                    assert(implements(plan::$one(seq![], seq![QubitId(0)]), turns::$one(),
                        target::$single_target())) by (compute_only);
                }
            )*
            $(
                proof fn $two(t: Seq<Effect>, p: Seq<Pair>, lane: int)
                    ensures
                        implements(plan::$two(seq![], seq![(QubitId(0), QubitId(1))]),
                            turns::$two(), target::$pair_target()),
                        projection::disjoint(p, lane) ==> implements(
                            projection::on_pair(p, lane, plan::$two(t, p).skip(t.len() as int)),
                            turns::$two(), target::$pair_target()),
                {
                    hide(implements);
                    if projection::disjoint(p, lane) { projection::pair_word(t, p, lane); }
                    assert(implements(plan::$two(seq![], seq![(QubitId(0), QubitId(1))]),
                        turns::$two(), target::$pair_target())) by (compute_only);
                }
            )*
        }
    };
}

macro_rules! prove_targets {
    (single { $($s:ident $one:ident ($phase:expr, $d:literal) [$aa:tt, $ab:tt, $ba:tt, $bb:tt])* }
     pair { $($p:ident $two:ident ($scalar:expr, $e:literal)
        [$a:tt, $b:tt, $c:tt, $f:tt, $g:tt, $h:tt, $i:tt, $j:tt,
         $k:tt, $l:tt, $m:tt, $n:tt, $o:tt, $r:tt, $u:tt, $v:tt])* }) => {
        mod target {
            use super::*;
            verus! {
                $(pub(super) open spec fn $s() -> Scaled {
                    embed(0, $aa, $ab, $ba, $bb, $d)
                })*
                $(pub(super) open spec fn $p() -> Scaled {
                    Scaled { k: $e, m: (($a,$b,$c,$f), ($g,$h,$i,$j), ($k,$l,$m,$n), ($o,$r,$u,$v)) }
                })*
            }
        }
        prove! {
            single {
                $($one $s $phase,)*
                default_x X 0, default_y Y 2, default_z Z 0, default_szdg SZdg 0,
            }
            pair {
                $($two $p $scalar,)*
                default_cz CZ 0,
            }
        }
    };
}

clifford_matrices!(prove_targets);

// The same tag list drives the local and arbitrary-register corollaries.
#[cfg(pecos_verus_dispatch)]
macro_rules! public_gates {
    ($emit:ident) => {
        $emit!(single, I identity, X x, Y y, Z z, H h, SX sx, SXdg sxdg,
            SY sy, SYdg sydg, SZ sz, SZdg szdg, F f, Fdg fdg);
        $emit!(pair, CX cx, CY cy, CZ cz, SWAP swap, SXX sxx, SXXdg sxxdg,
            SYY syy, SYYdg syydg, SZZ szz, SZZdg szzdg);
    };
}

// Specialize the executor's recorded command interval to the canonical
// two-wire register. Use the public tag itself to select the target, so
// a corresponding error in dispatch and its schedule cannot swap gates.
#[cfg(pecos_verus_dispatch)]
mod dispatch {
    use super::*;
    use commands::{Command, Cut, describes, interval, window};

    verus! {
    pub(super) proof fn extract(h: Seq<Frame>, start: int, end: int, t: Seq<Effect>)
        requires
            1 <= start <= end <= h.len(),
            actions(h.take(end)) == actions(h.take(start)) + t,
        ensures end == start + t.len(), actions(h).subrange(start, end) == t,
    {
        let full = actions(h.take(end));
        assert(end == full.len());
        assert(start == actions(h.take(start)).len());
        assert(end == start + t.len());
        assert(actions(h).take(end) =~= full);
        assert(full.skip(start) =~= t);
        assert(actions(h).subrange(start, end) =~= t);
    }
    } // verus!

    macro_rules! local {
        (single, $($g:tt)*) => { local!(seq![QubitId(0)], seq![QubitId(0)], $($g)*); };
        (pair, $($g:tt)*) => {
            local!(seq![QubitId(0), QubitId(1)], seq![(QubitId(0), QubitId(1))], $($g)*);
        };
        ($qubits:expr, $args:expr, $($tag:ident $method:ident),*) => {
            verus! {
            $(
                proof fn $method(c: Command, h: Seq<Frame>, m: Seq<MeasurementResult>,
                    lo: Cut, hi: Cut, i: int, dual: bool)
                    requires
                        chain(h), window(c, h, m, lo, hi), 1 <= lo.0 <= hi.0 <= h.len(),
                        h[lo.0-1].a.n == 2, 0 <= i < 2,
                        describes(c, GateType::$tag, $qubits),
                    ensures
                        equal(mul(target::$tag(), pauli(generator(h[lo.0-1].a, i, dual))),
                            mul(pauli(generator(h[hi.0-1].a, i, dual)), target::$tag())),
                {
                    hide(equal); hide(pauli); hide(mul); hide(implements);
                    hide(chain); hide(generator); hide(actions); hide(target::$tag);
                    hide(plan::$method);
                    let q = $qubits;
                    interval(c, h, m, lo, hi, GateType::$tag, q);
                    let p = plan::pairs(q);
                    assert(p =~= if q.len() == 1 { seq![] } else { seq![(QubitId(0), QubitId(1))] });
                    let prefix = actions(h.take(lo.0));
                    let t = plan::$method(seq![], $args);
                    assert(plan::$method(prefix, $args) == prefix + t) by {
                        projection::append(prefix, q, p);
                    }
                    extract(h, lo.0, hi.0, t);
                    super::$method(seq![], $args, 0);
                    physical(h, lo.0, t, target::$tag(), turns::$method(), i, dual);
                }
            )*
            }
        };
    }

    public_gates!(local);
}

#[path = "dense_tensor.rs"]
mod tensor;
