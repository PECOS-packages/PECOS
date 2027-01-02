// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! One unnormalized complex state vector along a complete circuit branch.
//!
//! Start with end_to_end::run for a single execution and ensemble::joint_law
//! for the distribution of visible results and conditional final states.
//! ensemble::witness::complete constructs the required family of runs.
//! trajectory::trajectory also works for any window of primitive effects.
use super::*;

#[cfg(pecos_verus_dispatch)]
#[path = "dense_adaptive.rs"]
mod adaptive;

#[cfg(pecos_verus_dispatch)]
#[path = "dense_ensemble.rs"]
mod ensemble;

#[cfg(pecos_verus_dispatch)]
#[path = "dense_end_to_end.rs"]
mod end_to_end;

#[path = "dense_distribution.rs"]
mod distribution;

#[cfg(pecos_verus_dispatch)]
#[path = "dense_execute.rs"]
mod executor;

#[cfg(pecos_verus_dispatch)]
#[path = "dense_program.rs"]
mod compile;

#[path = "dense_paths.rs"]
mod compose;

#[path = "dense_trajectory.rs"]
mod trajectory;

#[path = "dense_state_gates.rs"]
mod gates;

#[path = "dense_monomial.rs"]
mod mono;

verus! {

// All gates except H permute basis strings with a fourth-root phase.
// The permutation is its own inverse, including for controlled X.
spec fn perm(g: Gate, x: Bits) -> Bits {
    match g {
        Gate::Pauli(q, true, _) => toggle(x, q),
        Gate::Cx(c, t) => if x[c] { toggle(x, t) } else { x },
        _ => x,
    }
}

spec fn coeff(g: Gate, x: Bits) -> Phase {
    match g {
        Gate::Pauli(q, a, b) => (b && x[q], a && b),
        Gate::Cz(c, t) => (x[c] && x[t], false),
        Gate::S(q, dg) => (x[q] && dg, x[q]),
        _ => (false, false),
    }
}

spec fn apply(f: Ket, g: Gate) -> Ket {
    match g {
        Gate::H(qs) => layer(f, qs, Op::H(false)),
        _ => |r: Bits| {
            let x = perm(g, r);
            turn(coeff(g, x), f(x))
        },
    }
}

spec fn cxs(f: Ket, ps: Seq<Pair>, k: int) -> Ket
    decreases k,
{
    if k <= 0 { f } else { apply(cxs(f, ps, k-1), batch::gate(ps, k-1)) }
}

spec fn advance(f: Ket, e: Effect) -> Ket {
    match e {
        Effect::Unitary(g) => apply(f, g),
        Effect::Cx(ps) => cxs(f, ps, ps.len() as int),
        Effect::Read(q, m) => project(f, q, m.outcome),
        Effect::Start => f,
    }
}

// The state-vector interpreter has no tableau inputs. Keep the ket
// unnormalized so its squared norm records the weight of this path.
spec fn evolve(f: Ket, w: Word, k: int) -> Ket
    decreases k,
{
    if k <= 0 { f } else { advance(evolve(f, w, k-1), w[k-1]) }
}

spec fn ground() -> Ket {
    |x: Bits| if forall|i: int| 0 <= i < x.len() ==> !#[trigger] x[i] {
        (1real, 0real)
    } else { zero() }
}

spec fn unit(e: Effect) -> bool { e is Unitary || e is Cx }

spec fn gates_only(w: Word) -> bool {
    forall|i: int| 0 <= i < w.len() ==> unit(#[trigger] w[i])
}

type Log = Seq<MeasurementResult>;
type Script = Seq<Instruction>;

type Condition = Option<(usize, bool)>;

enum Instruction {
    Test(Condition), // latch the guard for the entire command
    Store(Option<usize>), // commit a public result, then clear the guard
    Block(Word),
    Read(int, bool), // site, visible to caller
    Correct(Sites),  // X on the ones from the immediately preceding reads
}

struct Branch {
    ket: Ket,
    log: Log,
    reported: Log,
    memory: Bits,
    enabled: bool,
}

struct Cursor {
    state: Branch,
    bits: Bits,
}

spec fn bits(words: Seq<u32>) -> Bits {
    Seq::new(words.len(), |i: int| high(words[i]))
}

spec fn start(f: Ket, t: Bits) -> Cursor {
    Cursor { state: Branch { ket: f, log: seq![], reported: seq![], memory: seq![], enabled: true }, bits: t }
}

spec fn aligned(h: Frame, n: int, s: Cursor) -> bool {
    &&& h.a.n == n && sound(h.a) && represents(h.a, s.state.ket)
    &&& bits(h.tape) == s.bits && s.state.enabled
}

spec fn block(i: Instruction, log: Log) -> Word {
    match i {
        Instruction::Block(w) => w,
        Instruction::Correct(q) => {
            let m = log.skip(log.len()-q.len());
            plan::x(seq![], corrections(q, m, q.len() as int))
        },
        _ => seq![],
    }
}

// Use only vector norms to decide whether the outcome is forced.
// No tableau, recorded outcomes or determinism flags enter this test.
spec fn possible(f: Ket, n: int, q: int, v: bool) -> bool {
    norm(project(f, q, v), n) > 0real
}

spec fn active_read(i: Instruction, b: Branch) -> bool {
    b.enabled && i is Read
}

spec fn enabled(test: Condition, memory: Bits) -> bool {
    match test {
        Some((j, v)) => memory[j as int] == v,
        None => true,
    }
}

spec fn random_read(i: Instruction, n: int, b: Branch) -> bool {
    match i {
        Instruction::Read(q, _) => b.enabled && possible(b.ket, n, q, false) && possible(b.ket, n, q, true),
        _ => false,
    }
}

spec fn force(i: Instruction, n: int, b: Branch, v: bool) -> Branch {
    match i {
        Instruction::Test(test) => Branch { enabled: enabled(test, b.memory), ..b },
        Instruction::Store(dest) => {
            let memory = match dest {
                Some(j) if b.enabled => b.memory.update(j as int, b.reported.last().outcome),
                _ => b.memory,
            };
            Branch { memory, enabled: true, ..b }
        },
        _ if !b.enabled => b,
        Instruction::Read(q, show) => {
            let m = MeasurementResult { outcome: v, is_deterministic: !random_read(i, n, b) };
            Branch { ket: project(b.ket, q, v), log: b.log.push(m),
                reported: if show { b.reported.push(m) } else { b.reported }, ..b }
        },
        _ => {
            let w = block(i, b.log);
            Branch { ket: evolve(b.ket, w, w.len() as int), ..b }
        },
    }
}

spec fn fixed_value(i: Instruction, n: int, b: Branch) -> bool {
    match i {
        Instruction::Read(q, _) => b.enabled && possible(b.ket, n, q, true),
        _ => false,
    }
}

spec fn tick_step(i: Instruction, n: int, s: Cursor) -> Cursor {
    let draw = random_read(i, n, s.state);
    let coin = s.bits.len() > 0 && s.bits.last();
    let v = if draw { coin } else { fixed_value(i, n, s.state) };
    Cursor { state: force(i, n, s.state, v),
        bits: if draw && s.bits.len() > 0 { s.bits.drop_last() } else { s.bits } }
}

spec fn execute(p: Script, n: int, s: Cursor) -> Cursor
    decreases p.len(),
{
    if p.len() == 0 { s } else { execute(p.skip(1), n, tick_step(p[0], n, s)) }
}

// Local facts proved at the executed instruction. The ensemble proof
// uses these for both successors, including impossible projections.
spec fn balanced(i: Instruction, n: int, b: Branch) -> bool {
    let d = norm(b.ket, n);
    let l = norm(force(i, n, b, false).ket, n);
    let r = norm(force(i, n, b, true).ket, n);
    &&& d > 0real
    &&& if random_read(i, n, b) {
        l == r && l+r == d
    } else if active_read(i, b) {
        if fixed_value(i, n, b) { l == 0real && r == d } else { l == d && r == 0real }
    } else { l == d }
}

spec fn certified(p: Script, n: int, s: Cursor) -> bool
    decreases p.len(),
{
    if p.len() == 0 { norm(s.state.ket, n) > 0real } else {
        balanced(p[0], n, s.state) && certified(p.skip(1), n, tick_step(p[0], n, s))
    }
}

spec fn segment(p: Script, n: int, s: Cursor, last: Frame) -> bool {
    &&& certified(p, n, s) && aligned(last, n, execute(p, n, s))
    &&& execute(p, n, s).state.memory == s.state.memory
}

spec fn weighted(n: int, d: real, b: Branch) -> bool {
    norm(b.ket, n) / d == sample::likelihood(b.log, b.log.len() as int)
}

#[verifier::nonlinear]
proof fn half_weight(x: real, y: real, d: real)
    requires d > 0real, y+y == x,
    ensures y/d == (x/d)*(1real/2real),
{}

proof fn product(p: Script, n: int, d: real, s: Cursor)
    requires d > 0real, certified(p, n, s), weighted(n, d, s.state),
    ensures weighted(n, d, execute(p, n, s).state), norm(execute(p, n, s).state.ket, n) > 0real,
    decreases p.len(),
{
    if p.len() > 0 {
        let i = p[0];
        let a = tick_step(i, n, s);
        if active_read(i, s.state) {
            let k = s.state.log.len() as int;
            let m = a.state.log[k];
            assert(a.state.log == s.state.log.push(m));
            assert(a.state.log.take(k) =~= s.state.log);
            likelihood_prefix(a.state.log, s.state.log, k);
            if !m.is_deterministic {
                half_weight(norm(s.state.ket, n), norm(a.state.ket, n), d);
            }
            assert(sample::likelihood(a.state.log, k+1) ==
                sample::likelihood(s.state.log, k)*probability(m, m.outcome));
        }
        assert(weighted(n, d, a.state));
        product(p.skip(1), n, d, a);
    }
}

proof fn likelihood_prefix(u: Log, v: Log, k: int)
    requires 0 <= k <= v.len() <= u.len(), u.take(v.len() as int) == v,
    ensures sample::likelihood(u, k) == sample::likelihood(v, k),
    decreases k,
{
    if k > 0 {
        likelihood_prefix(u, v, k-1);
        assert(u[k-1] == v[k-1]);
    }
}

} // verus!
