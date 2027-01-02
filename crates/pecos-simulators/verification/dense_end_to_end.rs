// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! From any valid incoming state through all extracted command bodies.
//! Predictions use only the initial ket, commands, size and high bits.
use super::*;

verus! {

pub(super) type Circuit = Seq<commands::Command>;

pub(super) struct Run {
    pub(super) frames: Seq<Frame>,
    pub(super) offset: int,
    pub(super) results: Log,
}

pub(super) open spec fn script(c: Circuit) -> Script {
    compile::program(c, c.len() as int)
}

// Structural executor postcondition with a fixed input state. There
// are no assumptions on the output ket or on probabilities.
pub(super) open spec fn recorded_run(c: Circuit, n: int, f: Ket, t: Bits, r: Run) -> bool {
    let h = r.frames;
    &&& chain(h) && 1 <= r.offset <= h.len()
    &&& aligned(h[r.offset-1], n, start(f, t))
    &&& exists|cuts: Seq<commands::Cut>| #[trigger] commands::ordered(
        c, h, r.results, cuts, c.len() as int, r.offset)
}

pub(super) open spec fn posterior(a: State, f: Ket, n: int) -> bool {
    &&& a.n == n && sound(a) && represents(a, f)
    &&& forall|x: Bits, y: Bits| x.len() == y.len() == n ==>
        #[trigger] post::density(a, x, y) == post::rho(f, n, x, y)
}

pub(super) proof fn predict(c: Circuit, n: int, f: Ket, t: Bits, r: Run)
    requires commands::supported(c), recorded_run(c, n, f, t, r),
    ensures
        certified(script(c), n, start(f, t)), norm(f, n) > 0real,
        ({
            let a = execute(script(c), n, start(f, t));
            &&& a.state.reported == r.results && a.state.memory == seq![]
            &&& a.bits == bits(r.frames.last().tape)
            &&& weighted(n, norm(f, n), a.state) && norm(a.state.ket, n) > 0real
            &&& posterior(r.frames.last().a, a.state.ket, n)
        }),
{
    let h = r.frames;
    let m = r.results;
    let k = c.len() as int;
    let cuts = choose|u: Seq<commands::Cut>| commands::ordered(c, h, m, u, k, r.offset);
    executor::circuit(c, h, m, cuts, n, start(f, t), r.offset, k);
    assert(m.take(cuts[k].1) =~= m);
    ratio(norm(f, n), norm(f, n));
    product(script(c), n, norm(f, n), start(f, t));
    let g = execute(script(c), n, start(f, t)).state.ket;
    assert forall|x: Bits, y: Bits| x.len() == y.len() == n implies
        #[trigger] post::density(h.last().a, x, y) == post::rho(g, n, x, y) by {
        post::well_defined(h.last().a, g, x, y);
    }
}

pub(super) open spec fn correct(c: Circuit, n: int, f: Ket, t: Bits, offset: int, sim: Machine, m: Log) -> bool {
    let a = execute(script(c), n, start(f, t));
    &&& recorded_run(c, n, f, t, Run { frames: sim.history@, offset, results: m })
    &&& a.state.reported == m && a.bits == bits(sim.choices@)
    &&& weighted(n, norm(f, n), a.state) && norm(a.state.ket, n) > 0real
    &&& posterior(sim.model(), a.state.ket, n)
}

proof fn bind(c: Circuit, before: Machine, after: Machine, m: Log, f: Ket)
    requires
        before.ready(), preserves(before, after), represents(before.model(), f),
        commands::supported(c), commands::completed(c, before, after, m),
    ensures correct(c, before.num_qubits as int, f, bits(before.choices@),
        before.history@.len() as int, after, m),
{
    let h = after.history@;
    let offset = before.history@.len() as int;
    let t = bits(before.choices@);
    let r = Run { frames: h, offset, results: m };
    let u = choose|u: Seq<commands::Cut>| commands::ordered(c, h, m, u, c.len() as int, offset);
    assert(commands::ordered(c, r.frames, r.results, u, c.len() as int, r.offset));
    assert(h[offset-1] == before.history@.last());
    assert(recorded_run(c, before.num_qubits as int, f, t, r));
    predict(c, before.num_qubits as int, f, t, r);
}

// CircuitExecutor::run continues from the supplied simulator.
pub(super) fn run(sim: &mut Machine, c: &[commands::Command]) -> (res: Result<Vec<MeasurementResult>, ()>)
    requires
        old(sim).ready(), commands::validated(c@), commands::supported(c@),
        commands::fits(c@, old(sim).num_qubits as int),
    ensures
        res.is_ok(), preserves(*old(sim), *final(sim)),
        exists|f: Ket| #[trigger] represents(old(sim).model(), f),
        forall|f: Ket| #[trigger] represents(old(sim).model(), f) ==>
            correct(c@, old(sim).num_qubits as int, f, bits(old(sim).choices@),
                old(sim).history@.len() as int, *final(sim), res.unwrap()@),
{
    let r = commands::run(sim, c);
    proof {
        exist::exists_ket(old(sim).model());
        assert forall|f: Ket| #[trigger] represents(old(sim).model(), f) implies
            correct(c@, old(sim).num_qubits as int, f, bits(old(sim).choices@),
                old(sim).history@.len() as int, *sim, r.unwrap()@) by {
            bind(c@, *old(sim), *sim, r.unwrap()@, f);
        }
    }
    r
}

fn run_from_reset(sim: &mut Machine, c: &[commands::Command]) -> (res: Result<Vec<MeasurementResult>, ()>)
    requires
        old(sim).buffers(), commands::validated(c@), commands::supported(c@),
        commands::fits(c@, old(sim).num_qubits as int),
    ensures
        res.is_ok(), final(sim).ready(), final(sim).num_qubits == old(sim).num_qubits,
        norm(ground(), old(sim).num_qubits as int) == 1real,
        correct(c@, old(sim).num_qubits as int, ground(), bits(old(sim).choices@), 1, *final(sim), res.unwrap()@),
{
    sim.reset();
    proof { gates::reset(sim.history@[0]); }
    run(sim, c)
}
} // verus!
