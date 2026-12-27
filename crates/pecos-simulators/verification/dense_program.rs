// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Compile a circuit independently of the execution history. Each
//! instruction either acts unitarily or produces exactly one result.
use super::*;

verus! {

pub(super) open spec fn had(q: Sites) -> Script {
    seq![Instruction::Block(plan::h(seq![], q))]
}

pub(super) open spec fn prepare(q: Sites, show: bool) -> Script {
    compose::batch_reads(q, show) + seq![Instruction::Correct(q)]
}

pub(super) open spec fn command(c: commands::Command) -> Script {
    let g = commands::tag(c);
    let q = commands::operands(c);
    match g {
        GateType::PZ | GateType::QAlloc => prepare(q, false),
        GateType::PX => prepare(q, false) + had(q),
        GateType::MPZ => prepare(q, true),
        GateType::MZ | GateType::MeasureFree => compose::batch_reads(q, true),
        GateType::MX => had(q) + compose::batch_reads(q, true) + had(q),
        _ => seq![Instruction::Block(commands::expansion(g, q, plan::pairs(q), seq![]).unwrap())],
    }
}

pub(super) open spec fn program(c: Seq<commands::Command>, k: int) -> Script
    decreases k,
{
    if k <= 0 { seq![] } else { program(c, k-1) + command(c[k-1]) }
}

proof fn constructors()
    ensures
        forall|t: Word, e: Effect| gates_only(t) && unit(e) ==> #[trigger] gates_only(t.push(e)),
        forall|t: Word, q: Sites, k: Kind| gates_only(t) ==> #[trigger] gates_only(plan::single(t, q, k)),
        forall|t: Word, p: Seq<Pair>| gates_only(t) ==> #[trigger] gates_only(plan::cz(t, p)),
{
    assert forall|t: Word, e: Effect| gates_only(t) && unit(e) implies #[trigger] gates_only(t.push(e)) by {
        assert forall|j:int| 0 <= j < t.len()+1 implies unit(#[trigger] t.push(e)[j]) by {
            if j < t.len() { assert(unit(t[j])); }
        }
    }
    assert forall|t: Word, q: Sites, k: Kind| gates_only(t) implies #[trigger] gates_only(plan::single(t, q, k)) by {
        let w = plan::single(t, q, k);
        assert forall|j:int| 0 <= j < w.len() implies unit(#[trigger] w[j]) by {
            if j < t.len() { assert(unit(t[j])); }
        }
    }
    assert forall|t: Word, p: Seq<Pair>| gates_only(t) implies #[trigger] gates_only(plan::cz(t, p)) by {
        let w = plan::cz(t, p);
        assert forall|j:int| 0 <= j < w.len() implies unit(#[trigger] w[j]) by {
            if j < t.len() { assert(unit(t[j])); }
        }
    }
}

pub(super) proof fn corrections_only(q: Sites)
    ensures gates_only(plan::x(seq![], q)),
{
    constructors();
    assert(gates_only(seq![]));
}

// Separate closure under gate constructors from the command match.
// This keeps the large decompositions independent of the incoming trace.
proof fn blocks(q: Sites, p: Seq<Pair>)
    ensures
        gates_only(plan::identity(seq![], q)), gates_only(plan::h(seq![], q)),
        gates_only(plan::x(seq![], q)), gates_only(plan::y(seq![], q)), gates_only(plan::z(seq![], q)),
        gates_only(plan::sx(seq![], q)), gates_only(plan::sxdg(seq![], q)),
        gates_only(plan::sy(seq![], q)), gates_only(plan::sydg(seq![], q)),
        gates_only(plan::sz(seq![], q)), gates_only(plan::szdg(seq![], q)),
        gates_only(plan::f(seq![], q)), gates_only(plan::fdg(seq![], q)),
        gates_only(plan::cx(seq![], p)), gates_only(plan::cy(seq![], p)),
        gates_only(plan::cz(seq![], p)), gates_only(plan::swap(seq![], p)),
        gates_only(plan::sxx(seq![], p)), gates_only(plan::sxxdg(seq![], p)),
        gates_only(plan::syy(seq![], p)), gates_only(plan::syydg(seq![], p)),
        gates_only(plan::szz(seq![], p)), gates_only(plan::szzdg(seq![], p)),
{
    constructors();
    assert(gates_only(seq![]));
}

pub(super) proof fn expand(g: GateType, t: Word, u: Word, q: Sites, p: Seq<Pair>)
    requires
        commands::fixed(g), commands::scheduled(g, q, p, t, u),
        !matches!(g, GateType::PZ | GateType::QAlloc | GateType::PX | GateType::MPZ |
            GateType::MZ | GateType::MX | GateType::MeasureFree),
    ensures ({
        let w = commands::expansion(g, q, p, seq![]);
        &&& w is Some && u == t+w.unwrap() && gates_only(w.unwrap())
    }),
{
    projection::append(t, q, p);
    blocks(q, p);
}

} // verus!
