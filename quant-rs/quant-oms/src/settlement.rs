//! Checked arithmetic in a common unit, with no implicit rounding. Verus
//! checks this very file. Ordinary Cargo builds omit only the contracts and
//! proofs. The binary64 adapter and its boundary tests live in accounting.rs.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// A buy costs gross plus commission. A sale credits gross less commission.
/// The simulator charges less than 100% and does not model fee-only debts.
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        result.is_some() == (if buy { gross + fee <= u128::MAX } else { fee <= gross }),
        result matches Some(net) ==> net_correct(gross as int, fee as int, buy, net as int),
))]
pub fn net_amount(gross: u128, fee: u128, buy: bool) -> Option<u128> {
    if buy {
        if fee > u128::MAX - gross {
            return None;
        }
        Some(gross + fee)
    } else if fee <= gross {
        Some(gross - fee)
    } else {
        None
    }
}

/// A posting either preserves the exact cash equation or fails atomically.
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        result.is_some() == (if buy { net <= cash } else { cash + net <= u128::MAX }),
        result matches Some(after) ==> posting_correct(cash as int, net as int, buy, after as int),
))]
pub fn post_amount(cash: u128, net: u128, buy: bool) -> Option<u128> {
    if buy {
        if net > cash {
            return None;
        }
        Some(cash - net)
    } else if net <= u128::MAX - cash {
        Some(cash + net)
    } else {
        None
    }
}

/// Keep rounding within budget without erasing or reversing a posting.
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures result == rounding_correct(
        before as int, exact as int, rounded as int, tolerance as int
    ),
))]
pub fn accepts_rounding(before: u128, exact: u128, rounded: u128, tolerance: u128) -> bool {
    let difference = rounded.abs_diff(exact);
    if difference > tolerance {
        false
    } else if exact < before {
        rounded < before
    } else if exact > before {
        rounded > before
    } else {
        rounded == before
    }
}

/// The broker reports a cumulative quantity. An unchanged quantity can carry
/// a new terminal status, but it must never generate another position change.
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        result.is_some() == (prior <= reported && reported <= requested),
        result matches Some(delta) ==> prior + delta == reported && prior + delta <= requested,
        result matches Some(delta) ==> (delta == 0 <==> reported == prior),
))]
pub fn fill_delta(prior: u128, reported: u128, requested: u128) -> Option<u128> {
    if prior > reported || reported > requested {
        None
    } else {
        Some(reported - prior)
    }
}

/// Individual fill callbacks carry increments, unlike cumulative reports.
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        result.is_some() == (added > 0 && prior + added <= requested),
        result matches Some(total) ==> total == prior + added && prior < total && total <= requested,
))]
pub fn add_fill(prior: u128, added: u128, requested: u128) -> Option<u128> {
    if prior > requested || added == 0 || added > requested - prior {
        None
    } else {
        Some(prior + added)
    }
}

#[cfg(verus_keep_ghost)]
verus! {
    pub open spec fn net_correct(gross: int, fee: int, buy: bool, net: int) -> bool {
        if buy { net == gross + fee } else { net + fee == gross }
    }

    pub open spec fn posting_correct(before: int, net: int, buy: bool, after: int) -> bool {
        if buy { after + net == before } else { after == before + net }
    }

    pub open spec fn rounding_correct(before: int, exact: int, rounded: int, budget: int) -> bool {
        &&& exact - budget <= rounded <= exact + budget
        &&& (exact < before <==> rounded < before)
        &&& (exact > before <==> rounded > before)
    }

    // Net and final cash are rounded separately. Express all amounts in
    // a common unit before applying this bound. The bridge that chooses
    // units for a binary64 operation is tested separately in accounting.rs.
    pub proof fn rounded_fill_bound(before: int, gross: int, fee: int, buy: bool,
                                   exact_net: int, net: int, exact_after: int, after: int,
                                   net_budget: int, post_budget: int)
        requires
            net_correct(gross, fee, buy, exact_net),
            rounding_correct(gross, exact_net, net, net_budget),
            posting_correct(before, net, buy, exact_after),
            rounding_correct(before, exact_after, after, post_budget),
        ensures ({
            let ideal = before + (if buy { -gross } else { gross }) - fee;
            let budget = net_budget + post_budget;
            ideal - budget <= after <= ideal + budget
        }),
    {}

    // A history contains completed postings, each in the same exact unit.
    // The predicates below are the actual postconditions of net_amount and
    // post_amount. A rejected leg cannot contribute to this history.
    pub struct Leg {
        pub gross: u128,
        pub fee: u128,
        pub buy: bool,
        pub net: u128,
        pub after: u128,
    }

    pub open spec fn balance(initial: u128, legs: Seq<Leg>) -> int {
        if legs.len() == 0 { initial as int } else { legs.last().after as int }
    }

    pub open spec fn posted(initial: u128, legs: Seq<Leg>) -> bool
        decreases legs.len()
    {
        if legs.len() == 0 {
            true
        } else {
            let l = legs.last();
            let prior = legs.drop_last();
            posted(initial, prior)
            && net_correct(l.gross as int, l.fee as int, l.buy, l.net as int)
            && posting_correct(balance(initial, prior), l.net as int, l.buy, l.after as int)
        }
    }

    pub open spec fn cash_flow(legs: Seq<Leg>) -> int
        decreases legs.len()
    {
        if legs.len() == 0 {
            0
        } else {
            let l = legs.last();
            cash_flow(legs.drop_last())
                + (if l.buy { -(l.gross as int) } else { l.gross as int }) - l.fee
        }
    }

    /// Inductive conservation for an arbitrary finite sequence of successful
    /// postings. The specification uses unbounded integers for the running sum.
    pub proof fn cash_conservation(initial: u128, legs: Seq<Leg>)
        requires posted(initial, legs),
        ensures balance(initial, legs) == initial + cash_flow(legs),
        decreases legs.len()
    {
        if legs.len() != 0 {
            cash_conservation(initial, legs.drop_last());
        }
    }

    /// Induction step for any prefix of a single order, including a replay.
    pub proof fn cumulative_conservation(start: u128, applied: int,
                                         prior: u128, delta: u128, reported: u128, requested: u128)
        requires
            applied >= 0,
            start + applied == prior,
            prior + delta == reported,
            reported <= requested,
        ensures
            start + (applied + delta) == reported,
            applied + delta <= requested - start,
            reported == prior ==> applied + delta == applied,
    {}
}
