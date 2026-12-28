//! Finds out whether the owner put money into a wallet or took some out, from what the wallet had at
//! two looks. Prices play no part in it: both looks are counted at the prices of the second one.

use serde::{Deserialize, Serialize};

/// Dollars. What the network and GMX take for a trade is less than this, and so is what they pay
/// back later. A smaller amount that comes or goes counts as gain or loss.
const FEES: f64 = 1.0;
/// The most that a trade costs, as a part of what is traded.
const COSTS: f64 = 0.05;
/// How far GMX's price for a trade can be from the one here, as a part of the position. A look
/// comes up to a minute after the trade.
const SLIPS: f64 = 0.01;

/// What a wallet had at one look.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Seen {
    /// Every token that was asked about, also those of which there was nothing.
    pub tokens: Vec<Token>,
    pub positions: Vec<Position>,
    /// Dollars in orders that GMX has not carried out yet.
    pub waiting: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Token {
    pub name: String,
    pub amount: f64,
    pub price: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Position {
    pub id: String,
    pub long: bool,
    pub size: f64,
    pub entry: f64,
    pub price: f64,
    pub deposit: f64,
    pub deposit_price: f64,
}

impl Position {
    /// What is left of it at these prices. It cannot owe anything.
    fn worth(&self, price: f64, deposit_price: f64) -> f64 {
        let rise = self.size / self.entry * price - self.size;
        let gain = if self.long { rise } else { -rise };
        (self.deposit * deposit_price + gain).max(0.0)
    }

    fn is_as(&self, other: &Self) -> bool {
        (self.size, self.deposit) == (other.size, other.deposit)
    }
}

impl Seen {
    /// Whether both have the same, whatever it costs.
    pub fn has_as_much_as(&self, other: &Self) -> bool {
        let tokens = (self.tokens.iter()).zip(&other.tokens);
        let positions = (self.positions.iter()).zip(&other.positions);
        self.waiting == other.waiting
            && self.tokens.len() == other.tokens.len()
            && self.positions.len() == other.positions.len()
            && tokens
                .into_iter()
                .all(|(a, b)| (&a.name, a.amount) == (&b.name, b.amount))
            && positions
                .into_iter()
                .all(|(a, b)| a.id == b.id && a.is_as(b))
    }
}

/// Dollars that came in between two looks. Negative: they went out. None if trades, prices and fees
/// explain everything.
pub fn moved(before: &Seen, now: &Seen) -> Option<f64> {
    // Tokens: what came and what went, each at its price of now.
    let (mut came, mut went) = (0.0, 0.0);
    // Tokens that were not asked about before, and those that are no longer asked about. They
    // change the value that is counted, and are neither a gain nor a loss.
    let mut counted = 0.0;
    let mut change = |dollars: f64| {
        if dollars > 0.0 {
            came += dollars;
        } else {
            went -= dollars;
        }
    };
    for token in &now.tokens {
        match before.tokens.iter().find(|t| t.name == token.name) {
            Some(had) => change((token.amount - had.amount) * token.price),
            None => counted += token.amount * token.price,
        }
    }
    for had in &before.tokens {
        if !now.tokens.iter().any(|t| t.name == had.name) {
            counted -= had.amount * had.price;
        }
    }

    // Positions and orders: what went into them, and how large those are that changed.
    let (mut put_in, mut traded) = (now.waiting - before.waiting, 0.0);
    for position in &now.positions {
        let worth = position.worth(position.price, position.deposit_price);
        match before.positions.iter().find(|p| p.id == position.id) {
            Some(had) if had.is_as(position) => {}
            Some(had) => {
                put_in += worth - had.worth(position.price, position.deposit_price);
                traded += (position.size - had.size).abs();
            }
            None => {
                put_in += worth;
                traded += position.size;
            }
        }
    }
    for had in &before.positions {
        if !now.positions.iter().any(|p| p.id == had.id) {
            put_in -= had.worth(had.price, had.deposit_price);
            traded += had.size;
        }
    }

    let net = came - went;
    let unsure = FEES + SLIPS * traded + COSTS * put_in.abs();
    let amount = if put_in < 0.0 {
        // Money came out of a position, or was lost in it. Only what the wallet got beyond that
        // came from outside, and only what it has less of went outside.
        if net < 0.0 {
            net
        } else {
            (net + put_in).max(0.0)
        }
    } else {
        net + put_in
    };
    // One token was changed for another. That costs something, and nothing came or went.
    let swapped = COSTS * came.min(went);
    let is_sure = amount.abs() > unsure + swapped;
    let amount = counted + if is_sure { amount } else { 0.0 };
    (amount != 0.0).then_some(amount)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token(name: &str, amount: f64, price: f64) -> Token {
        Token {
            name: name.into(),
            amount,
            price,
        }
    }

    /// Some ether and dollars, with ether at this price.
    fn wallet(ether: f64, dollars: f64, price: f64) -> Seen {
        Seen {
            tokens: vec![token("ETH", ether, price), token("USDC", dollars, 1.0)],
            ..Seen::default()
        }
    }

    /// Ten times $50, bought at $2,000.
    fn position(price: f64) -> Position {
        Position {
            id: "one".into(),
            long: true,
            size: 500.0,
            entry: 2_000.0,
            price,
            deposit: 50.0,
            deposit_price: 1.0,
        }
    }

    fn with(position: Position, seen: Seen) -> Seen {
        Seen {
            positions: vec![position],
            ..seen
        }
    }

    #[test]
    fn a_price_that_moves_is_no_money_that_moves() {
        let before = wallet(1.0, 100.0, 2_000.0);
        assert_eq!(moved(&before, &wallet(1.0, 100.0, 1_500.0)), None);
        let held = with(position(2_000.0), before);
        let later = with(position(1_900.0), wallet(1.0, 100.0, 1_900.0));
        assert_eq!(moved(&held, &later), None);
    }

    #[test]
    fn money_that_comes_and_goes_is_seen_at_the_price_of_now() {
        let before = wallet(1.0, 100.0, 2_000.0);
        assert_eq!(moved(&before, &wallet(1.0, 350.0, 2_100.0)), Some(250.0));
        assert_eq!(moved(&before, &wallet(1.0, 40.0, 2_100.0)), Some(-60.0));
        assert_eq!(moved(&before, &wallet(1.5, 100.0, 2_100.0)), Some(1_050.0));
        // All of it at once.
        assert_eq!(moved(&before, &wallet(0.0, 0.0, 2_000.0)), Some(-2_100.0));
    }

    #[test]
    fn a_swap_and_a_fee_are_no_money_that_moves() {
        let before = wallet(1.0, 100.0, 2_000.0);
        // Half an ether for $995 of the $1,000 that it is worth.
        assert_eq!(moved(&before, &wallet(0.5, 1_095.0, 2_000.0)), None);
        assert_eq!(moved(&before, &wallet(0.9999, 100.0, 2_000.0)), None);
    }

    #[test]
    fn money_that_goes_into_a_position_and_comes_back_stays_the_owners() {
        let before = wallet(0.1, 100.0, 2_000.0);
        let mut ordered = wallet(0.0999, 50.0, 2_000.0);
        ordered.waiting = 50.0;
        assert_eq!(moved(&before, &ordered), None);
        let mut opened = position(2_000.0);
        opened.deposit = 49.7;
        let open = with(opened, wallet(0.0999, 50.0, 2_000.0));
        assert_eq!(moved(&ordered, &open), None);
        assert_eq!(moved(&before, &open), None);
        // Closed at a gain of $25, less what it costs. The price has moved on since.
        let mut up = open.clone();
        up.positions[0].price = 2_100.0;
        let closed = wallet(0.0999, 50.0 + 74.4, 2_104.0);
        assert_eq!(moved(&up, &closed), None);
        // Closed by GMX with nothing left, while the price is already back.
        assert_eq!(moved(&open, &wallet(0.0999, 50.0, 2_000.0)), None);
    }

    #[test]
    fn money_that_moves_together_with_a_trade_is_seen_too() {
        let before = wallet(0.1, 100.0, 2_000.0);
        // $50 into a position, and $200 from outside.
        let after = with(position(2_000.0), wallet(0.1, 250.0, 2_000.0));
        assert_eq!(moved(&before, &after), Some(200.0));
        // The position is closed, and everything is sent away before the next look.
        assert_eq!(moved(&after, &wallet(0.1, 0.0, 2_000.0)), Some(-250.0));
    }

    #[test]
    fn a_token_that_is_counted_from_now_on_is_no_gain() {
        let before = wallet(1.0, 100.0, 2_000.0);
        let mut after = before.clone();
        after.tokens.push(token("AAVE", 3.0, 100.0));
        assert_eq!(moved(&before, &after), Some(300.0));
        assert_eq!(moved(&after, &before), Some(-300.0));
        after.tokens[2].amount = 0.0;
        assert_eq!(moved(&before, &after), None);
    }
}
