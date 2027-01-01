//! How large the positions of the rule are, next to what the wallet has.
//!
//! The owner sets it, from 1 (nothing is borrowed) to [`MOST`]. Rising prices are plain coins as far
//! as the wallet's money goes, because those cost nothing to hold and nobody can close them. Only
//! what is larger than the wallet is a position on GMX, as all bets on falling prices are.
//!
//! The rule and its numbers were tested outside of this repository with prices of 2020 to 2026. In
//! them 1.5 was worth it, and from 3 on the wallet reached its loss limit in nearly every year.

use anyhow::{ensure, Result};
use quant_strategy::{
    coins::COINS,
    hourly::{wallet_is_far, wallet_is_off},
};

use super::{bets, Seen, Trader};
use crate::{
    book::Book,
    gmx::{Position, WORST_PRICE_TO_OPEN},
};

/// GMX itself would allow more.
pub const MOST: f64 = 25.0;
/// A position is this many times as large as the dollars behind it, once anything is borrowed. So
/// most of the money stays in coins, which GMX cannot close.
const TIMES: f64 = 10.0;
/// And more than the wallet as a whole, or it could not pay for what is behind them.
const TIMES_OF_ALL: f64 = 1.1;
/// In dollars. GMX closes a position with less than this behind it, however small it is.
const ALWAYS_BEHIND: f64 = 1.0;
/// A position with this many times more borrowed than the owner lets it now is closed.
const TOO_MANY: f64 = 1.5;
/// The same for one that was opened with borrowed money, once nothing may be borrowed any more. What
/// it costs to open and to hold may be missing.
const NOTHING_BORROWED: f64 = 1.05;
/// What is opened stays this much below the largest that it may become, because prices move until
/// GMX does it, and its keepers and the network want some ten cents for each order.
const BELOW_THE_MOST: f64 = 0.98;
/// In dollars. What GMX's keepers and the network take at least for an opening and its stop. That makes
/// the wallet smaller, and what it may have many times as much.
const COSTS_OF_ORDERS: f64 = 0.30;
/// GMX's fees to open and to close a position, of its size. The wallet's value loses both at once, and
/// what an opening may pay more than the price too. The more it may borrow, the more that makes of what
/// is allowed.
const FEES: f64 = 0.001;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leverage(f64);

/// What the rule wants of one coin, in dollars.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Wanted {
    /// As plain coins.
    pub coin: f64,
    /// On GMX. Negative for a bet on a falling price.
    pub bet: f64,
    /// The largest bet, whichever way, that may be opened or added to. More would be a larger multiple
    /// of the wallet than the owner allows, because of what it still has of the other coin.
    pub most: f64,
    /// The same for its coins.
    pub most_coins: f64,
    /// Whether the coins, or the bet, are far enough from that to pay for a trade.
    pub coin_is_off: bool,
    pub bet_is_off: bool,
}

impl Wanted {
    /// How large a bet may be after an order that opens it or adds to it. `up` is 1 for a rising price
    /// and -1 for a falling one.
    pub fn may_become(&self, up: f64) -> f64 {
        (self.bet * up).clamp(0.0, self.most * BELOW_THE_MOST)
    }
}

impl Leverage {
    /// What nobody can have set is nothing borrowed.
    pub fn of(times: Option<f64>) -> Self {
        Self(
            times
                .filter(|times| Self::is_allowed(*times))
                .unwrap_or(1.0),
        )
    }

    pub fn is_allowed(times: f64) -> bool {
        (1.0..=MOST).contains(&times)
    }

    pub fn number(self) -> f64 {
        self.0
    }

    pub fn borrows(self) -> bool {
        self.0 > 1.0
    }

    fn times(self) -> f64 {
        if self.borrows() {
            TIMES.max(TIMES_OF_ALL * self.0)
        } else {
            1.0
        }
    }

    /// The dollars behind a position of this size. Without borrowed money, as many as it is large.
    pub fn behind(self, size: f64) -> f64 {
        if self.borrows() && size > 0.0 {
            size / self.times() + ALWAYS_BEHIND
        } else {
            size
        }
    }

    /// The largest position for these dollars.
    pub fn size_for(self, dollars: f64) -> f64 {
        if self.borrows() {
            ((dollars - ALWAYS_BEHIND) * self.times()).max(0.0)
        } else {
            dollars
        }
    }

    /// Whether more is borrowed for a position than the owner lets it now, because the owner let it
    /// borrow more when it was opened.
    pub fn is_too_little(self, behind: f64, size: f64) -> bool {
        size > behind * self.times() * TOO_MANY
    }

    /// The same for a position that is there. `borrowed` says whether an order for it ever did.
    pub fn lets_stay(self, position: &Position, borrowed: bool) -> bool {
        let pays_back = !self.borrows() && still_borrows(position, borrowed);
        !pays_back && !self.is_too_little(position.behind(), position.size)
    }

    /// Splits what the rule wants into coins and bets. `shares` are of the wallet without borrowed
    /// money, and `free` is what the wallet has for them, in dollars.
    fn split(self, shares: [f64; COINS.len()], free: f64) -> [(f64, f64); COINS.len()] {
        let sizes = shares.map(|share| share * self.0 * free);
        let all_coins = sizes.map(|size| (size.max(0.0), size.min(0.0)));
        if !self.borrows() {
            return all_coins;
        }
        let falling: f64 = (sizes.iter())
            .map(|size| self.behind((-size).max(0.0)))
            .sum();
        let rising: f64 = sizes.iter().map(|size| size.max(0.0)).sum();
        let room = (free - falling - bets::FREE).max(0.0);
        if rising <= room {
            return all_coins;
        }
        // One dollar less in coins is as many more on GMX as it can carry there.
        let count = sizes.iter().filter(|size| **size > 0.0).count() as f64;
        let on_gmx = (rising - room + count * ALWAYS_BEHIND) / (1.0 - 1.0 / self.times());
        let in_coins = room - count * ALWAYS_BEHIND - on_gmx / self.times();
        let in_coins = (in_coins / rising).max(0.0);
        let on_gmx = (on_gmx / rising).min(1.0 - in_coins);
        all_coins.map(|(rising, falling)| (rising * in_coins, rising * on_gmx + falling))
    }
}

/// Whether something is still borrowed for a position that an order with borrowed money opened or made
/// larger.
pub(super) fn still_borrows(position: &Position, borrowed: bool) -> bool {
    borrowed && position.size > position.behind() * NOTHING_BORROWED
}

/// After the owner has changed the leverage it follows to this part of it, once.
const ADJUSTS_BY: f64 = 0.05;
/// With borrowed money, coins or a bet that are this near to what is wanted stay as they are. Every
/// order costs something, so a little less is wanted after it. Without this it would never end.
const NEAR: f64 = 0.05;

impl Seen {
    /// What the last decision wants of each coin. Coins of a moment are not the rule's own, so their
    /// money is not free.
    pub(super) fn wants(&self, book: &Book) -> Result<[Wanted; COINS.len()]> {
        let (leverage, adjusts) = (book.leverage()?, book.adjusts()?);
        let targets = book.targets()?;
        // Nothing of a coin that it has not decided about.
        let shares = COINS.map(|symbol| {
            let target = targets.iter().find(|target| target.symbol == symbol);
            target.map_or(0.0, |target| target.share)
        });
        let value = self.value();
        let free = if leverage.borrows() {
            let apart = |coin| self.in_coin(coin) - self.in_coin_by_the_rule(coin);
            value - (0..COINS.len()).map(apart).sum::<f64>()
        } else {
            value
        };
        let split = leverage.split(shares, free);
        // Compared as if nothing was borrowed, so it trades as often as then.
        let all = free * leverage.0;
        let held = |coin: usize| self.in_coin_by_the_rule(coin);
        let on_gmx = |coin: usize| self.bets.per_dollar(coin) * self.prices[coin];
        let has_bets = (0..COINS.len()).any(|coin| on_gmx(coin) != 0.0);
        // A purse is for an end too, and offers twice what the network takes now.
        let orders = (self.orders).map_or(0.0, |orders| self.price_of(orders.purse / 2));
        let orders = orders.max(COSTS_OF_ORDERS) * leverage.0;
        // All positions, with the coins that it will still buy.
        let altogether: f64 = (0..COINS.len())
            .map(|coin| held(coin).max(split[coin].0) + on_gmx(coin).abs())
            .sum();
        Ok(std::array::from_fn(|coin| {
            let ((coins, bet), (held, on_gmx)) = (split[coin], (held(coin), on_gmx(coin)));
            let has = held + on_gmx;
            // A short that is too small to be opened in any other hour is not opened in this one.
            let is_small = on_gmx == 0.0 && shares[coin] < 0.0 && !wallet_is_far(shares[coin], 0.0);
            // Less leverage does not leave them above the new limit for being near enough each.
            let is_over = adjusts && leverage.borrows() && altogether > all * 1.02;
            let (too_many, too_much) =
                (is_over && held > coins, is_over && on_gmx.abs() > bet.abs());
            let is_far = adjusts && (shares[coin] - has / all).abs() > ADJUSTS_BY;
            let follows = (is_far || too_many || too_much) && !is_small;
            if !leverage.borrows() {
                let (rising, falling) = (shares[coin].max(0.0), shares[coin].min(0.0));
                // A short that has lost is larger than what is left of its dollars. Nothing is bought
                // on top of that which makes all of them together more than the wallet.

                let most = |has: f64| {
                    if has_bets {
                        (all - altogether + has).max(0.0)
                    } else {
                        f64::INFINITY
                    }
                };
                return Wanted {
                    coin: coins,
                    bet,
                    most: most(on_gmx.abs()),
                    most_coins: most(held.max(coins)),
                    coin_is_off: follows || wallet_is_off(rising, held / all),
                    bet_is_off: follows || wallet_is_off(falling, on_gmx / all),
                };
            }
            let coin_is_off = wallet_is_off(coins / all, held / all);
            let turns = shares[coin] * has <= 0.0 && has.abs() >= bets::SMALLEST_BET;
            let is_off = follows || turns || wallet_is_far(shares[coin], has / all);
            let is_near =
                |wanted: f64, has: f64| (wanted - has).abs() <= NEAR * wanted.abs().max(has.abs());
            Wanted {
                coin: coins,
                bet,
                most: (all - altogether + on_gmx.abs() - orders).max(0.0)
                    / (1.0 + leverage.0 * (FEES + WORST_PRICE_TO_OPEN)),
                most_coins: (all - altogether + held.max(coins)).max(0.0),
                coin_is_off: (is_off && (too_many || !is_near(coins, held))) || coin_is_off,
                bet_is_off: !is_small
                    && ((is_off && (too_much || !is_near(bet, on_gmx)))
                        || wallet_is_far(bet / all, on_gmx / all)),
            }
        }))
    }
}

impl Trader {
    /// How many times as large as the wallet the positions of the rule may be together.
    pub fn set_leverage(&self, times: f64) -> Result<()> {
        ensure!(
            Leverage::is_allowed(times),
            "the leverage is from 1 to {MOST}, and not {times}"
        );
        {
            let mut book = self.book();
            if book.leverage()? == Leverage(times) {
                return Ok(());
            }
            book.set_leverage(times)?;
        }
        tracing::info!("a person set the leverage to {times}");
        self.show_book()?;
        self.hurry.notify_one();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        trader::{Balances, TOKENS},
        uniswap::USDC,
    };

    #[test]
    fn it_splits_as_in_the_research() {
        // Shares, dollars, times, coins, and bets: from the program that tested the rule.
        let known = [
            ([0.6, 0.3], 1000.0, 1.0, [600.0, 300.0], [0.0, 0.0]),
            ([0.6, -0.2], 1000.0, 1.0, [600.0, 0.0], [0.0, -200.0]),
            (
                [0.6, 0.3],
                1000.0,
                1.5,
                [637.0370, 318.5185],
                [262.9630, 131.4815],
            ),
            ([0.3, 0.2], 1000.0, 1.5, [450.0, 300.0], [0.0, 0.0]),
            (
                [0.7, -0.3],
                1000.0,
                2.0,
                [883.3333, 0.0],
                [516.6667, -600.0],
            ),
            ([-0.4, -0.3], 1000.0, 3.0, [0.0, 0.0], [-1200.0, -900.0]),
            ([0.5, 0.5], 1000.0, 10.0, [47.25, 47.25], [4952.75, 4952.75]),
            ([1.0, 0.0], 1000.0, 25.0, [90.1887, 0.0], [24909.8113, 0.0]),
            ([0.9, 0.1], 55.0, 1.5, [41.75, 4.6389], [32.5, 3.6111]),
        ];
        for (shares, dollars, times, coins, bets) in known {
            let split = Leverage(times).split(shares, dollars);
            for coin in 0..COINS.len() {
                let (had, wanted) = (split[coin], (coins[coin], bets[coin]));
                let near = |a: f64, b: f64| (a - b).abs() < 1e-3;
                assert!(
                    near(had.0, wanted.0) && near(had.1, wanted.1),
                    "{times}: {had:?} and not {wanted:?}"
                );
            }
        }
    }

    #[test]
    fn the_wallet_can_pay_for_all_that_it_wants() {
        for times in [1.5, 2.0, 5.0, 10.0, 25.0] {
            for shares in [
                [1.0, 0.0],
                [0.5, 0.5],
                [0.7, -0.3],
                [-0.5, -0.5],
                [0.1, -0.9],
            ] {
                for dollars in [25.0, 55.0, 200.0, 5_000.0] {
                    let leverage = Leverage(times);
                    let split = leverage.split(shares, dollars);
                    let paid: f64 = (split.iter())
                        .map(|(coins, bet)| coins + leverage.behind(bet.abs()))
                        .sum();
                    assert!(
                        paid <= dollars + 1e-6 || paid <= dollars + 5.0 && dollars < 100.0,
                        "{paid} of {dollars} for {shares:?} at {times}"
                    );
                    for (share, (coins, bet)) in shares.iter().zip(split) {
                        let size = coins + bet;
                        assert!(size.abs() <= share.abs() * times * dollars + 1e-6);
                        assert!(size * share >= 0.0);
                    }
                }
            }
        }
    }

    /// What it wants for these shares, when it has these dollars in coins and on GMX, and in cash.
    fn wants(
        times: f64,
        is_new: bool,
        shares: [f64; 2],
        (coins, on_gmx, cash): ([f64; 2], [f64; 2], f64),
    ) -> [Wanted; 2] {
        let folder = tempfile::TempDir::new().unwrap();
        let mut book = Book::open(&folder.path().join("wallet.db")).unwrap();
        let hour = |hour: u32| format!("2027-01-01T{hour:02}:00:00Z").parse().unwrap();
        let shares = [("BTC", shares[0]), ("ETH", shares[1])];
        book.set_leverage(times).unwrap();
        book.decide(hour(1), &shares).unwrap();
        if !is_new {
            book.decide(hour(2), &shares).unwrap();
        }
        let prices = [50_000.0, 2_000.0];
        let has = Balances {
            ether: 0,
            coins: [
                TOKENS[0].units(coins[0] / prices[0]),
                TOKENS[1].units(coins[1] / prices[1]),
            ],
            cash: USDC.units(cash),
            old_cash: 0,
        };
        let mut seen = Seen::new(has, prices);
        let mut bets = String::from("0 0 0 0");
        for (coin, size) in on_gmx.into_iter().enumerate().filter(|bet| bet.1 != 0.0) {
            let (behind, price) = (Leverage(times).behind(size.abs()), prices[coin]);
            let per_dollar = size / price;
            bets += &format!(" {coin} {} 1 {behind} {price} {per_dollar}", size > 0.0);
        }
        seen.bets = bets::Bets::read(&bets).unwrap();
        seen.wants(&book).unwrap()
    }

    #[test]
    fn the_ether_for_fees_opens_no_small_short() {
        for times in [1.0, 1.5] {
            let wanted = wants(times, false, [0.0, -0.1], ([0.0, 2.4], [0.0; 2], 97.6));
            assert!(!wanted[1].bet_is_off, "{times}: {wanted:?}");
            // But a coin that it should not have at all goes, and a large short comes.
            let wanted = wants(times, false, [0.0, -0.3], ([0.0, 50.0], [0.0; 2], 50.0));
            assert!(
                wanted[1].coin_is_off && wanted[1].bet_is_off,
                "{times}: {wanted:?}"
            );
        }
    }

    #[test]
    fn without_leverage_it_decides_as_before_there_was_any() {
        // A fifth is not more than a fifth, however the dollars are rounded.
        for cash in [48.0, 54.91, 100.0, 333.33] {
            let wanted = wants(1.0, false, [0.2, -0.2], ([0.0; 2], [0.0; 2], cash));
            assert!(!wanted[0].coin_is_off && !wanted[1].bet_is_off, "{cash}");
        }
        // Back from more it follows with what it has, and opens no short that it never would.
        let wanted = wants(1.0, true, [0.3, -0.1], ([20.0, 2.4], [0.0; 2], 77.6));
        assert!(wanted[0].coin_is_off && !wanted[1].bet_is_off, "{wanted:?}");
        let wanted = wants(1.0, true, [0.0, -0.3], ([0.0; 2], [0.0, -40.0], 60.0));
        assert!(wanted[1].bet_is_off, "{wanted:?}");
    }

    #[test]
    fn less_leverage_makes_them_smaller_also_when_each_is_near_enough() {
        // Two shorts of $80 in a wallet of $100, after the owner went from 2 to 1.5.
        for (dollars, cash) in [(80.0, 82.0), (78.0, 82.0)] {
            let has = ([0.0; 2], [-dollars, -dollars], cash);
            let new = wants(1.5, true, [-0.5, -0.5], has);
            assert!(new.iter().all(|wanted| wanted.bet_is_off), "{new:?}");
            // In all other hours that is not worth an order.
            let later = wants(1.5, false, [-0.5, -0.5], has);
            assert!(!later.iter().any(|wanted| wanted.bet_is_off), "{later:?}");
        }
    }

    #[test]
    fn without_leverage_nothing_is_bought_on_top_of_a_short_that_has_lost() {
        // The short is $29.50 by now, in a wallet of $45.50, and too near to what it should be to
        // change. The coins may only fill up the rest.
        let has = ([0.0, 2.4], [-29.5, 0.0], 13.6);
        let wanted = wants(1.0, false, [-0.5, 0.5], has);
        assert!(!wanted[0].bet_is_off && wanted[1].coin_is_off, "{wanted:?}");
        assert!((wanted[1].most_coins - 16.0).abs() < 0.01, "{wanted:?}");
        assert!(wanted[0].may_become(-1.0) < 29.5, "{wanted:?}");
    }

    #[test]
    fn less_leverage_sells_coins_too() {
        // $300, after the owner went from 2 to 1.5: $20 too much in coins, which is near enough.
        let behind = Leverage(1.5).behind(225.0);
        let has = (
            [245.0, 2.4],
            [0.0, -225.0],
            (300.0 - 247.4 - behind).max(0.0),
        );
        let new = wants(1.5, true, [0.5, -0.5], has);
        assert!(new[0].coin_is_off, "{new:?}");
        let later = wants(1.5, false, [0.5, -0.5], has);
        assert!(!later[0].coin_is_off, "{later:?}");
    }

    #[test]
    fn what_orders_cost_stays_free_below_the_limit() {
        // The ether is 96% of what all may be together, and near enough to what it should be. Only
        // $1.20 more are allowed, and the orders for a short would cost a part of that many times.
        let has = ([0.0; 2], [0.0, 480.0], 26.0);
        let wanted = wants(10.0, false, [-0.2, 0.8], has);
        let left = wanted[0].may_become(-1.0);
        let without_costs = wanted[0].most + COSTS_OF_ORDERS * 10.0 / (1.0 + 10.0 * FEES);
        assert!(left < without_costs * BELOW_THE_MOST - 2.9, "{wanted:?}");
    }

    #[test]
    fn a_little_stays_free_below_the_limit() {
        let wanted = Wanted {
            bet: -90.0,
            most: 50.0,
            ..Wanted::default()
        };
        assert_eq!(
            (wanted.may_become(-1.0), wanted.may_become(1.0)),
            (49.0, 0.0)
        );
        let wanted = Wanted {
            most: f64::INFINITY,
            ..wanted
        };
        assert_eq!(wanted.may_become(-1.0), 90.0);
    }

    #[test]
    fn what_an_order_costs_asks_for_no_other_order() {
        // Its long on GMX is there, and the coins are not. Fees made the wallet a little smaller.
        for (times, lost) in [(5.0, 0.3), (10.0, 0.3), (25.0, 0.5)] {
            let split = Leverage(times).split([1.0, 0.0], 100.0);
            let cash = 100.0 - lost - Leverage(times).behind(split[0].1);
            for is_new in [true, false] {
                let has = ([0.0; 2], [split[0].1, 0.0], cash);
                let wanted = wants(times, is_new, [1.0, 0.0], has);
                assert!(!wanted[0].bet_is_off, "{times}: {wanted:?}");
            }
        }
        // The coins still come.
        let has = ([0.0; 2], [448.9, 0.0], 53.8);
        assert!(wants(5.0, true, [1.0, 0.0], has)[0].coin_is_off);
    }

    #[test]
    fn all_together_are_never_opened_larger_than_the_owner_allows() {
        // The short is a little larger than wanted, which is not enough to change it.
        let wanted = wants(
            5.0,
            false,
            [-0.35, 0.65],
            ([0.0; 2], [-250.0, 0.0], 100.0 - 26.0),
        );
        assert!(!wanted[0].bet_is_off && wanted[1].bet_is_off, "{wanted:?}");
        assert!(wanted[1].bet > wanted[1].most, "{wanted:?}");
        // Neither do the coins that come after it.
        assert!(wanted[1].most_coins <= 250.0, "{wanted:?}");
        // GMX's fees for it make the wallet smaller, and with it what is allowed.
        let (coins, most) = (wanted[1].coin, wanted[1].most);
        let all = 250.0 + coins + most;
        // GMX may open it at a worse price, too.
        let allowed = 5.0 * (100.0 - most * (FEES + WORST_PRICE_TO_OPEN) - COSTS_OF_ORDERS);
        assert!((all - allowed).abs() < 1e-6, "{all} {allowed}");
        assert_eq!(wanted[1].may_become(1.0), wanted[1].most * BELOW_THE_MOST);
        assert_eq!(wanted[1].may_become(-1.0), 0.0);
        // All of what it wants of the other coin fits into the dollars, but not under the limit.
        let has = ([0.0, 2.4], [-45.0, 0.0], 52.1);
        let wanted = wants(1.5, false, [-0.35, 0.56], has);
        assert!(wanted[1].coin > 50.0 && !wanted[0].bet_is_off, "{wanted:?}");
        assert!((wanted[1].most_coins - 45.0).abs() < 0.1, "{wanted:?}");
        // Without borrowed money the dollars are the only limit, as always.
        let wanted = wants(1.0, false, [-0.5, 0.0], ([0.0; 2], [0.0; 2], 100.0));
        assert_eq!(wanted[0].most, f64::INFINITY);
    }

    #[test]
    fn what_is_behind_a_position_is_the_other_way_round_of_its_size() {
        for times in [1.0, 1.5, 9.0, 25.0] {
            let leverage = Leverage(times);
            for size in [5.0, 60.0, 4_000.0] {
                let behind = leverage.behind(size);
                assert!((leverage.size_for(behind) - size).abs() < 1e-9);
                assert!(!leverage.is_too_little(behind, size));
            }
        }
        assert_eq!(Leverage(1.0).behind(60.0), 60.0);
        assert_eq!(Leverage(1.5).behind(60.0), 7.0);
        assert!((Leverage(25.0).behind(55.0) - 3.0).abs() < 1e-9);
        // Opened at 10 times, and now nothing may be borrowed.
        assert!(Leverage(1.0).is_too_little(7.0, 60.0));
        assert!(Leverage(1.0).size_for(20.0) == 20.0 && Leverage(2.0).size_for(0.5) == 0.0);
    }

    #[test]
    fn only_what_the_owner_can_set_counts() {
        for wrong in [f64::NAN, f64::INFINITY, 0.0, -3.0, 0.99, 25.01] {
            assert_eq!(Leverage::of(Some(wrong)), Leverage(1.0));
        }
        assert_eq!(Leverage::of(None), Leverage(1.0));
        assert_eq!(Leverage::of(Some(25.0)), Leverage(25.0));
    }
}
