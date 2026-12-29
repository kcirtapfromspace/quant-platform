//! What in the accounts deserves a look, and what could be done about it.
//!
//! These are rules about risk, dates and taxes. None of them says where a price goes: in our own
//! replay of 2021 to 2026 no signal for stocks beat equal shares, so there is none here.

use std::collections::HashMap;

use chrono::{Datelike, Days, Months, NaiveDate};
use serde::Serialize;

use super::{Account, Kind, Position};

/// One company may be this much of everything.
const LARGEST_SHARE: f64 = 0.2;
/// Smaller positions than this part of everything change little, whatever happens to them.
const SMALL: f64 = 0.02;
/// So much below what it cost, a position needs a decision.
const DEEP: f64 = -0.2;
/// Smaller losses are not worth an order for the taxes.
const LOSS_WORTH_TAKING: f64 = -200.0;
const DAYS_BEFORE_EXPIRY: i64 = 10;
/// Buying the same thing this many days before or after a sale moves the loss to later.
const DAYS_APART: u64 = 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Why {
    Borrowed,
    Expires,
    TooLarge,
    Losing,
    TaxLoss,
    SoonLongTerm,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Advice {
    pub why: Why,
    pub account: String,
    pub position: Option<i64>,
    /// What it is about, such as a symbol.
    pub name: String,
    pub text: String,
    /// What to be careful about first.
    pub careful: Option<String>,
    /// How much of the position to get out of, if that is the advice.
    pub sell: Option<f64>,
}

/// The most urgent first, and then the one with the most money.
pub fn advice(accounts: &[Account], today: NaiveDate) -> Vec<Advice> {
    let total: f64 = accounts.iter().filter_map(|a| a.value).sum();
    let mut of_company: HashMap<&str, f64> = HashMap::new();
    for position in accounts.iter().flat_map(|a| &a.positions) {
        if position.kind == Kind::Stock {
            *of_company.entry(&position.symbol).or_default() += position.value.unwrap_or(0.0);
        }
    }
    let mut found: Vec<(f64, Advice)> = Vec::new();
    for account in accounts {
        if let Some(cash) = account.cash.filter(|cash| *cash < -1.0) {
            let text = format!(
                "This account borrows {}. That costs interest every day, and after a fall E*TRADE can sell for you.",
                dollars(-cash)
            );
            found.push((
                -cash,
                Advice {
                    why: Why::Borrowed,
                    account: account.id.clone(),
                    position: None,
                    name: account.name.clone(),
                    text,
                    careful: None,
                    sell: None,
                },
            ));
        }
        for held in &account.positions {
            let whole = of_company.get(held.symbol.as_str()).copied().unwrap_or(0.0);
            let about = About {
                accounts,
                account,
                held,
                total,
                whole,
                today,
            };
            let rules = [
                About::expires,
                About::too_large,
                About::loss,
                About::soon_long_term,
            ];
            let size = held.value.unwrap_or(0.0).abs();
            found.extend(
                rules
                    .iter()
                    .filter_map(|rule| rule(&about))
                    .map(|a| (size, a)),
            );
        }
    }
    found.sort_by(|(a, x), (b, y)| x.why.cmp(&y.why).then(b.total_cmp(a)));
    found.into_iter().map(|(_, advice)| advice).collect()
}

/// Whole dollars, such as `$1,234`.
fn dollars(amount: f64) -> String {
    let digits = format!("{:.0}", amount.abs());
    let mut text = String::new();
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            text.push(',');
        }
        text.push(digit);
    }
    format!("${text}")
}

struct About<'a> {
    accounts: &'a [Account],
    account: &'a Account,
    held: &'a Position,
    /// All accounts.
    total: f64,
    /// All of this company, in all accounts.
    whole: f64,
    today: NaiveDate,
}

impl About<'_> {
    fn advice(&self, why: Why, text: String, careful: Option<String>, sell: Option<f64>) -> Advice {
        Advice {
            why,
            account: self.account.id.clone(),
            position: Some(self.held.id),
            name: self.held.name.clone(),
            text,
            careful,
            sell: sell.filter(|_| self.held.kind != Kind::Other),
        }
    }

    fn expires(&self) -> Option<Advice> {
        let option = self.held.option.as_ref()?;
        let days = (option.expires - self.today).num_days();
        if !(0..=DAYS_BEFORE_EXPIRY).contains(&days) {
            return None;
        }
        let when = match days {
            0 => "today".into(),
            1 => "tomorrow".into(),
            days => format!("in {days} days"),
        };
        let text = if self.held.quantity > 0.0 {
            format!(
                "This option expires {when}. Afterwards it is worth nothing, or turns into shares."
            )
        } else {
            format!(
                "This option that you sold expires {when}. You can be made to deliver before that."
            )
        };
        Some(self.advice(Why::Expires, text, None, Some(self.held.quantity.abs())))
    }

    fn too_large(&self) -> Option<Advice> {
        let (value, price) = (self.held.value?, self.held.price?);
        let share = self.whole / self.total;
        if self.held.kind != Kind::Stock
            || value <= 0.0
            || price <= 0.0
            || self.total <= 0.0
            || share <= LARGEST_SHARE
        {
            return None;
        }
        // Each account gives up the same part of what it has.
        let too_much = value * (1.0 - LARGEST_SHARE * self.total / self.whole);
        let sell = (too_much / price).ceil().min(self.held.quantity.floor());
        let text = format!(
            "{} is {:.0}% of all your accounts. One company should not decide so much: {:.0}% is a common limit.",
            self.held.symbol, share * 100.0, LARGEST_SHARE * 100.0
        );
        let taxed = self
            .held
            .gain
            .filter(|gain| self.account.taxable && *gain > 0.0);
        let careful = taxed.map(|_| {
            "Selling with a gain is taxed. Shares held for more than a year are taxed less.".into()
        });
        Some(self.advice(
            Why::TooLarge,
            text,
            careful,
            Some(sell).filter(|s| *s >= 1.0),
        ))
    }

    /// One piece of advice for a loss: for the taxes where it counts, and else when it is deep.
    fn loss(&self) -> Option<Advice> {
        let (gain, cost) = (self.held.gain?, self.held.cost.filter(|c| *c != 0.0)?);
        let part = gain / cost.abs();
        let deep = part <= DEEP && self.held.value?.abs() >= SMALL * self.total;
        let for_taxes = self.account.taxable && gain <= LOSS_WORTH_TAKING;
        if !deep && !for_taxes {
            return None;
        }
        let all = Some(self.held.quantity.abs());
        let down = format!(
            "{:.0}% below what it cost, a loss of {}",
            -part * 100.0,
            dollars(-gain)
        );
        if !for_taxes {
            let text =
                format!("It is {down}. Would you buy it today? If not, sell it, or set a stop.");
            return Some(self.advice(Why::Losing, text, None, all));
        }
        let text = format!(
            "It is {down}. Sold by 31 December, the loss lowers your taxes for {}: against gains without a limit, and up to $3,000 a year against other income.",
            self.today.year()
        );
        let since = self.today - Days::new(DAYS_APART);
        let same = |p: &&Position| p.symbol == self.held.symbol;
        let everywhere = self.accounts.iter().flat_map(|a| &a.positions).filter(same);
        let bought = everywhere
            .flat_map(|p| &p.lots)
            .map(|l| l.bought)
            .filter(|day| *day >= since)
            .max();
        let careful = match bought {
            Some(day) => format!(
                "You bought {} on {day}. With a purchase less than 30 days before or after the sale, the loss does not count now.",
                self.held.symbol
            ),
            None => format!(
                "Do not buy {} again for 30 days, in any account, or the loss does not count now.",
                self.held.symbol
            ),
        };
        Some(self.advice(
            if deep { Why::Losing } else { Why::TaxLoss },
            text,
            Some(careful),
            all,
        ))
    }

    fn soon_long_term(&self) -> Option<Advice> {
        if !self.account.taxable || self.held.quantity <= 0.0 {
            return None;
        }
        // Taxed less from the day after a year has gone by.
        let turns =
            |bought: NaiveDate| Some(bought.checked_add_months(Months::new(12))? + Days::new(1));
        let soon = self.held.lots.iter().filter_map(|lot| {
            let day = turns(lot.bought)?;
            let gain = lot.gain.filter(|gain| *gain >= -LOSS_WORTH_TAKING)?;
            (day > self.today && day <= self.today + Days::new(DAYS_APART)).then_some((day, gain))
        });
        let (day, gain) = soon.min_by_key(|(day, _)| *day)?;
        let text = format!(
            "A part with a gain of {} is held for more than a year from {day} on, and is then taxed less. If you want to sell it, wait until then.",
            dollars(gain)
        );
        Some(self.advice(Why::SoonLongTerm, text, None, None))
    }
}

#[cfg(test)]
mod tests;
