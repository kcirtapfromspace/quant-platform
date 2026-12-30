//! Orders: a preview first, and then a yes from the person who saw it.
//!
//! [`Etrade::prepare`] asks E*TRADE what an order would do. [`Etrade::send`] sends exactly that one,
//! once, and only within the time for which E*TRADE's preview is good. There is no other way to an
//! order. Before it sends one it looks at the account again, and it forgets the other previews of
//! that account: they were made for an account without this order. After an unclear answer nothing is
//! sent again: the order could be there already.

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{
    refused, Account, Etrade, Kind, Page, Position, Refused, Rules, Session, Token, Trouble, View,
};

/// E*TRADE's own limit is three minutes.
const TIME_TO_DECIDE: Duration = Duration::from_secs(170);
/// After an unclear answer. By then E*TRADE's list has the order, if there is one.
const TIME_TO_APPEAR: Duration = Duration::from_secs(60);
/// E*TRADE takes parts of a share down to this.
const SMALLEST_PART: f64 = 0.001;
const NOT_LOGGED_IN: &str = "Log in at E*TRADE first";

/// What a person wants to do.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Wish {
    pub account: String,
    #[serde(flatten)]
    pub what: What,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(tag = "what", rename_all = "snake_case")]
pub enum What {
    /// Get out of a position, or of a part of it. Without a limit at whatever the market pays.
    Close {
        position: i64,
        quantity: f64,
        limit: Option<f64>,
    },
    /// Get out of it by itself when the price reaches this.
    Stop {
        position: i64,
        quantity: f64,
        stop: f64,
        /// Otherwise it ends with the trading day.
        keep: bool,
    },
    Buy {
        symbol: String,
        quantity: f64,
        limit: f64,
    },
}

/// What E*TRADE says that an order would do.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Preview {
    /// To say yes with.
    pub id: String,
    /// In milliseconds. After this it needs a new preview.
    pub good_until: i64,
    pub order: Terms,
    /// What it costs or brings, with the commission. Of a market order an estimate.
    pub total: Option<f64>,
    pub commission: Option<f64>,
    /// E*TRADE's own words.
    pub warnings: Vec<String>,
    /// Whether a yes sends it.
    pub can_be_sent: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Action {
    Buy,
    Sell,
    BuyToCover,
    SellClose,
    BuyClose,
}

/// An order as a person reads it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Terms {
    pub name: String,
    pub action: Action,
    pub quantity: f64,
    /// Neither of the two: at the market's price.
    pub limit: Option<f64>,
    pub stop: Option<f64>,
    pub until_cancelled: bool,
}

/// An order that waits at E*TRADE.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpenOrder {
    pub id: i64,
    /// E*TRADE's word, such as `OPEN`.
    pub status: String,
    pub placed_at: Option<i64>,
    pub symbol: String,
    pub is_option: bool,
    /// Which option. `None` also when E*TRADE did not say.
    #[serde(default)]
    pub option: Option<super::Terms>,
    /// E*TRADE's word, such as `SELL`.
    pub action: String,
    pub quantity: f64,
    pub filled: f64,
    pub limit: Option<f64>,
    pub stop: Option<f64>,
    pub until_cancelled: bool,
}

/// What came of a yes.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Sent {
    pub order: Option<i64>,
    pub warnings: Vec<String>,
    /// The accounts afterwards.
    pub view: View,
}

/// A preview that waits for a yes.
pub(super) struct Prepared {
    account: String,
    what: What,
    draft: Draft,
    content: Value,
    previews: Value,
    at: Instant,
}

/// An order before E*TRADE has seen it.
#[derive(Debug, PartialEq)]
struct Draft {
    terms: Terms,
    product: Value,
    is_option: bool,
}

impl Etrade {
    /// Asks E*TRADE what an order would do. Nothing is sent to the market.
    pub async fn prepare(&self, wish: Wish) -> Result<Preview, Refused> {
        let mut session = self.session.lock().await;
        if session.unclear.contains_key(&wish.account) {
            self.look_for_an_order(&mut session, &wish.account).await?;
        }
        self.look_if_old(&mut session).await;
        session
            .prepared
            .retain(|_, p| p.at.elapsed() < TIME_TO_DECIDE);
        let account = session.view.accounts.iter().find(|a| a.id == wish.account);
        let account = account.ok_or_else(|| Refused("This account is not there".into()))?;
        let draft = draft(&wish.what, account, &self.rules)?;
        let key = session.keys.get(&wish.account).cloned();
        let (Some(token), Some(key)) = (&session.token, key) else {
            return Err(Refused(NOT_LOGGED_IN.into()));
        };
        let id = uuid::Uuid::new_v4().simple().to_string();
        // E*TRADE takes 20 characters, and refuses a second order with the same ones.
        let content = draft.content(&id[..20]);
        let body = json!({ "PreviewOrderRequest": content });
        let page = Page::Preview {
            account: &key,
            body: &body,
        };
        let text = self.ask(page, Some(token)).await.map_err(told)?;
        let answer = read(&text).ok_or_else(|| {
            Refused("E*TRADE sent a preview that this program cannot read. Nothing was sent".into())
        })?;
        let answer = &answer["PreviewOrderResponse"];
        let orders = many(&answer["Order"]);
        let previews: Vec<_> = many(&answer["PreviewIds"])
            .iter()
            .filter_map(|p| whole(&p["previewId"]))
            .map(|id| json!({ "previewId": id }))
            .collect();
        let ([order], false) = (&orders[..], previews.is_empty()) else {
            return Err(Refused(
                "E*TRADE sent no preview of this order. Nothing was sent".into(),
            ));
        };
        let mut warnings = messages(answer);
        warnings.extend(messages(order));
        if !draft.is_what(order) {
            // The sandbox answers every question with the same made-up order.
            if !self.is_practice() {
                return Err(Refused(
                    "E*TRADE's preview is about another order than the one you asked for. Nothing was sent".into(),
                ));
            }
            warnings.push("The sandbox previews a made-up order, and not this one".into());
        }
        let good_until = chrono::Utc::now().timestamp_millis() + TIME_TO_DECIDE.as_millis() as i64;
        let preview = Preview {
            id: id.clone(),
            good_until,
            order: draft.terms.clone(),
            total: number(&order["estimatedTotalAmount"]).or(number(&answer["totalOrderValue"])),
            commission: number(&order["estimatedCommission"]),
            warnings,
            can_be_sent: self.rules.sends_orders,
        };
        let prepared = Prepared {
            account: wish.account,
            what: wish.what,
            draft,
            content,
            previews: previews.into(),
            at: Instant::now(),
        };
        session.prepared.insert(id, prepared);
        Ok(preview)
    }

    /// Sends the order of a preview. Works once for each.
    pub async fn send(&self, id: &str) -> Result<Sent, Refused> {
        if !self.rules.sends_orders {
            return Err(Refused(
                "Sending orders is switched off. Nothing was sent".into(),
            ));
        }
        let mut session = self.session.lock().await;
        // Taken out before anything is sent: a second press finds nothing.
        let prepared = session.prepared.remove(id);
        let Some(prepared) = prepared.filter(|p| p.at.elapsed() < TIME_TO_DECIDE) else {
            return Err(Refused(
                "This preview is too old, or was used already. Look at the waiting orders, and then ask for a new one".into(),
            ));
        };
        // The others do not know of this order. Two of them could sell the same shares.
        session
            .prepared
            .retain(|_, p| p.account != prepared.account);
        self.look_for_an_order(&mut session, &prepared.account)
            .await?;
        let account = session.view.accounts.iter();
        let account = account.into_iter().find(|a| a.id == prepared.account);
        let account = account.ok_or_else(|| Refused("This account is not there".into()))?;
        let now = draft(&prepared.what, account, &self.rules)
            .map_err(|Refused(text)| Refused(format!("{text}. Nothing was sent")))?;
        if now != prepared.draft {
            return Err(Refused(
                "The account is not the same as in the preview. Nothing was sent. Ask for a new one"
                    .into(),
            ));
        }
        let key = session.keys.get(&prepared.account).cloned();
        let (Some(token), Some(key)) = (&session.token, key) else {
            return Err(Refused(NOT_LOGGED_IN.into()));
        };
        let mut content = prepared.content;
        content["PreviewIds"] = prepared.previews;
        let body = json!({ "PlaceOrderRequest": content });
        let page = Page::Place {
            account: &key,
            body: &body,
        };
        let answer = self.ask(page, Some(token)).await;
        // Whatever came of it, the accounts are not what they were.
        self.look(&mut session).await;
        let text = match answer {
            Ok(text) => Some(text),
            Err(Trouble::Other(_)) => None,
            Err(trouble) => return Err(told(trouble)),
        };
        let answer = text.and_then(|text| read(&text)).unwrap_or_default();
        let answer = &answer["PlaceOrderResponse"];
        let order = many(&answer["OrderIds"])
            .first()
            .and_then(|o| whole(&o["orderId"]));
        if order.is_none() {
            session.unclear.insert(prepared.account, Instant::now());
            return Err(Refused("E*TRADE did not say whether it took the order. Look at the waiting orders and at your positions before you try again".into()));
        }
        let mut warnings = messages(answer);
        warnings.extend(many(&answer["Order"]).iter().flat_map(messages));
        let view = self.shown(&session);
        Ok(Sent {
            order,
            warnings,
            view,
        })
    }

    pub async fn cancel(&self, account: &str, order: i64) -> Result<View, Refused> {
        if !self.rules.sends_orders {
            return Err(Refused("Changing orders is switched off".into()));
        }
        let mut session = self.session.lock().await;
        let key = session.keys.get(account).cloned();
        let (Some(token), Some(key)) = (&session.token, key) else {
            return Err(Refused(NOT_LOGGED_IN.into()));
        };
        let body = json!({ "CancelOrderRequest": { "orderId": order } });
        let page = Page::Cancel {
            account: &key,
            body: &body,
        };
        let answer = self.ask(page, Some(token)).await;
        self.look(&mut session).await;
        match answer {
            Ok(_) => Ok(self.shown(&session)),
            Err(Trouble::Other(_)) => Err(Refused(
                "E*TRADE did not say whether the order is cancelled. Look at the waiting orders"
                    .into(),
            )),
            Err(trouble) => Err(told(trouble)),
        }
    }

    /// Looks at the accounts, and refuses when E*TRADE does not show this one. An order must not
    /// rest on what was true some time ago.
    async fn look_for_an_order(&self, session: &mut Session, account: &str) -> Result<(), Refused> {
        let unclear = session.unclear.get(account);
        if unclear.is_some_and(|since| since.elapsed() < TIME_TO_APPEAR) {
            return Err(Refused("E*TRADE did not say whether it took your last order. Wait a minute, and look at the waiting orders. Nothing was sent now".into()));
        }
        self.look(session).await;
        if session.token.is_none() {
            return Err(Refused(NOT_LOGGED_IN.into()));
        }
        let shown = session.view.accounts.iter().find(|a| a.id == account);
        if session.view.problem.is_some() || shown.is_none_or(|a| a.problem.is_some()) {
            return Err(Refused(
                "E*TRADE does not show this account right now. Nothing was sent. Try again in a minute"
                    .into(),
            ));
        }
        session.unclear.remove(account);
        Ok(())
    }

    /// `None` when they cannot be read. A missing list must not look like an empty one.
    pub(super) async fn open_orders(
        &self,
        account: &str,
        token: &Token,
    ) -> Result<Option<Vec<OpenOrder>>, Trouble> {
        match self.ask(Page::OpenOrders { account }, Some(token)).await {
            Ok(text) if text.is_empty() => Ok(Some(vec![])),
            Ok(text) => Ok(read(&text).and_then(|answer| open_orders_in(&answer))),
            Err(Trouble::NotAllowed) => Err(Trouble::NotAllowed),
            Err(_) => Ok(None),
        }
    }
}

fn told(trouble: Trouble) -> Refused {
    refused(
        trouble,
        "The login at E*TRADE has ended. Log in again. Nothing was sent",
    )
}

/// Checks a wish against the account, before E*TRADE is asked.
fn draft(what: &What, account: &Account, rules: &Rules) -> Result<Draft, Refused> {
    let no = |text: String| Err(Refused(text));
    match what {
        What::Buy {
            symbol,
            quantity,
            limit,
        } => {
            let symbol = symbol.trim().to_uppercase();
            let is_symbol = |c: char| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '.';
            if symbol.is_empty() || symbol.len() > 10 || !symbol.chars().all(is_symbol) {
                return no("This is not the symbol of a stock or a fund".into());
            }
            check_quantity(*quantity, false)?;
            check_price(*limit)?;
            let dollars = quantity * limit;
            if dollars > rules.largest_buy {
                return no(format!(
                    "This buys for ${dollars:.2}. One order may buy for ${:.0} at most",
                    rules.largest_buy
                ));
            }
            match account.cash {
                None => return no("E*TRADE did not say how much cash this account has".into()),
                Some(cash) if dollars > cash => {
                    return no(format!(
                        "This costs ${dollars:.2}, and the account has ${cash:.2} in cash"
                    ));
                }
                Some(_) => {}
            }
            Ok(Draft {
                terms: Terms {
                    name: symbol.clone(),
                    action: Action::Buy,
                    quantity: *quantity,
                    limit: Some(*limit),
                    stop: None,
                    until_cancelled: false,
                },
                product: json!({ "securityType": "EQ", "symbol": symbol }),
                is_option: false,
            })
        }
        What::Close {
            position,
            quantity,
            limit,
        } => {
            let held = held(account, *position)?;
            let action = way_out(held, *quantity, account)?;
            limit.map_or(Ok(()), check_price)?;
            let (limit, stop, keep) = (*limit, None, false);
            Ok(Draft::out_of(held, action, *quantity, limit, stop, keep))
        }
        What::Stop {
            position,
            quantity,
            stop,
            keep,
        } => {
            let held = held(account, *position)?;
            let action = way_out(held, *quantity, account)?;
            check_price(*stop)?;
            if let Some(price) = held.price {
                let (long, side) = (
                    held.quantity > 0.0,
                    if held.quantity > 0.0 {
                        "below"
                    } else {
                        "above"
                    },
                );
                if (long && *stop >= price) || (!long && *stop <= price) {
                    return no(format!(
                        "The stop has to be {side} the price, which is ${price}"
                    ));
                }
            }
            Ok(Draft::out_of(
                held,
                action,
                *quantity,
                None,
                Some(*stop),
                *keep,
            ))
        }
    }
}

fn held(account: &Account, id: i64) -> Result<&Position, Refused> {
    let position = account.positions.iter().find(|p| p.id == id);
    position.ok_or_else(|| Refused("This position is not there any more".into()))
}

/// What gets out of a position, if there is so much of it that no order waits for.
fn way_out(held: &Position, quantity: f64, account: &Account) -> Result<Action, Refused> {
    let action = match (held.kind, held.quantity > 0.0) {
        (Kind::Stock | Kind::Fund, true) => Action::Sell,
        (Kind::Stock | Kind::Fund, false) => Action::BuyToCover,
        (Kind::Option, true) => Action::SellClose,
        (Kind::Option, false) => Action::BuyClose,
        (Kind::Other, _) => {
            return Err(Refused(format!(
                "{} can only be sold on E*TRADE's own page",
                held.name
            )));
        }
    };
    check_quantity(quantity, held.kind == Kind::Option)?;
    let Some(orders) = &account.orders else {
        return Err(Refused(
            "E*TRADE did not say which orders wait, so this could sell twice. Try again in a minute".into(),
        ));
    };
    let waiting: f64 = orders
        .iter()
        .filter(|o| o.leaves(held))
        .map(|o| o.quantity - o.filled)
        .sum();
    let free = held.quantity.abs() - waiting;
    if quantity > free + SMALLEST_PART / 2.0 {
        return Err(Refused(if waiting > 0.0 {
            format!(
                "Orders wait for {waiting} of the {}. Cancel them first",
                held.quantity.abs()
            )
        } else {
            format!("The account has only {}", held.quantity.abs())
        }));
    }
    Ok(action)
}

fn check_quantity(quantity: f64, only_whole: bool) -> Result<(), Refused> {
    let part = if only_whole { 1.0 } else { SMALLEST_PART };
    let parts = quantity / part;
    if !quantity.is_finite() || quantity < part || (parts - parts.round()).abs() > 1e-6 {
        return Err(Refused(if only_whole {
            "The number of contracts has to be whole".into()
        } else {
            "The number of shares has to be more than 0, with three decimals at most".into()
        }));
    }
    Ok(())
}

fn check_price(price: f64) -> Result<(), Refused> {
    // Below a dollar the market has more decimals.
    let parts = price * if price < 1.0 { 10_000.0 } else { 100.0 };
    if !price.is_finite() || price <= 0.0 || (parts - parts.round()).abs() > 1e-6 {
        return Err(Refused(
            "The price has to be more than 0, in whole cents".into(),
        ));
    }
    Ok(())
}

impl OpenOrder {
    pub(super) fn sells(&self) -> bool {
        self.action.starts_with("SELL")
    }

    /// Whether it surely gets out of this position at its stop. One that is being cancelled may not,
    /// and one for another option of the same stock does not.
    pub(super) fn guards(&self, held: &Position) -> bool {
        self.status != "CANCEL_REQUESTED"
            && self.leaves(held)
            && (!self.is_option || (self.option.is_some() && self.option == held.option))
    }

    /// Whether it gets out of this position.
    pub(super) fn leaves(&self, held: &Position) -> bool {
        let out = if held.quantity > 0.0 {
            ["SELL", "SELL_CLOSE"]
        } else {
            ["BUY_TO_COVER", "BUY_CLOSE"]
        };
        // An order for one option of a stock is taken for all of them: too careful, never too bold.
        self.symbol == held.symbol
            && self.is_option == (held.kind == Kind::Option)
            && out.contains(&self.action.as_str())
    }
}

impl Draft {
    fn out_of(
        held: &Position,
        action: Action,
        quantity: f64,
        limit: Option<f64>,
        stop: Option<f64>,
        until_cancelled: bool,
    ) -> Self {
        let product = match &held.option {
            Some(option) => {
                use chrono::Datelike;
                json!({
                    "securityType": "OPTN",
                    "symbol": held.symbol,
                    "callPut": if option.call { "CALL" } else { "PUT" },
                    "expiryYear": option.expires.year().to_string(),
                    "expiryMonth": option.expires.month().to_string(),
                    "expiryDay": option.expires.day().to_string(),
                    "strikePrice": option.strike.to_string(),
                })
            }
            None => json!({ "securityType": "EQ", "symbol": held.symbol }),
        };
        Self {
            terms: Terms {
                name: held.name.clone(),
                action,
                quantity,
                limit,
                stop,
                until_cancelled,
            },
            product,
            is_option: held.kind == Kind::Option,
        }
    }

    /// What E*TRADE gets, the same for the preview and for the order.
    fn content(&self, id: &str) -> Value {
        let Terms {
            action,
            quantity,
            limit,
            stop,
            until_cancelled,
            ..
        } = &self.terms;
        let kind = match (limit, stop) {
            (Some(_), _) => "LIMIT",
            (_, Some(_)) => "STOP",
            _ => "MARKET",
        };
        let price = |price: &Option<f64>| price.map_or(String::new(), |p| p.to_string());
        json!({
            "orderType": if self.is_option { "OPTN" } else { "EQ" },
            "clientOrderId": id,
            "Order": [{
                "allOrNone": "false",
                "priceType": kind,
                "orderTerm": if *until_cancelled { "GOOD_UNTIL_CANCEL" } else { "GOOD_FOR_DAY" },
                "marketSession": "REGULAR",
                "limitPrice": price(limit),
                "stopPrice": price(stop),
                "Instrument": [{
                    "Product": self.product,
                    "orderAction": action,
                    "quantityType": "QUANTITY",
                    "quantity": quantity.to_string(),
                }],
            }],
        })
    }

    /// Whether E*TRADE's preview is about this order.
    fn is_what(&self, order: &Value) -> bool {
        let same = |a: Option<f64>, b: f64| a.is_some_and(|a| (a - b).abs() < 1e-6);
        let instruments = many(&order["Instrument"]);
        let [one] = &instruments[..] else {
            return false;
        };
        one["Product"]["symbol"] == self.product["symbol"]
            && one["orderAction"] == json!(self.terms.action)
            && same(
                number(&one["quantity"]).or(number(&one["orderedQuantity"])),
                self.terms.quantity,
            )
            && self
                .terms
                .limit
                .is_none_or(|limit| same(number(&order["limitPrice"]), limit))
            && self
                .terms
                .stop
                .is_none_or(|stop| same(number(&order["stopPrice"]), stop))
    }
}

// ── E*TRADE's answers ─────────────────────────────────────────────────────────
// Where there is only one of something, it can come without a list around it, and numbers can come
// as texts.

fn read(text: &str) -> Option<Value> {
    serde_json::from_str(text).ok()
}

fn many(value: &Value) -> Vec<Value> {
    match value {
        Value::Null => vec![],
        Value::Array(all) => all.clone(),
        one => vec![one.clone()],
    }
}

fn number(value: &Value) -> Option<f64> {
    let number = value
        .as_f64()
        .or_else(|| value.as_str()?.trim().parse().ok());
    number.filter(|n| n.is_finite())
}

fn whole(value: &Value) -> Option<i64> {
    value
        .as_i64()
        .or_else(|| value.as_str()?.trim().parse().ok())
}

fn messages(answer: &Value) -> Vec<String> {
    let all = [&answer["messages"], &answer["Messages"]];
    let all = all.into_iter().flat_map(|m| many(&m["Message"]));
    all.filter_map(|m| {
        let text = m["description"].as_str()?.trim();
        // Some begin with a number and a line: `200|You have an existing open order …`.
        let text = text
            .split_once('|')
            .filter(|(n, _)| n.parse::<u32>().is_ok())
            .map_or(text, |(_, t)| t);
        Some(text.to_owned()).filter(|t| !t.is_empty())
    })
    .collect()
}

/// Which option it is about, if it is one.
fn terms_in(product: &Value) -> Option<super::Terms> {
    let text = |name: &str| product[name].as_str().map(str::to_owned);
    let part = |name: &str| whole(&product[name]).and_then(|n| u32::try_from(n).ok());
    let product = super::Product {
        symbol: text("symbol")?,
        security_type: text("securityType"),
        security_sub_type: None,
        call_put: text("callPut"),
        expiry_year: part("expiryYear").and_then(|y| i32::try_from(y).ok()),
        expiry_month: part("expiryMonth"),
        expiry_day: part("expiryDay"),
        strike_price: number(&product["strikePrice"]),
    };
    product.terms().filter(|_| product.kind() == Kind::Option)
}

fn open_orders_in(answer: &Value) -> Option<Vec<OpenOrder>> {
    let answer = answer.get("OrdersResponse")?;
    let mut orders = Vec::new();
    for order in many(&answer["Order"]) {
        let id = whole(&order["orderId"])?;
        for detail in many(&order["OrderDetail"]) {
            let status = detail["status"].as_str().unwrap_or("OPEN");
            if !["OPEN", "CANCEL_REQUESTED", "INDIVIDUAL_FILLS"].contains(&status) {
                continue;
            }
            for one in many(&detail["Instrument"]) {
                let price = |name: &str| number(&detail[name]).filter(|p| *p > 0.0);
                orders.push(OpenOrder {
                    id,
                    status: status.into(),
                    placed_at: whole(&detail["placedTime"]).filter(|at| *at > 0),
                    symbol: one["Product"]["symbol"].as_str()?.into(),
                    is_option: one["Product"]["securityType"] == "OPTN",
                    option: terms_in(&one["Product"]),
                    action: one["orderAction"].as_str()?.into(),
                    quantity: number(&one["orderedQuantity"]).or(number(&one["quantity"]))?,
                    filled: number(&one["filledQuantity"]).unwrap_or(0.0),
                    limit: price("limitPrice"),
                    stop: price("stopPrice"),
                    until_cancelled: detail["orderTerm"] == "GOOD_UNTIL_CANCEL",
                });
            }
        }
    }
    Some(orders)
}

#[cfg(test)]
mod tests;
