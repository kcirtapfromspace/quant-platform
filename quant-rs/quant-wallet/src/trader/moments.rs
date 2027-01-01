//! Breakouts that the owner wants to have, each with coins and a stop of its own.
//!
//! The dashboard only names a coin and an hour. Whether the price broke out then is found out here,
//! with prices from Coinbase, and how much is bought is decided here too.

use quant_strategy::hourly::breakouts;

use super::*;
use crate::{
    book::{Moment, State, Wish},
    prices::HOUR,
};

/// The part of the wallet that a moment loses at its first stop.
pub(super) const RISK: f64 = 0.01;
/// In dollars. For less than this the fees are too large a part of the risk.
pub(super) const SMALLEST_MOMENT: f64 = 5.0;
/// How long after the breakout it can be asked for.
const WAITS: i64 = 2 * HOUR;
/// After the owner's yes. Later the price is not the one that they said yes to.
const BUYS_WITHIN: i64 = 10 * 60_000;
const SHOWN: usize = 50;

/// Why a moment is not bought.
#[derive(Debug)]
pub enum No {
    /// With the reason for the person who asked.
    Refused(String),
    Broken(anyhow::Error),
}

impl<E: Into<anyhow::Error>> From<E> for No {
    fn from(error: E) -> Self {
        Self::Broken(error.into())
    }
}

fn refuse<T>(why: impl Into<String>) -> Result<T, No> {
    Err(No::Refused(why.into()))
}

/// The coins of an open moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Open {
    pub id: i64,
    pub units: u128,
    pub stop: hourly::Stop,
    /// It has to be sold, whatever the price does now.
    pub hit: bool,
}

/// What the dashboard has to know to say what a moment would do. All in dollars.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct MomentLimits {
    /// What a moment may lose at its stop.
    pub risk: f64,
    /// What is there to buy with, and what the limits leave of it.
    pub most: f64,
    pub least: f64,
}

/// A moment for the dashboard.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MomentView {
    pub symbol: String,
    /// The end of the hour in which the price broke out.
    pub hour: i64,
    pub asked_at: i64,
    pub state: State,
    /// Why nothing was bought, or why there is no result.
    pub why: Option<String>,
    /// In dollars, as are the gain and the risk.
    pub paid: Option<f64>,
    pub entry: Option<f64>,
    pub stop: Option<f64>,
    /// Since when the stop is hit.
    pub hit_at: Option<i64>,
    pub risk: Option<f64>,
    /// After the fees so far. For an open one at the price of the last look.
    pub gain: Option<f64>,
    /// A multiple of the risk.
    pub result: Option<f64>,
    pub closed_at: Option<i64>,
}

impl MomentView {
    fn new(moment: Moment, prices: &AllPrices) -> Self {
        let (risk, bought) = (moment.risk(), moment.bought);
        let price = coin_of(&moment.wish.symbol).map(|coin| prices[coin]).ok();
        let gain = match moment.state {
            // Before the first look there is no price.
            State::Open => (price.filter(|price| *price > 0.0)).and_then(|p| moment.gain(p)),
            _ => moment.result.zip(risk).map(|(result, risk)| result * risk),
        };
        Self {
            symbol: moment.wish.symbol,
            hour: moment.wish.hour,
            asked_at: moment.asked_at,
            state: moment.state,
            why: moment.why,
            paid: bought.map(|bought| bought.paid),
            entry: bought.map(|bought| bought.stop.entry),
            stop: bought.map(|bought| bought.stop.price),
            hit_at: bought.and_then(|bought| bought.hit_at),
            risk,
            gain,
            result: moment.result,
            closed_at: moment.closed_at,
        }
    }
}

pub(super) fn coin_of(symbol: &str) -> Result<usize> {
    let coin = COINS.iter().position(|coin| *coin == symbol);
    coin.with_context(|| format!("{symbol} is not one of the wallet's coins"))
}

impl Trader {
    // ── What a person can do ──────────────────────────────────────────────────

    /// Buys a breakout. However often it is asked for the same one, it buys it once.
    pub async fn buy_moment(&self, symbol: &str, hour: i64) -> Result<(), No> {
        let Ok(coin) = coin_of(symbol) else {
            return refuse("The wallet buys only BTC and ETH");
        };
        if !self.live {
            return refuse("The wallet's program only watches for now, and buys nothing");
        }
        if !self.is_new(&self.book(), symbol, hour)? {
            return Ok(());
        }
        if hour % HOUR != 0 || !(0..=WAITS).contains(&now().saturating_sub(hour)) {
            return refuse("A breakout can be bought within two hours, and this one is older");
        }
        let look = async {
            let block = self.node.block().await?;
            tokio::try_join!(self.look(block), self.coinbase.hours(symbol, hour))
        };
        let (seen, hours) = match look.await {
            Ok(found) => found,
            Err(error) => {
                warn!("could not look at a breakout: {error:#}");
                return refuse(format!("Nothing was bought: {error}"));
            }
        };
        let last = hours.last().map(|hour| hour.close);
        let found = breakouts(&hours).pop().flatten().filter(|found| found.long);
        let Some((price, found)) = last.zip(found) else {
            return refuse("By Coinbase's prices, it did not break out upwards in that hour");
        };
        let wish = Wish {
            symbol: symbol.into(),
            hour,
            price,
            day: found.day,
        };
        if wish.is_over(seen.prices[coin]) {
            return refuse("The breakout is over: the price fell back too far");
        }
        self.size(&seen, wish.day)?.map_err(No::Refused)?;
        {
            // Somebody else may have asked in the meantime, or stopped it.
            let book = self.book();
            if !self.is_new(&book, symbol, hour)? {
                return Ok(());
            }
            book.ask_moment(&wish, now())?;
        }
        info!("a person wants the breakout of {symbol} at {price}");
        self.show_book()?;
        self.hurry.notify_one();
        Ok(())
    }

    /// Whether there is anything to do for this moment. Refuses what cannot be bought now.
    fn is_new(&self, book: &Book, symbol: &str, hour: i64) -> Result<bool, No> {
        if book.stopped()?.is_some() {
            return refuse("The wallet is stopped, and buys nothing until you let it trade again");
        }
        let moments = book.moments_in(symbol)?;
        let mut moments = moments.iter().filter(|m| m.state != State::Dropped);
        if moments.clone().any(|moment| moment.wish.hour == hour) {
            return Ok(false);
        }
        if moments.any(|moment| moment.state != State::Closed) {
            return refuse(format!("The wallet already has a moment in {symbol}"));
        }
        Ok(true)
    }

    // ── Buying ────────────────────────────────────────────────────────────────

    /// Dollars that may go into a moment now.
    pub(super) fn limits_of_moments(&self, value: f64, cash: f64) -> Result<MomentLimits> {
        Ok(MomentLimits {
            risk: RISK * value,
            most: self.room()?.min(cash).max(0.0),
            least: SMALLEST_MOMENT,
        })
    }

    /// Dollars to buy for, or why it is not worth it.
    fn size(&self, seen: &Seen, day: f64) -> Result<Result<f64, String>> {
        let limits = self.limits_of_moments(seen.value(), USDC.amount(seen.has.cash))?;
        let size = (limits.risk / day).min(limits.most);
        Ok(if size >= limits.least {
            Ok(size)
        } else {
            Err(format!(
                "It could buy for ${size:.2} only, with ${:.2} of free USDC. Less than ${:.0} is \
                 not worth the fees",
                USDC.amount(seen.has.cash),
                limits.least
            ))
        })
    }

    /// The next step towards a moment that the owner asked for.
    pub(super) async fn towards_moments(&self, seen: &Seen) -> Result<Option<Step>> {
        let asked = self.book().asked_moments()?;
        for Moment {
            id, wish, asked_at, ..
        } in asked
        {
            let coin = coin_of(&wish.symbol)?;
            let price = seen.prices[coin];
            let size = if now() - asked_at > BUYS_WITHIN {
                Err("It could not buy within ten minutes".into())
            } else if wish.is_over(price) {
                Err("The price fell back before it could buy".into())
            } else {
                self.size(seen, wish.day)?
            };
            let size = match size {
                Ok(size) => size,
                Err(why) => {
                    info!("does not buy the breakout of {}: {why}", wish.symbol);
                    self.book().drop_moment(id, &why)?;
                    continue;
                }
            };
            // Without ether for its fee, the sale at the stop would not work.
            ensure!(
                seen.has.ether >= LOW_ETHER,
                "the wallet has too little ether to buy a moment and sell it again"
            );
            let deal = Deal {
                coin,
                price,
                bought: true,
                units: USDC.units(size).min(seen.has.cash),
                moment: Some(id),
            };
            return deal.make(self, WORST_PRICE).await.map(Some);
        }
        Ok(None)
    }

    // ── Holding ───────────────────────────────────────────────────────────────

    /// Tells the coins of open moments from those of the rule. What comes into the wallet
    /// belongs to the rule. What the owner takes out is taken from the rule first.
    pub(super) fn set_apart(&self, seen: &mut Seen) -> Result<()> {
        self.tell_apart(seen)?;
        let book = self.book();
        for moment in book.open_moments()? {
            let coin = coin_of(&moment.wish.symbol)?;
            let bought = moment.bought.context("an open moment without coins")?;
            let Some(open) = seen.moments[coin] else {
                info!("the coins of the moment in {} are gone", moment.wish.symbol);
                let why = "Its coins were taken out of the wallet";
                book.lose_moment(moment.id, why, now())?;
                continue;
            };
            if open.units < bought.units {
                info!(
                    "the owner took coins of the moment in {}",
                    moment.wish.symbol
                );
                book.shrink_moment(moment.id, bought.units, open.units)?;
            }
        }
        Ok(())
    }

    /// The same, and writes nothing down. While a sale is on its way its coins can be gone already.
    pub(super) fn tell_apart(&self, seen: &mut Seen) -> Result<()> {
        for moment in self.book().open_moments()? {
            let coin = coin_of(&moment.wish.symbol)?;
            let bought = moment.bought.context("an open moment without coins")?;
            let units = bought.units.min(seen.has.coins[coin]);
            let is_little = TOKENS[coin].amount(units) * seen.prices[coin] < SMALLEST;
            if units < bought.units && is_little {
                continue;
            }
            seen.moments[coin] = Some(Open {
                id: moment.id,
                units,
                stop: bought.stop,
                hit: bought.hit_at.is_some(),
            });
        }
        Ok(())
    }

    /// Follows the prices with the stops, and says which moments have to be sold, and how many
    /// coins. A single wrong price must neither sell a moment nor move its stop, so both need two
    /// looks in a row.
    pub(super) fn stops(
        &self,
        seen: &Seen,
        before: Option<AllPrices>,
    ) -> Result<[u128; COINS.len()]> {
        let mut hit = [0; COINS.len()];
        for (coin, moment) in seen.moments.iter().enumerate() {
            let Some(Open {
                id,
                units,
                mut stop,
                hit: known,
            }) = *moment
            else {
                continue;
            };
            if known {
                hit[coin] = units;
                continue;
            }
            let Some(before) = before else {
                continue;
            };
            let (before, price) = (before[coin], seen.prices[coin]);
            if stop.is_hit(before.max(price)) {
                warn!("the stop of {} at {:.2} is hit", COINS[coin], stop.price);
                self.book().note_hit(id, now())?;
                hit[coin] = units;
                continue;
            }
            let old = stop;
            stop.follow(before.min(price));
            if stop != old {
                self.book().move_stop(id, &stop)?;
            }
        }
        Ok(hit)
    }

    pub(super) fn drop_asked(&self) -> Result<()> {
        let book = self.book();
        for moment in book.asked_moments()? {
            book.drop_moment(moment.id, "The wallet was stopped before it could buy")?;
        }
        Ok(())
    }

    pub(super) fn show_moments(&self, book: &Book, prices: &AllPrices) -> Result<Vec<MomentView>> {
        let moments = book.moments(SHOWN)?.into_iter();
        Ok(moments.map(|m| MomentView::new(m, prices)).collect())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{atomic::AtomicU64, atomic::Ordering::Relaxed, Arc};

    use axum::{extract::Request, response::IntoResponse, Json, Router};
    use serde_json::json;

    use super::{super::tests::trader_at, *};

    /// $100: $60 of them free, and the rest in ether that belongs to the rule.
    const RULE: u128 = 25_000_000_000_000_000;
    const CASH: u128 = 60_000_000;
    const PRICE: f64 = 1_600.0;

    /// A node and a Coinbase in one, for a wallet with these balances. The price of ether can move.
    /// In the last hour of the history, ether broke out to 1,600 and Bitcoin fell out of its range.
    struct Pretend {
        address: String,
        price: Arc<AtomicU64>,
        end: i64,
    }

    async fn pretend() -> Pretend {
        let price = Arc::new(AtomicU64::new(PRICE as u64));
        let end = now() / HOUR * HOUR;
        let ether = price.clone();
        let app = Router::new().fallback(move |request: Request| {
            let ether = ether.load(Relaxed) as f64;
            async move { answer(request, ether, end).await.into_response() }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Pretend {
            address,
            price,
            end,
        }
    }

    async fn answer(request: Request, ether: f64, end: i64) -> impl IntoResponse {
        let uri = request.uri().clone();
        let price = if uri.path().contains("ETH") {
            ether
        } else {
            50_000.0
        };
        if uri.path().ends_with("ticker") {
            let price = price.to_string();
            return Json(json!({ "bid": price, "ask": price, "time": Utc::now() }));
        }
        if let Some(query) = uri.query() {
            let time = |name: &str| {
                let (_, rest) = query.split_once(&format!("{name}=")).unwrap();
                let text = rest.split('&').next().unwrap();
                chrono::DateTime::parse_from_rfc3339(text)
                    .unwrap()
                    .timestamp()
            };
            let hours = (time("start")..=time("end")).step_by(3600).map(|time| {
                let ago = end / 1000 - 3600 - time;
                // A slow trend with a swing in each hour, and at the end a jump with it.
                let swing = if time / 3600 % 2 == 0 { 1.003 } else { 1.0 };
                let trend = if uri.path().contains("ETH") {
                    -1.0
                } else {
                    1.0
                };
                let usual = (1.0 + trend * ago as f64 / 3600.0 * 1e-5) * swing;
                let (close, volume) = match (ago, trend > 0.0) {
                    (0, false) => (1.0, 1_000.0),
                    (0, true) => (0.8, 1_000.0),
                    (_, false) => (0.95 * usual, 1.0),
                    (_, true) => (usual, 1.0),
                };
                let close = close * if trend < 0.0 { PRICE } else { 50_000.0 };
                [time as f64, close, close, close, close, volume]
            });
            return Json(json!(hours.collect::<Vec<_>>()));
        }
        let bytes = axum::body::to_bytes(request.into_body(), 1 << 20)
            .await
            .unwrap();
        let asked: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let contract = asked["params"][0]["to"].as_str().unwrap_or_default();
        let units = match asked["method"].as_str().unwrap() {
            "eth_blockNumber" => return Json(json!({ "result": "0x9" })),
            "eth_getBalance" => return Json(json!({ "result": format!("{LOW_ETHER:#x}") })),
            "eth_getBlockByNumber" => {
                return Json(json!({ "result": { "baseFeePerGas": "0x1312d00" } }))
            }
            _ if contract == WETH.address.to_string() => RULE,
            _ if contract == USDC.address.to_string() => CASH,
            _ => 0,
        };
        Json(json!({ "result": format!("{units:#066x}") }))
    }

    fn no(answer: Result<(), No>) -> String {
        match answer {
            Err(No::Refused(why)) => why,
            other => panic!("{other:?}"),
        }
    }

    #[tokio::test]
    async fn it_buys_what_really_broke_out_and_only_once() {
        let folder = tempfile::TempDir::new().unwrap();
        let pretend = pretend().await;
        let (trader, end) = (trader_at(&folder, &pretend.address, true), pretend.end);
        let ask = async |symbol: &str, hour: i64| no(trader.buy_moment(symbol, hour).await);
        assert!(ask("SOL", end).await.contains("only BTC and ETH"));
        assert!(ask("BTC", end).await.contains("did not break out upwards"));
        for hour in [end - 1, end - 3 * HOUR, end + 2 * HOUR, i64::MAX, i64::MIN] {
            assert!(
                ask("ETH", hour).await.contains("this one is older"),
                "{hour}"
            );
        }
        if now() - end + HOUR <= WAITS {
            let earlier = ask("ETH", end - HOUR).await;
            assert!(earlier.contains("did not break out upwards"), "{earlier}");
        }
        pretend.price.store(1_500, Relaxed);
        assert!(ask("ETH", end).await.contains("fell back too far"));
        assert!(trader.book().moments(9).unwrap().is_empty());

        pretend.price.store(1_610, Relaxed);
        let ask = || trader.buy_moment("ETH", end);
        let (one, two) = tokio::join!(ask(), ask());
        one.and(two).unwrap();
        ask().await.unwrap();
        let asked = trader.book().asked_moments().unwrap();
        assert_eq!(asked.len(), 1);
        assert_eq!((asked[0].wish.hour, asked[0].wish.price), (end, PRICE));
        assert!((0.005..0.05).contains(&asked[0].wish.day), "{asked:?}");
        assert_eq!(trader.view().moments[0].state, State::Asked);
        // The same after a restart, and when the hour is long over.
        drop(trader);
        let trader = trader_at(&folder, &pretend.address, true);
        trader.buy_moment("ETH", end).await.unwrap();
        assert_eq!(trader.book().moments(9).unwrap().len(), 1);
        let other = no(trader.buy_moment("ETH", end - HOUR).await);
        assert!(other.contains("already has a moment in ETH"));
    }

    #[tokio::test]
    async fn it_buys_nothing_while_it_only_watches_or_is_stopped() {
        let folder = tempfile::TempDir::new().unwrap();
        let pretend = pretend().await;
        let watches = trader_at(&folder, &pretend.address, false);
        let why = no(watches.buy_moment("ETH", pretend.end).await);
        assert!(why.contains("only watches"), "{why}");
        let trader = trader_at(&folder, &pretend.address, true);
        trader.to_cash().unwrap();
        let why = no(trader.buy_moment("ETH", pretend.end).await);
        assert!(why.contains("is stopped"), "{why}");
        assert!(trader.book().moments(9).unwrap().is_empty());
    }

    // ── A wallet with a moment in ether ───────────────────────────────────────

    const UNITS: u128 = 10_000_000_000_000_000;

    fn seen(price: f64, weth: u128) -> Seen {
        let has = Balances {
            ether: KEEP_ETHER,
            coins: [0, weth],
            cash: CASH,
            old_cash: 0,
        };
        Seen::new(has, [50_000.0, price])
    }

    fn ask(trader: &Trader) -> i64 {
        let wish = Wish {
            symbol: "ETH".into(),
            hour: 0,
            price: PRICE,
            day: 0.03,
        };
        trader.book().ask_moment(&wish, now()).unwrap();
        trader.book().asked_moments().unwrap()[0].id
    }

    /// Bought for $16 at 1,600, so the stop is at 1,552.
    fn open(trader: &Trader) -> i64 {
        let id = ask(trader);
        done(trader, id, true, PRICE);
        id
    }

    #[tokio::test]
    async fn a_wish_about_a_position_does_not_end_a_moment_whose_sale_is_on_its_way() {
        // Its coins are gone already, and the program does not know yet why.
        let wallet = crate::trader::positions::tests::pretend(true).await;
        open(&wallet.trader);
        wallet.ask(crate::gmx::Change::Close(1.0)).await.unwrap();
        assert_eq!(wallet.trader.book().open_moments().unwrap().len(), 1);
        wallet.trader.set_apart(&mut seen(PRICE, 0)).unwrap();
        assert!(wallet.trader.book().open_moments().unwrap().is_empty());
    }

    fn done(trader: &Trader, id: i64, bought: bool, price: f64) {
        let sent = Sent {
            id: 0,
            at: now(),
            why: "a test".into(),
            trade: Some(Trade {
                symbol: "ETH".into(),
                bought,
                value: 16.0,
            }),
            moment: Some(id),
            change: None,
            nonce: 7,
            hash: String::new(),
            raw: String::new(),
            instead: Vec::new(),
        };
        let mut book = trader.book();
        book.note_sent(&sent).unwrap();
        let sent = book.waiting().unwrap().unwrap();
        let fill = Fill {
            price,
            units: UNITS,
        };
        let end = End::Worked(Some(fill));
        book.settle(&sent, end, 0.01, 9, None).unwrap();
    }

    fn stop_of(trader: &Trader) -> f64 {
        let open = trader.book().open_moments().unwrap();
        open[0].bought.unwrap().stop.price
    }

    /// Looks at these prices one after the other, and says how much has to be sold after each.
    fn looks(trader: &Trader, doubt: &mut Doubt, prices: &[f64]) -> Vec<u128> {
        let look = |price: &f64| {
            let mut seen = seen(*price, RULE + UNITS);
            trader.set_apart(&mut seen).unwrap();
            if let Some((at, _)) = &mut doubt.last {
                *at = at.checked_sub(APART).unwrap();
            }
            let before = doubt.before(seen.prices);
            trader.stops(&seen, before).unwrap()[ETHER]
        };
        prices.iter().map(look).collect()
    }

    fn started(folder: &tempfile::TempDir) -> Trader {
        trader_at(folder, "http://127.0.0.1:1", true)
    }

    #[test]
    fn one_wrong_price_neither_sells_nor_moves_the_stop() {
        let folder = tempfile::TempDir::new().unwrap();
        let (trader, mut doubt) = (started(&folder), Doubt::default());
        open(&trader);
        let mut at = |prices: &[f64]| looks(&trader, &mut doubt, prices);
        assert_eq!(at(&[1_600.0, 900.0, 1_600.0, 1_551.0, 1_553.0]), [0; 5]);
        assert_eq!(at(&[9_999.0, 1_600.0]), [0; 2]);
        assert_eq!(stop_of(&trader), 1_552.0);
        // Four normal days behind the best price that was seen twice.
        assert_eq!(at(&[1_900.0, 1_850.0, 1_700.0]), [0; 3]);
        assert!((stop_of(&trader) - (1_850.0 - 192.0)).abs() < 1e-9);
        // It jumps far below. From the second look on it is sold, also when the price comes back.
        assert_eq!(at(&[1_000.0, 1_000.0, 1_700.0]), [0, UNITS, UNITS]);
        // A restart does not forget that.
        let after = looks(&started(&folder), &mut Doubt::default(), &[1_700.0]);
        assert_eq!(after, [UNITS]);
    }

    #[tokio::test]
    async fn a_stop_that_is_hit_is_remembered_also_when_something_else_goes_first() {
        let wallet = crate::trader::positions::tests::pretend(true).await;
        open(&wallet.trader);
        wallet.chain().coins = RULE + UNITS;
        (wallet.trader.book()).run("UPDATE moments SET stop = ?1", "2100.0");
        // The purchase has an earlier number than what comes now.
        (wallet.trader.book()).run("UPDATE sent SET nonce = ?1", "1");
        wallet.ask(crate::gmx::Change::Close(1.0)).await.unwrap();
        let mut doubt = Doubt {
            last: Some((
                Instant::now().checked_sub(APART * 2).unwrap(),
                [50_000.0, 2_000.0],
            )),
            ..Doubt::default()
        };
        wallet.trader.step(&mut doubt).await.unwrap();
        let waits = wallet.trader.book().waiting().unwrap().unwrap();
        assert!(waits.change.is_some());
        let open = wallet.trader.book().open_moments().unwrap();
        assert!(open[0].bought.unwrap().hit_at.is_some());

        // What failed before that holds up no sale.
        (wallet.trader.book()).run("UPDATE changes SET state = ?1", "done");
        (wallet.trader.book()).run("UPDATE sent SET state = ?1", "worked");
        for _ in 0..3 {
            let sent = "INSERT INTO sent (at, why, value, nonce, hash, raw, state)
                        VALUES (?1, 'let Uniswap take the USDC', 0, 0, '', '', 'replaced')";
            (wallet.trader.book()).run(sent, &(now() - 60_000).to_string());
        }
        let why = wallet.trader.step(&mut doubt).await.unwrap_err();
        assert!(why.to_string().contains("Uniswap pays"), "{why}");
    }

    #[test]
    fn two_looks_at_the_same_time_are_one() {
        let mut doubt = Doubt::default();
        let looks = [(); 3].map(|()| doubt.before([50_000.0, 1_000.0]));
        assert_eq!(looks, [None; 3]);
        let (at, _) = doubt.last.as_mut().unwrap();
        *at = at.checked_sub(APART).unwrap();
        assert_eq!(doubt.before([50_000.0, 1_600.0]), Some([50_000.0, 1_000.0]));
    }

    #[test]
    fn money_that_comes_or_goes_leaves_a_moment_alone_while_the_rule_has_coins() {
        let folder = tempfile::TempDir::new().unwrap();
        let trader = started(&folder);
        open(&trader);
        let apart = |weth: u128| {
            let mut seen = seen(PRICE, weth);
            trader.set_apart(&mut seen).unwrap();
            seen
        };
        // A position on GMX closes and pays in ether, or the owner takes all that is the rule's.
        for (weth, of_the_rule) in [(RULE + UNITS, RULE), (RULE + 5 * UNITS, RULE + 4 * UNITS)] {
            let seen = apart(weth);
            assert_eq!(seen.moments[ETHER].unwrap().units, UNITS);
            assert_eq!(seen.of_the_rule(ETHER), of_the_rule);
            let ether = WETH.amount(of_the_rule + KEEP_ETHER);
            assert!((seen.in_coin_by_the_rule(ETHER) - ether * PRICE).abs() < 1e-9);
        }
        assert_eq!(apart(UNITS).of_the_rule(ETHER), 0);
        assert_eq!(stop_of(&trader), 1_552.0);

        // Then half of the moment goes too. Its stop stays, and so does what a result means.
        assert_eq!(apart(UNITS / 2).moments[ETHER].unwrap().units, UNITS / 2);
        assert_eq!(apart(9 * UNITS).moments[ETHER].unwrap().units, UNITS / 2);
        let half = trader.book().open_moments().unwrap().remove(0);
        assert_eq!(
            (half.bought.unwrap().paid, stop_of(&trader)),
            (8.0, 1_552.0)
        );
        assert!((half.gain(1_760.0).unwrap() - (0.8 - 0.01)).abs() < 1e-9);

        assert_eq!(apart(0).moments, [None; 2]);
        let gone = trader.book().moments(9).unwrap().remove(0);
        assert_eq!((gone.state, gone.result), (State::Closed, None));
        assert!(gone.why.unwrap().contains("taken out"));
    }

    #[test]
    fn the_ether_of_a_moment_pays_no_network_fees() {
        let folder = tempfile::TempDir::new().unwrap();
        let trader = started(&folder);
        open(&trader);
        let step = |weth: u128| {
            let mut seen = seen(PRICE, weth);
            seen.has.ether = LOW_ETHER - 1;
            trader.set_apart(&mut seen).unwrap();
            trader.prepare(&seen).map(|step| step.why)
        };
        // A part of what is missing is better than nothing.
        assert!(step(UNITS + LOW_ETHER / 4).unwrap().contains("fill up"));
        assert_eq!(step(UNITS + LOW_ETHER / 4 - 1), None);
    }

    #[tokio::test]
    async fn the_rule_sells_and_counts_only_its_own_coins() {
        let folder = tempfile::TempDir::new().unwrap();
        let trader = started(&folder);
        open(&trader);
        let hour = "2026-12-27T05:00:00Z".parse().unwrap();
        let next = async |share: f64| {
            trader.book().decide(hour, &[("ETH", share)]).unwrap();
            let mut seen = seen(PRICE, RULE + UNITS);
            trader.set_apart(&mut seen).unwrap();
            match trader.towards_targets(&seen, None).await {
                Err(error) => format!("{error:#}"),
                Ok(done) => done.map(|_| "done".into()).unwrap_or_default(),
            }
        };
        // It asks for the price of a swap, and nobody answers. So it wants to sell.
        assert!(next(0.0).await.contains("Uniswap has no price"));
        // It has 36% of the wallet itself. With the $16 of the moment it would be 49%: too far from
        // the first target, and near enough to the second.
        assert_eq!(next(0.2).await, "");
        assert!(trader.book().targets().unwrap()[0].done);
        assert!(!next(0.57).await.is_empty());
    }

    #[tokio::test]
    async fn a_yes_is_good_for_ten_minutes_and_while_the_breakout_lasts() {
        let folder = tempfile::TempDir::new().unwrap();
        let trader = started(&folder);
        let next = async |price: f64, cash: f64| {
            let id = ask(&trader);
            let mut seen = seen(price, RULE);
            seen.has.cash = USDC.units(cash);
            let step = trader.towards_moments(&seen).await;
            let why = trader.book().moments(1).unwrap().remove(0).why;
            trader.book().drop_moment(id, "a test").unwrap();
            why.unwrap_or_else(|| format!("{:#}", step.err().unwrap()))
        };
        // It wants to buy, and there is no node to do it with.
        assert!(next(PRICE, 60.0).await.contains("Uniswap has no price"));
        assert!(next(1_552.0, 60.0).await.contains("fell back"));
        assert!(next(PRICE, 4.0).await.contains("$4.00 only"));

        let id = ask(&trader);
        let ago = now() - BUYS_WITHIN - 1;
        trader.book().drop_moment(id, "a test").unwrap();
        let wish = trader.book().moments(1).unwrap().remove(0).wish;
        trader.book().ask_moment(&wish, ago).unwrap();
        let step = trader.towards_moments(&seen(PRICE, RULE)).await;
        assert!(step.unwrap().is_none());
        let late = trader.book().moments(1).unwrap().remove(0);
        assert_eq!(late.state, State::Dropped);
        assert!(late.why.unwrap().contains("within ten minutes"));
    }

    #[test]
    fn a_moment_risks_a_hundredth_within_the_limits() {
        let folder = tempfile::TempDir::new().unwrap();
        let trader = started(&folder);
        let mut seen = seen(PRICE, RULE);
        let value = seen.value();
        let size = |seen: &Seen, day: f64| trader.size(seen, day).unwrap();
        assert!((size(&seen, 0.04).unwrap() - value / 4.0).abs() < 1e-9);
        // A calm coin would need more than there is.
        assert_eq!(size(&seen, 0.001), Ok(60.0));
        seen.has.cash = USDC.units(500.0);
        assert_eq!(size(&seen, 0.001), Ok(60.0), "the limit for one buy");
        seen.has.cash = USDC.units(0.45);
        assert!(size(&seen, 0.04)
            .unwrap_err()
            .contains("$0.45 of free USDC"));

        // What was bought in the last day leaves less, whoever wanted it.
        seen.has.cash = USDC.units(500.0);
        for hour in 0..5 {
            let wish = Wish {
                symbol: "BTC".into(),
                hour,
                price: PRICE,
                day: 0.03,
            };
            trader.book().ask_moment(&wish, now()).unwrap();
            let id = trader.book().asked_moments().unwrap()[0].id;
            done(&trader, id, true, PRICE);
            done(&trader, id, false, PRICE);
        }
        assert_eq!(size(&seen, 0.001), Ok(20.0));
    }

    #[tokio::test]
    async fn cash_ends_moments_too() {
        let folder = tempfile::TempDir::new().unwrap();
        let trader = started(&folder);
        let id = open(&trader);
        trader.to_cash().unwrap();
        let mut seen = seen(PRICE, RULE + UNITS);
        trader.set_apart(&mut seen).unwrap();
        let ways = trader.ways_out(&seen).unwrap();
        let [WayOut::Sell(deal)] = &ways[..] else {
            panic!("there is one thing to sell");
        };
        // One sale for the coins of both.
        assert_eq!((deal.units, deal.moment), (RULE + UNITS, Some(id)));
        done(&trader, id, false, 1_648.0);
        let closed = trader.book().moments(1).unwrap().remove(0);
        // A gain of 3% is once the risk, less two fees.
        let result = (0.48 - 0.02) / 0.48;
        assert!((closed.result.unwrap() - result).abs() < 1e-9);

        // One that was not bought yet is not bought any more.
        trader.book().resume(100.0).unwrap();
        let wish = Wish {
            hour: HOUR,
            ..closed.wish
        };
        trader.book().ask_moment(&wish, now()).unwrap();
        trader.to_cash().unwrap();
        trader.drop_asked().unwrap();
        assert_eq!(trader.book().moments(1).unwrap()[0].state, State::Dropped);
    }

    #[test]
    fn the_dashboard_sees_what_a_moment_brings() {
        let folder = tempfile::TempDir::new().unwrap();
        let trader = started(&folder);
        let id = open(&trader);
        let show = || {
            trader.show_book().unwrap();
            trader.view().moments.remove(0)
        };
        assert_eq!(show().gain, None, "before the first look");
        let has = seen(1_760.0, RULE + UNITS);
        let paid = crate::trader::bets::Paid::default();
        trader
            .account_for(&has, None, Some(&paid), 9, &mut 0)
            .unwrap();
        let open = show();
        assert_eq!((open.entry, open.stop), (Some(PRICE), Some(1_552.0)));
        assert!((open.gain.unwrap() - 1.59).abs() < 1e-9, "{open:?}");
        done(&trader, id, false, 1_552.0);
        let closed = show();
        assert!((closed.gain.unwrap() + 0.50).abs() < 1e-9, "{closed:?}");
        assert!((closed.result.unwrap() + 0.50 / 0.48).abs() < 1e-9);
    }
}
