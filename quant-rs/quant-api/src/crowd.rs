//! How likely BTC and ETH are to reach certain prices before the month is over, by what people bet on
//! it at Polymarket.
//!
//! This only reads, and only public data. It knows no wallet and has no way to place a bet. It asks
//! Polymarket directly and never through a proxy, for the same reason as [`crate::dydx`], and only
//! while somebody looks at the page.

use std::{sync::OnceLock, time::Duration};

use anyhow::{ensure, Context, Result};
use chrono::{DateTime, Utc};
use reqwest::{redirect::Policy, Client};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use tracing::warn;

const POLYMARKET: &str = "https://gamma-api.polymarket.com";
/// The coins, and the row of monthly questions "What price will it hit?" about each.
const COINS: [(&str, &str); 2] = [
    ("BTC", "bitcoin-hit-price-monthly"),
    ("ETH", "ethereum-hit-price-monthly"),
];
/// In milliseconds, like all times here. It is not asked more often, also when it does not answer.
const PAUSE: i64 = 120_000;
/// Older odds are about another price.
const LONGEST: i64 = 3_600_000;
/// With less time left, the odds of the next month say more, if there are any.
const SOON_OVER: i64 = 3 * 86_400_000;
/// Nobody knows what people think when they bid and ask prices this far apart.
const WIDEST: f64 = 0.1;

/// The odds that this server knows, if it asks for them.
#[derive(Default)]
pub struct Crowd(OnceLock<Asker>);

struct Asker {
    http: Client,
    address: String,
    known: Mutex<Known>,
}

#[derive(Default)]
struct Known {
    asked_at: Option<i64>,
    odds: Vec<Odds>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Odds {
    pub symbol: &'static str,
    /// What they count until.
    pub ends: i64,
    pub at: i64,
    /// Prices above the one now, and below it. The nearest comes first.
    pub up: Vec<Chance>,
    pub down: Vec<Chance>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Chance {
    pub price: f64,
    /// That it is reached at least once.
    pub chance: f64,
}

/// Lets the page ask for the odds from now on.
pub fn start(crowd: &Crowd) -> Result<()> {
    crowd.start(POLYMARKET)
}

impl Crowd {
    fn start(&self, address: &str) -> Result<()> {
        let http = Client::builder()
            .no_proxy()
            .redirect(Policy::none())
            .timeout(Duration::from_secs(10))
            .build()?;
        let asker = Asker {
            http,
            address: address.to_owned(),
            known: Mutex::default(),
        };
        ensure!(self.0.set(asker).is_ok(), "the odds are already asked for");
        Ok(())
    }

    /// None when this server does not ask for them. A coin without odds is missing.
    pub async fn odds(&self) -> Option<Vec<Odds>> {
        Some(self.0.get()?.odds(Utc::now().timestamp_millis()).await)
    }
}

impl Asker {
    async fn odds(&self, now: i64) -> Vec<Odds> {
        // Others who look at the page wait for the same answer.
        let mut known = self.known.lock().await;
        if known.asked_at.is_none_or(|at| now - at >= PAUSE) {
            known.asked_at = Some(now);
            let [btc, eth] = COINS;
            let answers = tokio::join!(self.ask(btc, now), self.ask(eth, now));
            for (answer, (symbol, _)) in [answers.0, answers.1].into_iter().zip(COINS) {
                match answer {
                    Ok(odds) => {
                        known.odds.retain(|old| old.symbol != symbol);
                        known.odds.push(odds);
                    }
                    Err(error) => warn!("no new odds for {symbol}: {error:#}"),
                }
            }
        }
        known
            .odds
            .retain(|odds| now - odds.at < LONGEST && now < odds.ends);
        known.odds.clone()
    }

    async fn ask(&self, (symbol, series): (&'static str, &str), now: i64) -> Result<Odds> {
        let request = self.http.get(format!("{}/events", self.address)).query(&[
            ("series_slug", series),
            ("closed", "false"),
            ("limit", "10"),
        ]);
        let answer = request.send().await?.error_for_status()?;
        let events: Vec<Event> = answer.json().await?;
        let month = pick(events, now).context("there is no question about this month")?;
        let odds = month.odds(symbol, now);
        ensure!(
            !odds.up.is_empty() || !odds.down.is_empty(),
            "nobody bets on a price"
        );
        Ok(odds)
    }
}

/// A month with all the prices that one can bet on.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Event {
    end_date: DateTime<Utc>,
    #[serde(default)]
    markets: Vec<Market>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Market {
    question: String,
    /// It is over as soon as the price was there.
    #[serde(default)]
    closed: bool,
    /// What people bid and ask for a dollar that is paid if it happens. Nobody has to bid.
    #[serde(default)]
    best_bid: Option<f64>,
    #[serde(default)]
    best_ask: Option<f64>,
}

fn pick(mut events: Vec<Event>, now: i64) -> Option<Event> {
    events.retain(|event| event.ends() > now);
    events.sort_by_key(Event::ends);
    let lasts = events.iter().position(|e| e.ends() - now >= SOON_OVER);
    let last = events.len().checked_sub(1)?;
    Some(events.swap_remove(lasts.unwrap_or(last)))
}

impl Event {
    fn ends(&self) -> i64 {
        self.end_date.timestamp_millis()
    }

    fn odds(&self, symbol: &'static str, at: i64) -> Odds {
        let side = |up: bool| {
            let markets = self.markets.iter().filter(|market| !market.closed);
            let mut side: Vec<_> = markets
                .filter_map(|market| {
                    let (above, price) = price_in(&market.question)?;
                    let chance = market.chance().filter(|_| above == up)?;
                    Some(Chance { price, chance })
                })
                .collect();
            side.sort_by(|a, b| a.price.total_cmp(&b.price));
            if !up {
                side.reverse();
            }
            // Who reaches the farther price was at the nearer one before.
            let mut least = 1.0_f64;
            for point in &mut side {
                least = least.min(point.chance);
                point.chance = least;
            }
            side
        };
        Odds {
            symbol,
            ends: self.ends(),
            at,
            up: side(true),
            down: side(false),
        }
    }
}

impl Market {
    /// The middle between what is bid and asked.
    fn chance(&self) -> Option<f64> {
        let (bid, ask) = (self.best_bid.unwrap_or(0.0), self.best_ask?);
        let is_clear = (0.0..=ask).contains(&bid) && ask <= 1.0 && ask - bid <= WIDEST + 1e-9;
        is_clear.then_some((bid + ask) / 2.0)
    }
}

/// "Will Bitcoin reach $65,000 in January?" and "Will Bitcoin dip to $40,000 in January?": whether it
/// has to rise, and the price.
fn price_in(question: &str) -> Option<(bool, f64)> {
    let (before, after) = question.split_once('$')?;
    let above = if before.ends_with("reach ") {
        true
    } else if before.ends_with("dip to ") {
        false
    } else {
        return None;
    };
    let word = after.split([' ', '?']).next()?.replace(',', "");
    let (digits, times) = match word.strip_suffix(['k', 'K']) {
        Some(digits) => (digits, 1_000.0),
        None => (word.as_str(), 1.0),
    };
    let price = digits.parse::<f64>().ok()? * times;
    (price.is_finite() && price > 0.0).then_some((above, price))
}

#[cfg(test)]
mod tests {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    use axum::{extract::Query, http::StatusCode, routing::get, Json, Router};
    use serde_json::{json, Value};

    use super::*;

    const NOW: i64 = 1_798_856_841_000; // 2027-01-02 02:27:21 UTC
    const DAY: i64 = 86_400_000;

    fn market(question: &str, bid: Value, ask: Value) -> Value {
        json!({ "question": question, "closed": false, "bestBid": bid, "bestAsk": ask })
    }

    fn event(ends: &str, markets: &[Value]) -> Value {
        json!({ "slug": "what-price", "endDate": ends, "markets": markets })
    }

    fn january() -> Value {
        let mut reached = market(
            "Will Bitcoin dip to $47,500 in January?",
            json!(0.999),
            json!(1),
        );
        reached["closed"] = json!(true);
        event(
            "2027-02-01T05:00:00Z",
            &[
                market(
                    "Will Bitcoin reach $55,000 in January?",
                    json!(0.33),
                    json!(0.34),
                ),
                market(
                    "Will Bitcoin reach $50,000 in January?",
                    json!(0.73),
                    json!(0.74),
                ),
                market(
                    "Will Bitcoin reach $100k in January?",
                    Value::Null,
                    json!(0.004),
                ),
                market(
                    "Will Bitcoin dip to $42,500 in January?",
                    json!(0.53),
                    json!(0.54),
                ),
                market(
                    "Will Bitcoin dip to $45,000 in January?",
                    json!(0.76),
                    json!(0.78),
                ),
                reached,
                // These say nothing.
                market(
                    "Will Bitcoin reach $60,000 in January?",
                    json!(0.05),
                    json!(0.4),
                ),
                market(
                    "Will Bitcoin reach $62,500 in January?",
                    json!(0.07),
                    Value::Null,
                ),
                market(
                    "Will Bitcoin be at $61,000 on Friday?",
                    json!(0.1),
                    json!(0.11),
                ),
                market("Will Bitcoin reach a new high?", json!(0.1), json!(0.11)),
            ],
        )
    }

    fn read(events: &[Value]) -> Vec<Event> {
        serde_json::from_value(json!(events)).unwrap()
    }

    fn pairs(side: &[Chance]) -> Vec<(f64, f64)> {
        let round = |chance: f64| (chance * 1e4).round() / 1e4;
        side.iter().map(|p| (p.price, round(p.chance))).collect()
    }

    #[test]
    fn the_odds_of_a_month_begin_with_the_nearest_price() {
        let odds = read(&[january()])[0].odds("BTC", NOW);
        assert_eq!(
            pairs(&odds.up),
            [(50_000.0, 0.735), (55_000.0, 0.335), (100_000.0, 0.002)]
        );
        assert_eq!(pairs(&odds.down), [(45_000.0, 0.77), (42_500.0, 0.535)]);
        assert_eq!(odds.ends, 1_801_458_000_000);
    }

    #[test]
    fn a_farther_price_is_never_likelier() {
        let markets = [
            market(
                "Will Ethereum reach $1,800 in January?",
                json!(0.4),
                json!(0.42),
            ),
            market(
                "Will Ethereum reach $1,900 in January?",
                json!(0.45),
                json!(0.5),
            ),
            market(
                "Will Ethereum reach $2,000 in January?",
                json!(0.2),
                json!(0.22),
            ),
        ];
        let odds = read(&[event("2027-02-01T05:00:00Z", &markets)])[0].odds("ETH", NOW);
        assert_eq!(
            pairs(&odds.up),
            [(1_800.0, 0.41), (1_900.0, 0.41), (2_000.0, 0.21)]
        );
    }

    #[test]
    fn the_last_days_of_a_month_look_at_the_next_one() {
        let of = |ends: &[&str], now: i64| {
            let events: Vec<_> = ends.iter().map(|ends| event(ends, &[])).collect();
            pick(read(&events), now).map(|event| event.ends())
        };
        let (january, february) = ("2027-02-01T05:00:00Z", "2027-03-01T05:00:00Z");
        let ends = 1_801_458_000_000;
        let next = of(&[february], NOW).unwrap();
        assert!(next > ends);
        assert_eq!(of(&[february, january], NOW), Some(ends));
        assert_eq!(of(&[february, january], ends - 3 * DAY), Some(ends));
        assert_eq!(of(&[february, january], ends - 3 * DAY + 1), Some(next));
        // While there is no next one, the old one is all there is.
        assert_eq!(of(&[january], ends - 1), Some(ends));
        assert_eq!(of(&[january], ends), None);
        assert_eq!(of(&[], NOW), None);
    }

    #[test]
    fn prices_are_read_as_people_write_them() {
        for (question, price) in [
            (
                "Will Bitcoin reach $150k in April?",
                Some((true, 150_000.0)),
            ),
            (
                "Will Bitcoin reach $135K in August?",
                Some((true, 135_000.0)),
            ),
            ("Will Ethereum dip to $1,850.50?", Some((false, 1_850.5))),
            ("Will Ethereum dip to $ in May?", None),
            ("Will Ethereum dip to $0 in May?", None),
            ("Will Ethereum reach $inf in May?", None),
            ("Will Ethereum outperform Bitcoin?", None),
        ] {
            assert_eq!(price_in(question), price, "{question}");
        }
    }

    /// A Polymarket that counts the questions, and answers none about ETH once `fails` is set.
    async fn polymarket(fails: usize) -> (Asker, Arc<AtomicUsize>) {
        let count = Arc::new(AtomicUsize::new(0));
        let asked = count.clone();
        let answer = move |Query(query): Query<Vec<(String, String)>>| {
            let number = asked.fetch_add(1, Ordering::SeqCst);
            async move {
                assert!(query.contains(&("closed".into(), "false".into())));
                let about_btc = query.contains(&("series_slug".into(), COINS[0].1.into()));
                if number >= fails && !about_btc {
                    return Err(StatusCode::BAD_GATEWAY);
                }
                Ok(Json(json!([january()])))
            }
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new().route("/events", get(answer));
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let crowd = Crowd::default();
        crowd.start(&address).unwrap();
        assert!(crowd.start(&address).is_err());
        (crowd.0.into_inner().unwrap(), count)
    }

    #[tokio::test]
    async fn it_is_asked_rarely_and_old_odds_are_forgotten() {
        let (asker, count) = polymarket(2).await;
        let names = |odds: Vec<Odds>| odds.iter().map(|o| o.symbol).collect::<Vec<_>>();
        let both = asker.odds(NOW).await;
        assert!(both.iter().all(|odds| odds.at == NOW && odds.up.len() == 3));
        assert_eq!(names(both), ["BTC", "ETH"]);
        asker.odds(NOW + PAUSE - 1).await;
        assert_eq!(count.load(Ordering::SeqCst), 2);

        // From now on there is no answer about ETH. What was known of it counts for an hour.
        let later = asker.odds(NOW + PAUSE).await;
        assert_eq!(count.load(Ordering::SeqCst), 4);
        let at = |symbol| later.iter().find(|o| o.symbol == symbol).map(|o| o.at);
        assert_eq!((at("BTC"), at("ETH")), (Some(NOW + PAUSE), Some(NOW)));
        assert_eq!(names(asker.odds(NOW + LONGEST).await), ["BTC"]);
    }

    #[tokio::test]
    async fn without_a_start_nobody_is_asked() {
        assert_eq!(Crowd::default().odds().await, None);
    }
}
