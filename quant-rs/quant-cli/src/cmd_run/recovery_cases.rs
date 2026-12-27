//! Selected traces from verification/orders/PaperOrders.tla against the Rust
//! runner. Every attempt reopens the real ledger, discarding the in-memory OMS.

use super::execution::{self, Book};
use chrono::NaiveDate;
use quant_oms::{
    AccountInfo, Broker, BrokerError, BrokerOrder, BrokerPosition, Order, OrderManagementSystem,
    OrderSide, OrderStatus, SqliteStateStore,
};
use quant_risk::ExposureLimits;
use std::{cell::RefCell, collections::HashMap, path::Path};

mod faults;

/// Also run by the fault campaign driver with --exact and --nocapture.
#[test]
fn antithesis_recovery() {
    faults::run();
}

const NAV: f64 = 3_200.;
const PRICE: f64 = 100.;

fn first() -> NaiveDate {
    NaiveDate::from_ymd_opt(2026, 3, 30).unwrap()
}

fn prices() -> HashMap<String, f64> {
    HashMap::from([("AAA".into(), PRICE), ("BBB".into(), PRICE)])
}

struct Paper<D = tempfile::TempDir> {
    dir: D,
    fault: Option<faults::Cut>,
    posts: RefCell<Vec<(String, Order)>>,
    fail_post: Option<usize>,
    second_ack: Option<&'static str>,
    reports: HashMap<String, BrokerOrder>,
    open: bool,
    held: [f64; 2],
}

impl Paper {
    fn new(fail_post: Option<usize>) -> Self {
        Self::at(tempfile::tempdir().unwrap(), fail_post)
    }
}

impl<D: AsRef<Path>> Paper<D> {
    fn at(dir: D, fail_post: Option<usize>) -> Self {
        Self {
            dir,
            fault: None,
            posts: RefCell::default(),
            fail_post,
            second_ack: None,
            reports: HashMap::new(),
            open: false,
            held: [0., 0.],
        }
    }

    fn restart(&self) -> OrderManagementSystem {
        let store = SqliteStateStore::new(self.dir.as_ref().join("ledger.sqlite")).unwrap();
        let mut oms = OrderManagementSystem::new(Some(store));
        oms.restore_state().unwrap();
        oms
    }

    fn reconcile(&self, oms: &mut OrderManagementSystem) -> anyhow::Result<Book> {
        execution::reconcile(oms, Some(self), &prices(), NAV)
    }

    fn batch(&self, session: NaiveDate, target_shares: [u32; 2]) -> anyhow::Result<()> {
        let mut oms = self.restart();
        let book = self.reconcile(&mut oms)?;
        let targets = ["AAA", "BBB"]
            .into_iter()
            .zip(target_shares)
            .map(|(s, qty)| (s.to_owned(), f64::from(qty) * PRICE / NAV))
            .collect();
        let plan = execution::plan(
            &book,
            &targets,
            &prices(),
            NAV,
            1.,
            0.,
            &ExposureLimits::default(),
        )?;
        execution::execute(
            &mut oms,
            Some(self),
            book,
            &prices(),
            plan,
            execution::Session {
                date: session,
                capital: NAV,
                risk: super::RiskLimits {
                    max_drawdown: 0.08,
                    daily_halt: -0.03,
                },
            },
        )
        .map(|_| ())
    }

    fn report(&mut self, slot: usize, status: OrderStatus, filled: f64) -> String {
        let posts = self.posts.borrow();
        let order = &posts[slot].1;
        self.reports.insert(
            order.id.clone(),
            BrokerOrder {
                id: format!("broker-{slot}"),
                client_order_id: order.id.clone(),
                symbol: order.symbol.clone(),
                side: order.side,
                quantity: order.quantity,
                filled_quantity: filled,
                avg_fill_price: if filled > 0. { PRICE } else { 0. },
                status,
            },
        );
        order.id.clone()
    }

    fn assert_unsettled(&self, a: &str, b: &str) {
        let oms = self.restart();
        let acknowledged = oms.get_order(a).unwrap();
        assert_eq!(acknowledged.status, OrderStatus::Submitted);
        assert_eq!(acknowledged.broker_order_id.as_deref(), Some("broker-0"));
        let pending = oms.get_order(b).unwrap();
        assert_eq!(pending.status, OrderStatus::Pending);
        assert!(pending.broker_order_id.is_none());
        assert_eq!(oms.get_active_orders().len(), 2);
        assert!(oms.get_all_positions().is_empty());
        assert_eq!(oms.cash(), NAV);
        assert_eq!(self.posts.borrow().len(), 2);
        assert_eq!(
            oms.state_store()
                .unwrap()
                .load_metadata("execution_session")
                .unwrap(),
            Some(first().to_string())
        );
    }
}

impl<D: AsRef<Path>> Broker for Paper<D> {
    fn submit_order(&self, order: &Order) -> Result<String, BrokerError> {
        // DurableBeforePost: an independent reader must see the committed
        // session and the pending intent before the broker sees an attempt.
        let reader =
            SqliteStateStore::open_read_only(self.dir.as_ref().join("ledger.sqlite")).unwrap();
        let session = reader.load_metadata("execution_session").unwrap().unwrap();
        let intents = reader.load_orders().unwrap();
        let durable = intents.iter().find(|o| o.id == order.id).unwrap();
        assert_eq!(durable.status, OrderStatus::Pending);
        assert_eq!(durable.symbol, order.symbol);
        assert_eq!(durable.side, order.side);
        let terms = match order.side {
            OrderSide::Buy => (quant_oms::OrderType::Limit, Some(PRICE)),
            OrderSide::Sell => (quant_oms::OrderType::Market, None),
        };
        assert_eq!((durable.order_type, durable.limit_price), terms);
        assert_eq!((order.order_type, order.limit_price), terms);
        assert!(durable.broker_order_id.is_none());
        assert!(intents
            .iter()
            .all(|o| o.id == order.id || o.status != OrderStatus::Pending));
        assert_eq!(durable.quantity, order.quantity);
        if let Some(cut) = self.fault {
            assert_eq!(order.side, OrderSide::Buy);
            cut.before_post();
        } else {
            assert_eq!(order.quantity, 2.);
        }
        let mut posts = self.posts.borrow_mut();
        // AtMostOnePost counts logical slots, even across fresh client IDs.
        assert!(!posts
            .iter()
            .any(|(date, prior)| date == &session && prior.symbol == order.symbol));
        let slot = posts.len();
        posts.push((session, order.clone()));
        if let Some(cut) = self.fault {
            cut.accepted(self.dir.as_ref(), slot, &posts[slot]);
        }
        if self.fail_post == Some(slot) {
            return Err(BrokerError::Api {
                status: 422,
                message: "invalid request".into(),
            });
        }
        if slot == 1 {
            if let Some(id) = self.second_ack {
                return Ok(id.into());
            }
        }
        Ok(format!("broker-{slot}"))
    }

    fn get_account(&self) -> Result<AccountInfo, BrokerError> {
        let cash = NAV - PRICE * self.held.iter().sum::<f64>();
        Ok(AccountInfo {
            id: "fixture".into(),
            equity: NAV,
            last_equity: NAV,
            cash,
            buying_power: cash,
            portfolio_value: NAV,
            currency: "USD".into(),
            status: "ACTIVE".into(),
        })
    }

    fn get_positions(&self) -> Result<Vec<BrokerPosition>, BrokerError> {
        if let Some(cut) = self.fault {
            cut.before_positions();
        }
        Ok(["AAA", "BBB"]
            .into_iter()
            .zip(self.held)
            .filter(|(_, qty)| *qty > 0.)
            .map(|(symbol, qty)| BrokerPosition {
                symbol: symbol.into(),
                qty,
                avg_entry_price: PRICE,
                market_value: PRICE * qty,
                unrealized_pl: 0.,
            })
            .collect())
    }

    fn has_open_orders(&self) -> Result<bool, BrokerError> {
        Ok(self.open)
    }

    fn get_order_by_client_id(&self, id: &str) -> Result<BrokerOrder, BrokerError> {
        self.reports.get(id).cloned().ok_or(BrokerError::Api {
            status: 404,
            message: "no record".into(),
        })
    }

    fn cancel_order(&self, _: &str) -> Result<(), BrokerError> {
        panic!("recovery must never cancel an unknown order")
    }
}

#[test]
fn cancelled_cumulative_report_only_applies_the_delta_after_a_persisted_partial_fill() {
    // Quantity and the remaining inventory are independent decimal fixtures.
    // One 1e-9 share tick must neither vanish nor be counted twice.
    for (cumulative, remaining, valid) in [
        (1., 1., true),
        (1.5, 0.5, true),
        (1.000000001, 0.999999999, true),
        (0.999999999, 1., false),
        (2.000000001, 0., false),
    ] {
        for side in [OrderSide::Buy, OrderSide::Sell] {
            let mut paper = Paper::new(None);
            paper.batch(first(), [2, 0]).unwrap();
            let slot = if side == OrderSide::Sell {
                // Start the sale with the two shares bought yesterday.
                paper.report(0, OrderStatus::Filled, 2.);
                paper.held[0] = 2.;
                paper.batch(first().succ_opt().unwrap(), [0, 0]).unwrap();
                1
            } else {
                0
            };
            let id = paper.report(slot, OrderStatus::Cancelled, cumulative);
            {
                let mut oms = paper.restart();
                let order = oms.get_order(&id).unwrap();
                assert_eq!(order.side, side);
                oms.on_fill(quant_oms::Fill {
                    fill_id: "prior-execution".into(),
                    order_id: id.clone(),
                    broker_order_id: order.broker_order_id.clone().unwrap(),
                    symbol: "AAA".into(),
                    side,
                    quantity: 1.,
                    price: PRICE,
                    filled_at: chrono::Utc::now(),
                    commission: 0.,
                })
                .unwrap();
                // The event updates orders and positions. The broker cash
                // snapshot is recorded separately before this restart.
                oms.state_store()
                    .unwrap()
                    .save_metadata("cash", &(NAV - PRICE).to_string())
                    .unwrap();
            }
            let before = paper.restart();
            let prior_update = before.get_order(&id).unwrap().updated_at;
            assert_eq!(
                before.get_order(&id).unwrap().status,
                OrderStatus::PartiallyFilled
            );
            assert_eq!(before.get_position("AAA").unwrap().quantity, 1.);
            assert_eq!(before.cash(), NAV - PRICE);
            drop(before);

            paper.held[0] = if side == OrderSide::Sell {
                remaining
            } else {
                // For a stale lower report keep the true holding. Even a
                // matching position cannot make a backwards total valid.
                cumulative.max(1.)
            };
            for _ in 0..2 {
                let result = paper.reconcile(&mut paper.restart());
                let restored = paper.restart();
                let order = restored.get_order(&id).unwrap();
                let held = if valid {
                    result.unwrap();
                    assert_eq!(order.status, OrderStatus::Cancelled);
                    assert_eq!(order.filled_quantity, cumulative);
                    // A restart with no broker history cannot apply it again.
                    paper.reports.clear();
                    paper.held[0]
                } else {
                    assert!(result.is_err(), "{side:?} accepted {cumulative}");
                    assert_eq!(order.status, OrderStatus::PartiallyFilled);
                    assert_eq!(order.filled_quantity, 1.);
                    assert_eq!(order.updated_at, prior_update);
                    1.
                };
                assert_eq!(restored.get_position("AAA").unwrap().quantity, held);
                assert_eq!(restored.cash(), NAV - PRICE * held);
                let fills = restored.state_store().unwrap().load_fills().unwrap();
                assert_eq!(fills.len(), 1);
                assert_eq!(fills[0].fill_id, "prior-execution");
                assert_eq!(paper.posts.borrow().len(), slot + 1);
            }
        }
    }
}

#[test]
fn crash_after_claim_or_intent_never_replays_the_session() {
    for persisted in [false, true] {
        let paper = Paper::new(None);
        {
            // Stop at each durable boundary before the first POST.
            let mut oms = paper.restart();
            paper.reconcile(&mut oms).unwrap();
            assert!(oms.state_store().unwrap().claim_session(first()).unwrap());
            if persisted {
                oms.submit_order(Order::new(
                    "AAA",
                    OrderSide::Buy,
                    2.,
                    quant_oms::OrderType::Market,
                ))
                .unwrap();
            }
        }
        assert!(paper.batch(first(), [2, 2]).is_err());
        assert!(paper.posts.borrow().is_empty());
        let retry = paper.batch(first().succ_opt().unwrap(), [2, 2]);
        if persisted {
            // A missing record cannot prove that the first POST never arrived.
            assert!(retry.is_err());
            assert!(paper.posts.borrow().is_empty());
            assert_eq!(paper.restart().get_active_orders().len(), 1);
        } else {
            retry.unwrap();
            assert_eq!(paper.posts.borrow().len(), 2);
        }
    }
}

#[test]
fn invalid_first_post_abandons_the_batch_and_missing_record_blocks_restarts() {
    let paper = Paper::new(Some(0));
    for day in [first(), first(), first().succ_opt().unwrap()] {
        assert!(paper.batch(day, [2, 2]).is_err());
        let oms = paper.restart();
        assert_eq!(oms.get_all_orders().len(), 1);
        assert_eq!(oms.get_active_orders()[0].status, OrderStatus::Pending);
        assert_eq!(paper.posts.borrow().len(), 1);
    }
}

#[test]
fn two_slot_recovery_checks_the_whole_snapshot_and_applies_terminal_deltas_once() {
    let mut paper = Paper::new(Some(1));
    let next = first().succ_opt().unwrap();
    assert!(paper.batch(first(), [2, 2]).is_err());
    let a = paper.report(0, OrderStatus::Cancelled, 1.);
    let b = paper.report(1, OrderStatus::Rejected, 0.);
    paper.held = [1., 0.];

    // NoTradingWhileUnresolved: failure on either slot must roll back both.
    let good = paper.reports[&a].clone();
    let corrupt: [fn(&mut BrokerOrder); 10] = [
        |r| r.id = "wrong-remote".into(),
        |r| r.client_order_id = "wrong-client".into(),
        |r| r.symbol = "BBB".into(),
        |r| r.side = OrderSide::Sell,
        |r| r.quantity = 3.,
        |r| r.filled_quantity = 3.,
        |r| r.avg_fill_price = 0.,
        |r| r.status = OrderStatus::PartiallyFilled,
        |r| r.status = OrderStatus::Filled,
        |r| r.status = OrderStatus::Rejected,
    ];
    for change in corrupt {
        let mut invalid = good.clone();
        change(&mut invalid);
        paper.reports.insert(a.clone(), invalid);
        assert!(
            paper.batch(next, [3, 2]).is_err(),
            "accepted {:?}",
            paper.reports[&a]
        );
        paper.assert_unsettled(&a, &b);
    }
    paper.reports.insert(a.clone(), good);
    paper.held = [2., 0.];
    assert!(paper.batch(next, [3, 2]).is_err());
    paper.assert_unsettled(&a, &b);
    paper.held = [1., 0.];
    paper.open = true;
    assert!(paper.batch(next, [3, 2]).is_err());
    paper.assert_unsettled(&a, &b);
    paper.open = false;

    // Matching terminal reports settle both intents. A replay of the claimed
    // day still cannot submit new orders even with fresh client IDs.
    assert!(paper.batch(first(), [3, 2]).is_err());
    let restored = paper.restart();
    assert_eq!(
        restored.get_order(&a).unwrap().status,
        OrderStatus::Cancelled
    );
    assert_eq!(
        restored.get_order(&b).unwrap().status,
        OrderStatus::Rejected
    );
    assert_eq!(restored.get_position("AAA").unwrap().quantity, 1.);
    assert_eq!(restored.cash(), NAV - PRICE);
    assert!(restored.get_active_orders().is_empty());
    assert_eq!(paper.posts.borrow().len(), 2);
    drop(restored);

    // NoDoubleCount: remove all old reports before a second session and
    // repeat reconciliation with no broker history after the final commit.
    paper.reports.clear();
    paper.batch(next, [3, 2]).unwrap();
    paper.report(2, OrderStatus::Filled, 2.);
    paper.report(3, OrderStatus::Filled, 2.);
    paper.held = [3., 2.];
    for _ in 0..2 {
        let book = paper.reconcile(&mut paper.restart()).unwrap();
        assert_eq!(book.positions["AAA"].quantity, 3.);
        assert_eq!(book.positions["BBB"].quantity, 2.);
        assert_eq!(book.cash, NAV - 5. * PRICE);
        assert!(paper.restart().get_active_orders().is_empty());
        paper.reports.clear();
    }
    let posts = paper.posts.borrow();
    assert_eq!(posts.len(), 4);
    for (day, batch) in [first(), next].into_iter().zip(posts.chunks_exact(2)) {
        assert_eq!(batch[0].0, day.to_string());
        assert_eq!(batch[1].0, day.to_string());
        assert_eq!(batch[0].1.symbol, "AAA");
        assert_eq!(batch[1].1.symbol, "BBB");
    }
}

#[test]
fn conflicting_remote_ids_preserve_the_acknowledged_and_pending_intents() {
    // The second POST either fails with HTTP 422 or returns an invalid ID.
    for second_ack in [None, Some("broker-0"), Some(""), Some("  ")] {
        let mut paper = Paper::new(second_ack.is_none().then_some(1));
        paper.second_ack = second_ack;
        assert!(paper.batch(first(), [2, 2]).is_err());
        let a = paper.report(0, OrderStatus::Cancelled, 1.);
        let b = paper.report(1, OrderStatus::Rejected, 0.);
        paper.held = [1., 0.];
        paper.assert_unsettled(&a, &b);

        // Both terminal reports have correct client IDs and the combined
        // position matches, but the second cannot claim the first broker ID.
        paper.reports.get_mut(&b).unwrap().id = "broker-0".into();
        let next = first().succ_opt().unwrap();
        assert!(paper.batch(next, [3, 2]).is_err());
        paper.assert_unsettled(&a, &b);

        paper.reports.get_mut(&b).unwrap().id = "broker-1".into();
        paper.batch(next, [3, 2]).unwrap();
        assert_eq!(paper.posts.borrow().len(), 4);
    }
}

#[test]
fn two_previously_unassigned_reports_cannot_share_an_id() {
    let mut paper = Paper::new(None);
    let mut oms = paper.restart();
    paper.reconcile(&mut oms).unwrap();
    assert!(oms.state_store().unwrap().claim_session(first()).unwrap());
    for symbol in ["AAA", "BBB"] {
        let id = oms
            .submit_order(Order::new(
                symbol,
                OrderSide::Buy,
                2.,
                quant_oms::OrderType::Market,
            ))
            .unwrap();
        paper.reports.insert(
            id.clone(),
            BrokerOrder {
                id: "same-broker-id".into(),
                client_order_id: id,
                symbol: symbol.into(),
                side: OrderSide::Buy,
                quantity: 2.,
                filled_quantity: 0.,
                avg_fill_price: 0.,
                status: OrderStatus::Rejected,
            },
        );
    }
    drop(oms);
    let err = paper
        .batch(first().succ_opt().unwrap(), [2, 2])
        .unwrap_err();
    assert!(err.to_string().contains("identity"));
    assert!(paper.posts.borrow().is_empty());
    assert_eq!(paper.restart().get_active_orders().len(), 2);
}

/// Each row is a reachable checking state in RecoveryCases.tla after both
/// first-session POST attempts. The expected decision comes from TLC's
/// successors, independent of the Rust predicates for accepting a report.
#[test]
fn reconcile_tlc_observations() {
    const CASES: &str = include_str!("../../../verification/orders/recovery.tsv");
    let mut settled = 0;
    let mut blocked = 0;
    for row in CASES.lines().skip(1) {
        let [second, a, b, observation, qty_a, qty_b, decision]: [&str; 7] =
            row.split('\t').collect::<Vec<_>>().try_into().unwrap();
        let fail_post = match second {
            "pending" => Some(1),
            "submitted" => None,
            _ => panic!("invalid acknowledgement {row}"),
        };
        let mut paper = Paper::new(fail_post);
        assert_eq!(
            paper.batch(first(), [2, 2]).is_err(),
            fail_post.is_some(),
            "{row}"
        );
        assert_eq!(paper.posts.borrow().len(), 2, "{row}");
        for (slot, remote) in [a, b].into_iter().enumerate() {
            let (status, quantity) = match remote {
                "missing" => continue,
                "open" => (OrderStatus::Accepted, 0.),
                "partial" => (OrderStatus::PartiallyFilled, 1.),
                "rejected" => (OrderStatus::Rejected, 0.),
                "cancelledPartial" => (OrderStatus::Cancelled, 1.),
                "filled" => (OrderStatus::Filled, 2.),
                _ => panic!("invalid broker state {row}"),
            };
            paper.report(slot, status, quantity);
        }
        paper.held = [qty_a.parse().unwrap(), qty_b.parse().unwrap()];
        let ids = {
            let posts = paper.posts.borrow();
            [posts[0].1.id.clone(), posts[1].1.id.clone()]
        };
        // A stale open-order listing must not mask a nonterminal report.
        match observation {
            "ok" | "badPosition" => (), // Reported quantities are already in the fixture.
            "badIdentity" => {
                paper.reports.get_mut(&ids[0]).unwrap().client_order_id = "other".into()
            }
            "unavailable" => paper.reports.clear(),
            "collision" => paper.reports.get_mut(&ids[1]).unwrap().id = "broker-0".into(),
            _ => panic!("invalid observation {row}"),
        }
        let result = paper.reconcile(&mut paper.restart());
        let restored = paper.restart();
        match decision {
            "block" => {
                blocked += 1;
                assert!(result.is_err(), "unexpected settlement {row}");
                assert_eq!(restored.cash(), NAV, "{row}");
                assert!(restored.get_all_positions().is_empty(), "{row}");
                assert_eq!(restored.get_active_orders().len(), 2, "{row}");
                for (slot, id) in ids.iter().enumerate() {
                    let order = restored.get_order(id).unwrap();
                    assert_eq!(order.filled_quantity, 0., "{row}");
                    assert_eq!(
                        order.status == OrderStatus::Pending,
                        fail_post == Some(slot),
                        "{row}"
                    );
                }
            }
            "settle" => {
                settled += 1;
                let first_book = result.unwrap_or_else(|e| panic!("blocked {row} with {e}"));
                assert!(restored.get_active_orders().is_empty(), "{row}");
                let cash = NAV - PRICE * paper.held.iter().sum::<f64>();
                assert_eq!(first_book.cash, cash, "{row}");
                assert_eq!(restored.cash(), cash, "{row}");
                for (i, symbol) in ["AAA", "BBB"].iter().enumerate() {
                    let expected = paper.held[i];
                    let order = restored.get_order(&ids[i]).unwrap();
                    assert_eq!(order.status, paper.reports[&ids[i]].status, "{row}");
                    assert_eq!(order.filled_quantity, expected, "{row}");
                    assert_eq!(
                        restored.get_position(symbol).map_or(0., |p| p.quantity),
                        expected,
                        "{row}"
                    );
                }
                paper.reports.clear();
                let again = paper.reconcile(&mut paper.restart()).unwrap();
                assert_eq!(again.cash, cash, "{row}");
            }
            _ => panic!("invalid decision {row}"),
        }
        assert_eq!(paper.posts.borrow().len(), 2, "{row}");
    }
    assert_eq!((settled, blocked), (18, 252));
    println!(
        "Rust recovery agreed with TLC on {settled} settlements and {blocked} blocked snapshots"
    );
}
