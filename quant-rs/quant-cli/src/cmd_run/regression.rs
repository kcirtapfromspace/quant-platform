//! Deterministic daily sessions with a local ledger and an in-process broker.
//! These tests never read credentials, query a market feed, or place orders.

use super::*;
use quant_data::OhlcvRecord;
use quant_oms::{
    AccountInfo, BrokerError, BrokerOrder, BrokerPosition, Order, OrderSide, OrderStatus, Position,
};
use std::cell::RefCell;
use std::path::Path;

fn day() -> NaiveDate {
    "2026-03-30".parse().unwrap()
}

fn market(last_day: NaiveDate, raw_price: f64) -> MarketDataStore {
    let market = MarketDataStore::open(":memory:").unwrap();
    let rows = (0..95)
        .map(|i| last_day - chrono::Duration::days(i))
        .filter(|date| !matches!(date.weekday(), Weekday::Sat | Weekday::Sun))
        .map(|date| OhlcvRecord {
            symbol: "ABC".into(),
            date,
            open: raw_price,
            high: raw_price,
            low: raw_price,
            close: raw_price,
            volume: 1_000.,
            // A split-adjusted indicator series must never size today's order.
            adj_close: 50. - (last_day - date).num_days() as f64 / 10.,
        })
        .collect::<Vec<_>>();
    market.upsert(&rows).unwrap();
    market
}

fn open(path: &Path) -> OrderManagementSystem {
    OrderManagementSystem::new(Some(SqliteStateStore::new(path).unwrap()))
}

fn cycle(
    prices: &MarketDataStore,
    oms: &mut OrderManagementSystem,
    broker: Option<&dyn Broker>,
    session: NaiveDate,
    metrics: &Path,
) -> anyhow::Result<(usize, usize)> {
    do_rebalance(
        prices,
        oms,
        broker,
        RebalanceConfig {
            universe: &["ABC".into()],
            portfolio_cash: 10_000.,
            session,
            risk: RiskLimits {
                max_drawdown: 0.08,
                daily_halt: -0.03,
            },
            policy: Policy {
                method: OptimizationMethod::EqualWeight,
                forecast: Forecast::default(),
                cost: 0.,
            },
            signal_filter: &SignalFilter::parse("momentum").unwrap(),
            lookback_days: 50,
            min_order_value: 1.,
            metrics_file: metrics.to_str().unwrap(),
            state_file: None,
        },
    )
}

struct PaperBroker {
    account: Option<AccountInfo>,
    positions: Vec<BrokerPosition>,
    reports: Vec<BrokerOrder>,
    outstanding: bool,
    lose_response: bool,
    posted: RefCell<Vec<Order>>,
}

impl Default for PaperBroker {
    fn default() -> Self {
        Self {
            account: Some(AccountInfo {
                id: "test-account".into(),
                equity: 10_000.,
                last_equity: 10_000.,
                cash: 10_000.,
                buying_power: 10_000.,
                portfolio_value: 10_000.,
                currency: "USD".into(),
                status: "ACTIVE".into(),
            }),
            positions: vec![],
            reports: vec![],
            outstanding: false,
            lose_response: false,
            posted: RefCell::default(),
        }
    }
}

impl Broker for PaperBroker {
    fn submit_order(&self, order: &Order) -> Result<String, BrokerError> {
        self.posted.borrow_mut().push(order.clone());
        if self.lose_response {
            return Err(BrokerError::Config("lost acknowledgement".into()));
        }
        Ok(format!("remote-{}", self.posted.borrow().len()))
    }
    fn get_account(&self) -> Result<AccountInfo, BrokerError> {
        self.account
            .clone()
            .ok_or_else(|| BrokerError::Config("unreachable account".into()))
    }
    fn get_positions(&self) -> Result<Vec<BrokerPosition>, BrokerError> {
        Ok(self.positions.clone())
    }
    fn has_open_orders(&self) -> Result<bool, BrokerError> {
        Ok(self.outstanding)
    }
    fn get_order_by_client_id(&self, id: &str) -> Result<BrokerOrder, BrokerError> {
        self.reports
            .iter()
            .find(|order| order.client_order_id == id)
            .cloned()
            .ok_or_else(|| BrokerError::Config("unknown intent".into()))
    }
    fn cancel_order(&self, _: &str) -> Result<(), BrokerError> {
        panic!("unexpected cancellation")
    }
}

fn position(qty: f64) -> BrokerPosition {
    BrokerPosition {
        symbol: "ABC".into(),
        qty,
        avg_entry_price: 100.,
        market_value: qty * 100.,
        unrealized_pl: 0.,
    }
}

#[test]
fn same_day_and_next_session_do_not_repurchase_a_reconciled_local_book() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("oms.db");
    let metrics = dir.path().join("metrics.prom");
    let next = day().succ_opt().unwrap();
    let prices = market(next, 100.);
    let mut oms = open(&db);
    assert_eq!(
        cycle(&prices, &mut oms, None, day(), &metrics).unwrap(),
        (1, 0)
    );
    assert_eq!(oms.get_position("ABC").unwrap().quantity, 10.);
    assert_eq!(oms.cash(), 9_000.);
    drop(oms);
    let mut restarted = open(&db);
    assert_eq!(
        cycle(&prices, &mut restarted, None, day(), &metrics).unwrap(),
        (0, 0)
    );
    assert_eq!(
        cycle(&prices, &mut restarted, None, next, &metrics).unwrap(),
        (0, 0)
    );
    assert_eq!(restarted.get_all_orders().len(), 1);
    let store = SqliteStateStore::open_read_only(&db).unwrap();
    assert_eq!(store.load_fills().unwrap().len(), 1);
    assert_eq!(store.last_rebalance_date().unwrap(), Some(next));
    assert_eq!(
        store.load_metadata("cash").unwrap().as_deref(),
        Some("9000")
    );
    assert_eq!(store.load_positions().unwrap()["ABC"].market_price, 100.);
    assert_eq!(
        store.load_risk_metadata().unwrap()["risk_last_nav"],
        "10000"
    );
}

#[test]
fn restart_after_lost_ack_blocks_until_matching_fill_then_avoids_duplicate() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("oms.db");
    let metrics = dir.path().join("metrics.prom");
    let next = day().succ_opt().unwrap();
    let prices = market(next, 100.);
    let mut broker = PaperBroker {
        lose_response: true,
        ..Default::default()
    };
    let mut oms = open(&db);
    assert!(cycle(&prices, &mut oms, Some(&broker), day(), &metrics).is_err());
    let intent = broker.posted.borrow()[0].clone();
    assert_eq!(intent.quantity, 10.);
    assert_eq!(intent.order_type, quant_oms::OrderType::Limit);
    assert_eq!(intent.time_in_force, quant_oms::TimeInForce::Day);
    assert_eq!(intent.limit_price, Some(100.));
    assert_eq!(
        oms.get_order(&intent.id).unwrap().status,
        OrderStatus::Pending
    );
    drop(oms);
    let mut oms = open(&db);
    assert!(cycle(&prices, &mut oms, Some(&broker), day(), &metrics).is_err());
    broker.outstanding = true;
    assert!(cycle(&prices, &mut oms, Some(&broker), next, &metrics).is_err());
    broker.outstanding = false;
    broker.reports.push(BrokerOrder {
        id: "remote-1".into(),
        client_order_id: intent.id.clone(),
        symbol: "ABC".into(),
        side: OrderSide::Buy,
        quantity: 10.,
        filled_quantity: 10.,
        avg_fill_price: 100.,
        status: OrderStatus::Filled,
    });
    // A settled report alone cannot explain a missing position.
    assert!(cycle(&prices, &mut oms, Some(&broker), next, &metrics).is_err());
    broker.positions.push(position(10.));
    broker.account.as_mut().unwrap().cash = 9_000.;
    assert_eq!(
        cycle(&prices, &mut oms, Some(&broker), next, &metrics).unwrap(),
        (0, 0)
    );
    assert_eq!(broker.posted.borrow().len(), 1);
    assert_eq!(
        oms.get_order(&intent.id).unwrap().status,
        OrderStatus::Filled
    );
    assert_eq!(oms.get_position("ABC").unwrap().quantity, 10.);
    assert_eq!(oms.cash(), 9_000.);
    assert!(execution::reconcile(&mut oms, None, &HashMap::new(), 10_000.).is_err());
}

#[test]
fn partial_fill_after_cancel_only_orders_the_remainder() {
    let dir = tempfile::tempdir().unwrap();
    let metrics = dir.path().join("metrics.prom");
    let next = day().succ_opt().unwrap();
    let prices = market(next, 100.);
    let mut broker = PaperBroker::default();
    let mut oms = OrderManagementSystem::new_in_memory().unwrap();
    cycle(&prices, &mut oms, Some(&broker), day(), &metrics).unwrap();
    let intent = broker.posted.borrow()[0].clone();
    broker.reports.push(BrokerOrder {
        id: "remote-1".into(),
        client_order_id: intent.id.clone(),
        symbol: "ABC".into(),
        side: OrderSide::Buy,
        quantity: 10.,
        filled_quantity: 4.,
        avg_fill_price: 100.,
        status: OrderStatus::PartiallyFilled,
    });
    broker.positions.push(position(4.));
    broker.account.as_mut().unwrap().cash = 9600.;
    assert!(cycle(&prices, &mut oms, Some(&broker), next, &metrics).is_err());
    broker.reports[0].status = OrderStatus::Cancelled;
    assert_eq!(
        cycle(&prices, &mut oms, Some(&broker), next, &metrics).unwrap(),
        (1, 0)
    );
    assert_eq!(broker.posted.borrow()[1].quantity, 6.);
    assert_eq!(oms.get_order(&intent.id).unwrap().filled_quantity, 4.);
    assert_eq!(oms.get_position("ABC").unwrap().quantity, 4.);
}

#[test]
fn missing_data_bad_broker_state_and_breaches_are_pre_order_failures() {
    let dir = tempfile::tempdir().unwrap();
    let metrics = dir.path().join("metrics.prom");
    let mut broker = PaperBroker::default();
    let mut oms = OrderManagementSystem::new_in_memory().unwrap();
    let prices = market(day(), 100.);
    for invalid in [market(day().pred_opt().unwrap(), 100.), market(day(), 0.)] {
        assert!(cycle(&invalid, &mut oms, Some(&broker), day(), &metrics).is_err());
    }
    broker.outstanding = true;
    assert!(cycle(&prices, &mut oms, Some(&broker), day(), &metrics).is_err());
    broker.outstanding = false;
    broker.positions.push(position(7.));
    broker.account.as_mut().unwrap().cash = 9300.;
    assert!(cycle(&prices, &mut oms, Some(&broker), day(), &metrics).is_err());
    broker.positions.clear();
    broker.account = None;
    assert!(cycle(&prices, &mut oms, Some(&broker), day(), &metrics).is_err());
    broker.account = PaperBroker::default().account;
    let a = broker.account.as_mut().unwrap();
    a.equity = 9_700.;
    a.cash = 9_700.;
    a.portfolio_value = 9_700.;
    assert!(cycle(&prices, &mut oms, Some(&broker), day(), &metrics).is_err());
    assert_eq!(
        oms.state_store().unwrap().load_risk_metadata().unwrap()["risk_halted"],
        "daily"
    );
    assert!(broker.posted.borrow().is_empty());
    assert!(oms.get_all_orders().is_empty());
}

#[test]
fn projected_limits_apply_to_existing_holdings_and_sells_are_bounded() {
    let prices = HashMap::from([("ABC".into(), 100.), ("XYZ".into(), 50.)]);
    let mut book = execution::Book {
        nav: 10_000.,
        cash: 9_100.,
        buying_power: 9_100.,
        prior_close: None,
        positions: HashMap::from([(
            "ABC".into(),
            Position {
                symbol: "ABC".into(),
                quantity: 9.,
                market_price: 100.,
                avg_cost: 100.,
            },
        )]),
    };
    let limits = ExposureLimits::default();
    // A 3% additional order against a 9% holding exceeds the 10% limit.
    assert!(execution::plan(
        &book,
        &HashMap::from([("ABC".into(), 0.12)]),
        &prices,
        10_000.,
        0.,
        0.,
        &limits
    )
    .is_err());
    book.buying_power = 0.;
    let targets = HashMap::from([("ABC".into(), 0.), ("XYZ".into(), 0.1)]);
    let result = execution::plan(&book, &targets, &prices, 10_000., 0., 0., &limits).unwrap();
    assert_eq!(result.orders.len(), 1);
    assert_eq!(result.orders[0].quantity, 9.);
    assert_eq!(result.orders[0].side, OrderSide::Sell);
    assert_eq!(result.skipped, 1);
}

#[test]
fn the_first_start_is_remembered_as_a_day_in_new_york() {
    let store = SqliteStateStore::new(":memory:").unwrap();
    // Already Tuesday in UTC.
    let first = Utc.with_ymd_and_hms(2026, 3, 31, 2, 0, 0).unwrap();
    note_start(&store, first).unwrap();
    note_start(&store, first + chrono::Duration::days(9)).unwrap();
    let since = store.load_metadata(PROGRAM_SINCE).unwrap();
    assert_eq!(since.as_deref(), Some("2026-03-30"));
    assert!(store.load_risk_metadata().unwrap().is_empty());
}

#[test]
fn scheduling_and_credentials_are_explicit() {
    let before = Utc.with_ymd_and_hms(2026, 3, 30, 16, 5, 0).unwrap();
    let close = Utc.with_ymd_and_hms(2026, 3, 30, 20, 5, 0).unwrap();
    assert_eq!(scheduled_session(before, New_York, 16, 5, None), None);
    assert_eq!(scheduled_session(close, New_York, 16, 5, None), Some(day()));
    assert_eq!(scheduled_session(close, New_York, 16, 5, Some(day())), None);
    assert_eq!(
        scheduled_session(close - chrono::Duration::days(1), New_York, 16, 5, None),
        None
    );
    assert!(configured_broker("", "", "").unwrap().is_none());
    for bad in [
        ("key", "", "true"),
        ("key", "secret", ""),
        ("key", "secret", "false"),
        ("", "", "true"),
    ] {
        assert!(configured_broker(bad.0, bad.1, bad.2).is_err());
    }
}

#[test]
fn malformed_previous_metrics_do_not_clear_a_halt() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let path = tmp.path().to_str().unwrap();
    for content in [
        "",
        "quant_paper_pnl_cumulative 0",
        "quant_paper_pnl_cumulative NaN\nquant_paper_daily_pnl_pct 0",
    ] {
        std::fs::write(path, content).unwrap();
        assert!(read_paper_metrics(path).is_err());
    }
}

#[test]
fn one_shot_default_risk_parity_caps_eight_holdings_and_keeps_cash() {
    #[derive(clap::Parser)]
    struct Simulation {
        #[command(flatten)]
        run: RunOnceArgs,
    }
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("data.duckdb");
    let ledger = dir.path().join("state.sqlite");
    let metrics = dir.path().join("metrics.prom");
    let template = market(day(), 100.)
        .query("ABC", day() - chrono::Duration::days(100), day())
        .unwrap();
    let mut records = vec![];
    for symbol in resolve_symbols(None) {
        for row in &template {
            let mut record = row.clone();
            record.symbol.clone_from(&symbol);
            records.push(record);
        }
    }
    MarketDataStore::open(&db)
        .unwrap()
        .upsert(&records)
        .unwrap();
    for _ in 0..2 {
        let args = <Simulation as clap::Parser>::try_parse_from([
            "simulate",
            "--db",
            db.to_str().unwrap(),
            "--oms-db",
            ledger.to_str().unwrap(),
            "--cash=10000",
            "--as-of=2026-03-30",
            "--dd-circuit-breaker=0.08",
            "--daily-pnl-halt=-0.03",
            "--metrics-file",
            metrics.to_str().unwrap(),
        ])
        .unwrap();
        assert!(matches!(args.run.optimizer, OptimizationMethod::RiskParity));
        run_once(args.run).unwrap();
    }
    let snapshot = SqliteStateStore::open_read_only(&ledger).unwrap();
    let orders = snapshot.load_orders().unwrap();
    assert_eq!(orders.len(), 8);
    let fills = snapshot.load_fills().unwrap();
    let paid = fills.iter().map(|f| f.price * f.quantity).sum::<f64>();
    let fees = fills.iter().map(|f| f.commission).sum::<f64>();
    assert_eq!(fills.len(), 8);
    assert!((fees - 0.001 * paid).abs() < 1e-9);
    assert!(fees > 7.99 && fees < 8.00);
    let nav = 10_000. - fees;
    assert!(orders
        .iter()
        .all(|o| o.quantity * 100. <= 0.1 * nav && o.quantity > 9.99));
    let cash = snapshot
        .load_metadata("cash")
        .unwrap()
        .unwrap()
        .parse::<f64>()
        .unwrap();
    assert!((cash + paid + fees - 10_000.).abs() < 1e-8);
    assert!(
        (snapshot.load_risk_metadata().unwrap()["risk_last_nav"]
            .parse::<f64>()
            .unwrap()
            - nav)
            .abs()
            < 1e-8
    );
    let observed = read_paper_metrics(metrics.to_str().unwrap())
        .unwrap()
        .unwrap();
    assert!((observed.cumulative + fees).abs() < 1e-8);
    assert!((observed.daily + fees / 10_000.).abs() < 1e-10);
    assert!((observed.drawdown.unwrap() - fees / 10_000.).abs() < 1e-10);
}

#[test]
fn only_one_writer_can_plan_against_a_ledger_while_reads_remain_available() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("ledger.sqlite");
    let path = file.to_str().unwrap();
    let oms = SqliteStateStore::new(path).unwrap();
    let writer = lock_runner(path).unwrap();
    assert!(lock_runner(path).is_err());
    assert!(SqliteStateStore::open_read_only(path).is_ok());
    assert!(oms.claim_session(day()).unwrap());
    drop(writer);
    assert!(lock_runner(path).is_ok());
    assert!(!oms.claim_session(day()).unwrap());
}

#[test]
fn a_small_position_limit_breach_bypasses_normal_turnover_threshold() {
    let book = execution::Book {
        nav: 10_000.,
        cash: 8_995.,
        buying_power: 8_995.,
        prior_close: None,
        positions: HashMap::from([(
            "ABC".into(),
            Position {
                symbol: "ABC".into(),
                quantity: 10.05,
                market_price: 100.,
                avg_cost: 99.,
            },
        )]),
    };
    let targets = HashMap::from([("ABC".into(), 0.10), ("XYZ".into(), 0.005)]);
    let prices = HashMap::from([("ABC".into(), 100.), ("XYZ".into(), 50.)]);
    let plan = execution::plan(
        &book,
        &targets,
        &prices,
        book.nav,
        100.,
        0.,
        &ExposureLimits::default(),
    )
    .unwrap();
    assert_eq!(plan.orders.len(), 1);
    let sell = &plan.orders[0];
    assert_eq!(sell.side, OrderSide::Sell);
    assert!((sell.quantity - 0.05).abs() < 1e-8);
    assert_eq!(plan.skipped, 1);
}

#[test]
fn corrupt_session_or_unidentified_account_blocks_routing() {
    let dir = tempfile::tempdir().unwrap();
    let metrics = dir.path().join("metrics.prom");
    let mut oms = OrderManagementSystem::new_in_memory().unwrap();
    let broker = PaperBroker::default();
    let prices = market(day(), 100.);
    for invalid in ["", "bad date", "2026-03-31"] {
        oms.state_store()
            .unwrap()
            .save_metadata("execution_session", invalid)
            .unwrap();
        assert!(cycle(&prices, &mut oms, Some(&broker), day(), &metrics).is_err());
    }
    let mut oms = OrderManagementSystem::new_in_memory().unwrap();
    oms.state_store()
        .unwrap()
        .save_position(&Position::new("ABC"))
        .unwrap();
    assert!(cycle(&prices, &mut oms, Some(&broker), day(), &metrics).is_err());
    assert!(broker.posted.borrow().is_empty());
}

#[test]
fn schedule_after_utc_midnight_still_belongs_to_the_prior_eastern_close() {
    let utc = chrono_tz::UTC;
    for date in ["2026-01-05", "2026-03-30"] {
        let session: NaiveDate = date.parse().unwrap();
        let due = Utc.from_utc_datetime(&session.succ_opt().unwrap().and_hms_opt(1, 0, 0).unwrap());
        assert_eq!(
            scheduled_session(due - chrono::Duration::minutes(1), utc, 1, 0, None),
            None
        );
        assert_eq!(scheduled_session(due, utc, 1, 0, None), Some(session));
        assert_eq!(scheduled_session(due, utc, 1, 0, Some(session)), None);
        let next_morning = due + chrono::Duration::hours(5);
        assert_eq!(scheduled_session(next_morning, utc, 1, 0, None), None);
        assert_eq!(scheduled_session(due, New_York, 9, 30, None), None);
    }
}

#[test]
fn stateless_cycle_observes_recorded_peak_losses_and_latches_despite_a_gain() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let path = tmp.path().to_str().unwrap();
    let limits = RiskLimits {
        max_drawdown: 0.08,
        daily_halt: -0.03,
    };
    let base = "quant_paper_pnl_cumulative 5000\nquant_paper_daily_pnl_pct 0.001\n";
    for extra in [
        "quant_paper_drawdown_current 0.125",
        "quant_paper_daily_halted 1",
        "quant_paper_drawdown_halted 1",
    ] {
        std::fs::write(path, format!("{base}{extra}")).unwrap();
        assert!(read_paper_metrics(path)
            .unwrap()
            .unwrap()
            .ensure_clear(100_000., limits)
            .is_err());
    }
    for extra in [
        "quant_paper_drawdown_current -0.1",
        "quant_paper_drawdown_halted 2",
        "quant_paper_daily_halted NaN",
        "quant_paper_daily_halted 0\nquant_paper_daily_halted 1",
    ] {
        std::fs::write(path, format!("{base}{extra}")).unwrap();
        assert!(read_paper_metrics(path).is_err());
    }
    std::fs::write(path, base).unwrap();
    read_paper_metrics(path)
        .unwrap()
        .unwrap()
        .ensure_clear(100_000., limits)
        .unwrap();
}

#[test]
fn a_tiny_exit_and_rounded_broker_buy_are_preflighted_before_any_intent() {
    let book = execution::Book {
        nav: 10_000.,
        cash: 9_998.,
        buying_power: 20_000.,
        prior_close: Some(10_000.),
        positions: HashMap::from([(
            "ABC".into(),
            Position {
                symbol: "ABC".into(),
                quantity: 0.02,
                market_price: 100.,
                avg_cost: 99.,
            },
        )]),
    };
    let targets = HashMap::from([("ABC".into(), 0.), ("XYZ".into(), 0.10)]);
    let mut prices = HashMap::from([("ABC".into(), 100.), ("XYZ".into(), 12.349)]);
    let plan = |quotes: &HashMap<String, f64>| {
        execution::plan(
            &book,
            &targets,
            quotes,
            book.nav,
            100.,
            0.,
            &ExposureLimits::default(),
        )
    };
    let result = plan(&prices).unwrap();
    assert_eq!(result.orders.len(), 2);
    assert_eq!(result.orders[0].side, OrderSide::Sell);
    assert_eq!(result.orders[0].quantity, 0.02);
    let buy = &result.orders[1];
    assert_eq!(buy.side, OrderSide::Buy);
    assert_eq!(buy.limit_price, Some(12.34));
    assert!(buy.quantity * buy.limit_price.unwrap() <= 1000.);
    prices.insert("XYZ".into(), 0.00001);
    assert!(plan(&prices).is_err());
}

#[test]
fn a_cash_funded_batch_buys_every_planned_name_and_pays_costs_on_both_legs() {
    for rate in [0., 0.0005, 0.001, 0.002, 0.005] {
        let mut oms = OrderManagementSystem::new_in_memory().unwrap();
        let prices: HashMap<_, _> = (0..10).map(|i| (format!("STK{i}"), 100.)).collect();
        let first = day();
        let mut session = first;
        let mut fees = 0.;
        for target in [0.10, 0.] {
            let book = execution::reconcile(&mut oms, None, &prices, 10_000.).unwrap();
            let targets = prices.keys().map(|s| (s.clone(), target)).collect();
            let plan = execution::plan(
                &book,
                &targets,
                &prices,
                book.nav,
                100.,
                rate,
                &ExposureLimits::default(),
            )
            .unwrap();
            assert_eq!(plan.orders.len(), 10, "cost {rate}, target {target}");
            assert_eq!(plan.skipped, 0);
            fees += plan
                .orders
                .iter()
                .map(|order| order.quantity * 100. * rate)
                .sum::<f64>();
            let risk = RiskLimits {
                max_drawdown: 0.08,
                daily_halt: -0.03,
            };
            risk.check(oms.state_store().unwrap(), session, 10_000., book.nav, None)
                .unwrap();
            execution::execute(
                &mut oms,
                None,
                book,
                &prices,
                plan,
                execution::Session {
                    date: session,
                    capital: 10_000.,
                    risk,
                },
            )
            .unwrap()
            .unwrap()
            .approve()
            .unwrap();
            assert!(oms.cash() >= 0.);
            assert!((oms.portfolio_value() + fees - 10_000.).abs() < 1e-8);
            assert!(oms
                .get_all_positions()
                .values()
                .all(|p| p.market_value() <= target * oms.portfolio_value() + 1e-8));
            session = first.succ_opt().unwrap();
        }
        let fills = oms.state_store().unwrap().load_fills().unwrap();
        assert_eq!(fills.len(), 20);
        assert!((fills.iter().map(|f| f.commission).sum::<f64>() - fees).abs() < 1e-8);
        assert!((oms.cash() + fees - 10_000.).abs() < 1e-8);
    }
}

#[test]
fn execution_fees_can_trigger_a_measured_halt_before_the_next_session() {
    let dir = tempfile::tempdir().unwrap();
    let metrics = dir.path().join("paper.prom");
    let db = dir.path().join("ledger.sqlite");
    let prices = market(day(), 100.);
    let mut oms = open(&db);
    let result = do_rebalance(
        &prices,
        &mut oms,
        None,
        RebalanceConfig {
            universe: &["ABC".into()],
            portfolio_cash: 10_000.,
            session: day(),
            risk: RiskLimits {
                max_drawdown: 0.08,
                daily_halt: -0.00005,
            },
            policy: Policy {
                method: OptimizationMethod::EqualWeight,
                forecast: Forecast::default(),
                cost: 0.001,
            },
            signal_filter: &SignalFilter::parse("momentum").unwrap(),
            lookback_days: 50,
            min_order_value: 1.,
            metrics_file: metrics.to_str().unwrap(),
            state_file: None,
        },
    );
    assert!(result.unwrap_err().to_string().contains("DAILY P&L HALT"));
    drop(oms);
    let snapshot = SqliteStateStore::open_read_only(&db).unwrap();
    assert_eq!(snapshot.load_fills().unwrap().len(), 1);
    assert_eq!(
        snapshot.load_risk_metadata().unwrap()["risk_halted"],
        "daily"
    );
    let obs = read_paper_metrics(metrics.to_str().unwrap())
        .unwrap()
        .unwrap();
    assert!(obs.daily_halted && !obs.drawdown_halted);
    assert!((obs.daily + 0.00009999).abs() < 1e-8);
    let mut resumed = open(&db);
    let rejected = cycle(&prices, &mut resumed, None, day(), &metrics).unwrap_err();
    assert!(rejected.to_string().contains("DAILY P&L HALT"));
    assert_eq!(snapshot.load_fills().unwrap().len(), 1);
}

#[test]
fn the_post_fee_cap_also_applies_to_unchanged_holdings_and_mandatory_trims() {
    for shares in [10., 11.] {
        let value = shares * 100.;
        let book = execution::Book {
            nav: 10_000.,
            cash: 10_000. - value,
            buying_power: 20_000.,
            prior_close: Some(10_000.),
            positions: HashMap::from([(
                "AAA".into(),
                Position {
                    symbol: "AAA".into(),
                    quantity: shares,
                    market_price: 100.,
                    avg_cost: 99.,
                },
            )]),
        };
        let targets = HashMap::from([("AAA".into(), 0.1), ("BBB".into(), 0.1)]);
        let prices = HashMap::from([("AAA".into(), 100.), ("BBB".into(), 100.)]);
        let plan = execution::plan(
            &book,
            &targets,
            &prices,
            book.nav,
            100.,
            0.001,
            &ExposureLimits::default(),
        )
        .unwrap();
        assert_eq!(plan.orders.len(), if shares == 10. { 2 } else { 1 });
        let sale = &plan.orders[0];
        assert_eq!(sale.side, OrderSide::Sell);
        assert_eq!(sale.symbol, "AAA");
        let fees = plan
            .orders
            .iter()
            .map(|o| o.quantity * 100. * 0.001)
            .sum::<f64>();
        let cap = (book.nav - fees) * 0.1;
        assert!((shares - sale.quantity) * 100. <= cap + 1e-8);
        assert!(plan
            .orders
            .iter()
            .filter(|o| o.side == OrderSide::Buy)
            .all(|o| o.quantity * 100. <= cap + 1e-8));
    }
}
