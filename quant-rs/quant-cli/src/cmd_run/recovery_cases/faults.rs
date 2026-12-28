//! Kill a real writer at synchronous broker boundaries. Only the parent owns
//! the scratch directory. A separate, synced broker journal survives SIGKILL
//! even when the OMS has no acknowledgement and the client ID is regenerated.

use super::{first, NaiveDate, Order, OrderStatus, Paper, SqliteStateStore, NAV, PRICE};
use crate::cmd_run::{
    do_rebalance, lock_runner, Forecast, MarketDataStore, OptimizationMethod,
    OrderManagementSystem, Policy, RebalanceConfig, RiskLimits, SignalFilter,
};
use chrono::{Datelike, Duration, Weekday};
use quant_data::OhlcvRecord;
use std::{
    collections::HashSet,
    env, fs,
    io::{self, BufRead, BufReader, Read, Write},
    path::Path,
    process::{Command, Stdio},
};

const TEST: &str = "cmd_run::recovery_cases::antithesis_recovery";
const CHILD: &str = "_QUANT_RECOVERY_CHILD";
const JOURNAL: &str = "broker.jsonl";
const SYMBOLS: [&str; 2] = ["AAA", "BBB"];
type Post = (String, Order);

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(super) enum Cut {
    Intent,
    Accepted(usize),
    Reconcile,
    Running,
}

impl Cut {
    pub(super) fn before_post(self) {
        if self == Self::Intent {
            pause(self);
        }
    }

    pub(super) fn accepted(self, dir: &Path, slot: usize, post: &Post) {
        let mut file = fs::OpenOptions::new()
            .append(true)
            .open(dir.join(JOURNAL))
            .unwrap();
        writeln!(file, "{}", serde_json::to_string(post).unwrap()).unwrap();
        file.sync_all().unwrap();
        if self == Self::Accepted(slot) {
            pause(self);
        }
    }

    pub(super) fn before_positions(self) {
        // Terminal reports have been read, but the new positions and order
        // statuses must still be private to the uncommitted reconciliation.
        if self == Self::Reconcile {
            pause(self);
        }
    }
}

fn pause(cut: Cut) -> ! {
    println!("\nQUANT_FAULT_PAUSED {cut:?}");
    io::stdout().flush().unwrap();
    // The parent never sends a byte. EOF also releases us if it disappears.
    let _ = io::stdin().read_exact(&mut [0]);
    panic!("parent disappeared at {cut:?}");
}

fn crash(dir: &Path, cut: Cut, seed: u64) {
    let mut child = Command::new(env::current_exe().unwrap())
        .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
        .current_dir(dir)
        .env_clear()
        .env(CHILD, serde_json::to_string(&cut).unwrap())
        .env("QUANT_FAULT_SEED", seed.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    // Child::wait closes child.stdin before waiting. Keep this end alive until
    // SIGKILL has landed so the writer cannot unwind on an early EOF.
    let guard = child.stdin.take().unwrap();
    let witness = format!("QUANT_FAULT_PAUSED {cut:?}");
    let paused = BufReader::new(child.stdout.take().unwrap())
        .lines()
        .any(|line| line.unwrap() == witness);
    let path = dir.join("ledger.sqlite");
    if paused {
        assert!(lock_runner(path.to_str().unwrap()).is_err());
        child.kill().unwrap();
    }
    let status = child.wait().unwrap();
    drop(guard);
    assert!(paused && !status.success(), "seed={seed} {cut:?} {status}");
    #[cfg(unix)]
    assert_eq!(
        std::os::unix::process::ExitStatusExt::signal(&status),
        Some(9)
    );
    // A new writer must be able to take the OS lock without unlinking it.
    drop(lock_runner(path.to_str().unwrap()).unwrap());
}

fn market(dir: &Path) {
    let store = MarketDataStore::open(dir.join("prices.duckdb")).unwrap();
    let rows: Vec<_> = (0..95)
        .map(|i| first() + Duration::days(3 - i))
        .filter(|date| !matches!(date.weekday(), Weekday::Sat | Weekday::Sun))
        .flat_map(|date| {
            SYMBOLS.map(|symbol| OhlcvRecord {
                symbol: symbol.into(),
                date,
                open: PRICE,
                high: PRICE,
                low: PRICE,
                close: PRICE,
                volume: 1_000.,
                adj_close: PRICE + (date - first()).num_days() as f64 / 10.,
            })
        })
        .collect();
    store.append(rows.iter()).unwrap();
}

fn cycle(paper: &Paper<&Path>, session: NaiveDate) -> anyhow::Result<(usize, usize)> {
    let path = paper.dir.join("ledger.sqlite");
    let store = SqliteStateStore::new(&path)?;
    let _writer = lock_runner(path.to_str().unwrap())?;
    let market =
        MarketDataStore::open_read_only(paper.dir.parent().unwrap().join("prices.duckdb"))?;
    do_rebalance(
        &market,
        &mut OrderManagementSystem::new(Some(store)),
        Some(paper),
        RebalanceConfig {
            universe: &SYMBOLS.map(String::from),
            portfolio_cash: 3_000., // 10% of budget buys exactly three shares of each.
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
            metrics_file: paper.dir.join("metrics.prom").to_str().unwrap(),
            state_file: None,
        },
    )
}

fn journal(dir: &Path) -> Vec<Post> {
    let mut slots = HashSet::new();
    let mut clients = HashSet::new();
    fs::read_to_string(dir.join(JOURNAL))
        .unwrap()
        .lines()
        .map(|line| {
            let (session, order): Post = serde_json::from_str(line).unwrap();
            assert!(
                slots.insert((session.clone(), order.symbol.clone())),
                "duplicate POST"
            );
            assert!(clients.insert(order.id.clone()), "reused client ID");
            (session, order)
        })
        .collect()
}

fn exchange(dir: &Path, cut: Cut) -> Paper<&Path> {
    let mut paper = Paper::at(dir, None);
    paper.fault = Some(cut);
    *paper.posts.get_mut() = journal(dir);
    paper
}

fn terminal(paper: &mut Paper<&Path>, seed: u64) {
    let count = paper.posts.get_mut().len();
    assert!((1..=2).contains(&count));
    for i in 0..count {
        let (status, filled) = if i + 1 == count {
            let status = if i == 0 && seed >> 63 == 1 {
                OrderStatus::Expired
            } else {
                OrderStatus::Cancelled
            };
            (status, 1. + ((seed >> i) & 1) as f64)
        } else {
            (OrderStatus::Filled, 3.)
        };
        paper.held[i] = filled;
        paper.report(i, status, filled);
    }
}

fn assert_unsettled(paper: &Paper<&Path>, accepted: usize) {
    let oms = paper.restart();
    let store = oms.state_store().unwrap();
    assert_eq!(
        store.load_metadata("execution_session").unwrap(),
        Some(first().to_string())
    );
    assert_eq!(store.load_metadata("last_rebalance_at").unwrap(), None);
    assert!(store.load_fills().unwrap().is_empty());
    assert_eq!(oms.cash(), NAV);
    assert!(oms.get_all_positions().is_empty());
    let log = journal(paper.dir);
    assert_eq!(log.len(), accepted);
    assert_eq!(oms.get_all_orders().len(), accepted.max(1));
    assert_eq!(oms.get_active_orders().len(), accepted.max(1));
    for order in oms.get_active_orders() {
        assert_eq!(order.quantity, 3.);
        assert_eq!(order.filled_quantity, 0.);
        if accepted == 0 {
            assert_eq!(order.symbol, "AAA");
        } else {
            let index = log.iter().position(|(_, o)| o.id == order.id).unwrap();
            assert_eq!(log[index].0, first().to_string());
            assert_eq!(order.symbol, SYMBOLS[index]);
        }
        if accepted == 2 && order.symbol == "AAA" {
            assert_eq!(order.status, OrderStatus::Submitted);
            assert_eq!(order.broker_order_id.as_deref(), Some("broker-0"));
        } else {
            assert_eq!(order.status, OrderStatus::Pending);
            assert!(order.broker_order_id.is_none());
        }
    }
}

fn assert_book(paper: &Paper<&Path>, early: Option<&quant_oms::Fill>) {
    let oms = paper.restart();
    assert!(oms.get_active_orders().is_empty());
    let log = journal(paper.dir);
    assert_eq!(oms.get_all_orders().len(), log.len());
    let mut cumulative = [0.; 2];
    for (slot, (_, submitted)) in log.iter().enumerate() {
        let order = oms.get_order(&submitted.id).unwrap();
        assert_eq!(order.broker_order_id, Some(format!("broker-{slot}")));
        let index = SYMBOLS.iter().position(|s| *s == order.symbol).unwrap();
        cumulative[index] += order.filled_quantity;
    }
    assert_eq!(cumulative, paper.held);
    assert_eq!(oms.cash(), NAV - PRICE * paper.held.iter().sum::<f64>());
    for (symbol, held) in SYMBOLS.into_iter().zip(paper.held) {
        assert_eq!(oms.get_position(symbol).map_or(0., |p| p.quantity), held);
    }
    let fills = oms.state_store().unwrap().load_fills().unwrap();
    if let Some(early) = early {
        assert_eq!(fills.len(), 1);
        assert_eq!(fills[0].fill_id, early.fill_id);
        assert_eq!(fills[0].order_id, early.order_id);
        assert_eq!(fills[0].quantity, early.quantity);
    } else {
        assert!(fills.is_empty());
    }
}

fn early_execution(id: &str) -> quant_oms::Fill {
    quant_oms::Fill {
        fill_id: "exec-1".into(),
        order_id: id.to_owned(),
        broker_order_id: "broker-0".into(),
        symbol: "AAA".into(),
        side: quant_oms::OrderSide::Buy,
        quantity: 1.,
        price: PRICE,
        filled_at: chrono::Utc::now(),
        commission: 0.,
    }
}

fn scenario(dir: &Path, accepted: usize, seed: u64) -> (usize, usize, String) {
    fs::create_dir(dir).unwrap();
    fs::File::create(dir.join(JOURNAL)).unwrap();
    let cut = if accepted == 0 {
        Cut::Intent
    } else {
        Cut::Accepted(accepted - 1)
    };
    println!("QUANT_FAULT_START seed={seed} cut={cut:?}");
    crash(dir, cut, seed);
    let mut crashes = 1;
    let mut paper = exchange(dir, Cut::Running);
    let next = first().succ_opt().unwrap();
    assert_unsettled(&paper, accepted);
    // No broker history after the crash. A missing record never authorizes a
    // retry, even on a new day, and cannot drop the first acknowledged order.
    for day in [first(), first(), next] {
        let err = cycle(&paper, day).unwrap_err();
        assert!(err.to_string().contains("unresolved intent"), "{err:#}");
        assert_unsettled(&paper, accepted);
    }
    if accepted == 0 {
        return (crashes, journal(dir).len(), String::new());
    }

    terminal(&mut paper, seed);
    let last = paper.posts.get_mut()[accepted - 1].1.id.clone();
    let valid = paper.reports[&last].clone();
    // An execution can arrive before its acknowledgement. Replay both sides
    // of settlement and check the position is exactly the cumulative report.
    let early = (accepted == 1).then(|| early_execution(&last));
    if let Some(fill) = &early {
        for _ in 0..2 {
            paper.restart().on_fill(fill.clone()).unwrap();
            assert_unsettled(&paper, accepted);
        }
    }
    // Perturb the same cumulative report in different orders across seeds.
    // In the two-POST case the pending ID tries to steal the first broker ID.
    let mut faults = ["identity", "open", "position", "limit", "partial"];
    faults.rotate_left(((seed >> 8) % 5) as usize);
    let mut rejected = Vec::new();
    for fault in faults {
        let report = paper.reports.get_mut(&last).unwrap();
        match fault {
            "identity" if accepted == 2 => report.id = "broker-0".into(),
            "identity" => report.client_order_id = "unrelated".into(),
            "open" => paper.open = true,
            "position" => paper.held[accepted - 1] += 1.,
            "limit" => report.avg_fill_price = PRICE + 0.01,
            "partial" => report.status = OrderStatus::PartiallyFilled,
            _ => unreachable!(),
        }
        assert!(cycle(&paper, next).is_err(), "accepted {fault}");
        assert_unsettled(&paper, accepted);
        rejected.push(fault);
        paper.open = false;
        paper.held[accepted - 1] = valid.filled_quantity;
        paper.reports.insert(last.clone(), valid.clone());
    }
    if accepted == 2 {
        crash(dir, Cut::Reconcile, seed);
        crashes += 1;
        assert_unsettled(&paper, accepted);
    }

    // A good snapshot settles exactly once. The original session is claimed,
    // even though the final acknowledgement never made it back to the OMS.
    // Record what was read back from SQLite and how often it was checked,
    // independently of the seed used to request this schedule.
    let mut observations = 0;
    let mut terminal = None;
    for _ in 0..2 + ((seed >> 16) & 3) {
        let err = cycle(&paper, first()).unwrap_err();
        assert!(
            err.to_string().contains("session already claimed"),
            "{err:#}"
        );
        if let Some(fill) = &early {
            paper.restart().on_fill(fill.clone()).unwrap();
        }
        assert_book(&paper, early.as_ref());
        let oms = paper.restart();
        let settled = oms.get_order(&last).unwrap();
        assert_eq!(settled.status, valid.status);
        assert_eq!(settled.filled_quantity, valid.filled_quantity);
        assert_eq!(settled.broker_order_id.as_ref(), Some(&valid.id));
        observations += 1;
        terminal = Some((settled.filled_quantity, settled.status));
    }
    paper.reports.clear();
    assert_eq!(cycle(&paper, next).unwrap(), (3 - accepted, 0));
    assert_eq!(cycle(&paper, next).unwrap(), (0, 0));
    let posts = journal(dir);
    assert_eq!(posts.len(), 3);
    for (i, (date, order)) in posts.iter().enumerate().skip(accepted) {
        assert_eq!(*date, next.to_string());
        let slot = SYMBOLS.iter().position(|s| *s == order.symbol).unwrap();
        assert_eq!(order.quantity, 3. - paper.held[slot]);
        paper.held[slot] = 3.;
        paper.report(i, OrderStatus::Filled, order.quantity);
    }
    assert_eq!(paper.held, [3., 3.]);
    for offset in [2, 2, 3] {
        assert_eq!(
            cycle(&paper, first() + Duration::days(offset)).unwrap(),
            (0, 0)
        );
        assert_book(&paper, early.as_ref());
        paper.reports.clear();
    }
    let (filled, status) = terminal.expect("no terminal observation");
    let profile = format!(
        " filled={filled} status={status:?} rejected={} observations={observations}",
        rejected.join(",")
    );
    (crashes, journal(dir).len(), profile)
}

#[test]
fn early_fill_survives_lost_ack_and_terminal_poll_without_double_posting() {
    let root = tempfile::tempdir().unwrap();
    market(root.path());
    let dir = root.path().join("lost-ack");
    fs::create_dir(&dir).unwrap();
    fs::File::create(dir.join(JOURNAL)).unwrap();
    crash(&dir, Cut::Accepted(0), 0);
    let mut paper = exchange(&dir, Cut::Running);
    let id = paper.report(0, OrderStatus::Cancelled, 1.);
    let early = early_execution(&id);
    paper.restart().on_fill(early.clone()).unwrap();
    // Neither a lower cumulative with matching holdings nor a contradictory
    // price can consume an observed execution, even after another restart.
    for (quantity, price) in [(0., 0.), (1., PRICE - 1.), (2., PRICE * 0.4)] {
        paper.held[0] = quantity;
        let report = paper.reports.get_mut(&id).unwrap();
        report.filled_quantity = quantity;
        report.avg_fill_price = price;
        assert!(paper.reconcile(&mut paper.restart()).is_err());
        assert_unsettled(&paper, 1);
        paper.restart().on_fill(early.clone()).unwrap();
    }
    // Broker confirms the queued unit and one further unit without an
    // execution ID. Only genuine callbacks belong in the execution table.
    paper.report(0, OrderStatus::Cancelled, 2.);
    paper.held[0] = 2.;
    paper.reconcile(&mut paper.restart()).unwrap();
    paper.reports.clear();
    let mut restored = paper.restart();
    restored.on_fill(early.clone()).unwrap();
    let late = quant_oms::Fill {
        fill_id: "exec-2".into(),
        ..early
    };
    assert!(restored.on_fill(late).is_err());
    paper.reconcile(&mut restored).unwrap();
    assert_eq!(restored.get_order(&id).unwrap().filled_quantity, 2.);
    assert_eq!(restored.get_position("AAA").unwrap().quantity, 2.);
    assert_eq!(restored.cash(), NAV - 2. * PRICE);
    assert_eq!(
        restored.state_store().unwrap().load_fills().unwrap().len(),
        1
    );
    assert_eq!(journal(&dir).len(), 1);
}

pub(super) fn run() {
    let seed = env::var_os("QUANT_FAULT_SEED")
        .map(|s| {
            s.to_str()
                .unwrap()
                .parse::<u64>()
                .expect("QUANT_FAULT_SEED must be a decimal u64")
        })
        .unwrap_or(0);
    if let Some(raw) = env::var_os(CHILD) {
        let cut: Cut = serde_json::from_str(raw.to_str().unwrap()).unwrap();
        let dir = env::current_dir().unwrap();
        let mut paper = exchange(&dir, cut);
        if cut == Cut::Reconcile {
            terminal(&mut paper, seed);
        }
        let result = cycle(&paper, first());
        panic!("seed={seed} runner missed {cut:?}: {result:?}");
    }
    let root = tempfile::tempdir().unwrap();
    market(root.path());
    let mut schedule = [0, 1, 2];
    schedule.rotate_left(((seed >> 2) % 3) as usize);
    let (mut cases, mut crashes, mut posts) = (0, 0, 0);
    for accepted in schedule {
        let (killed, submitted, profile) =
            scenario(&root.path().join(accepted.to_string()), accepted, seed);
        println!(
            "QUANT_FAULT_CASE seed={seed} accepted={accepted} crashes={killed} posts={submitted}{profile}"
        );
        cases += 1;
        crashes += killed;
        posts += submitted;
    }
    assert_eq!((cases, crashes, posts), (3, 4, 6));
    println!("QUANT_FAULT_OK seed={seed} cases={cases} crashes={crashes} posts={posts}");
}
