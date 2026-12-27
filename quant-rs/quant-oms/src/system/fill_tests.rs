//! Callback tests use only a temporary SQLite ledger or a storeless OMS.

use super::*;
use tempfile::NamedTempFile;

fn open(file: &NamedTempFile) -> OrderManagementSystem {
    let mut oms = OrderManagementSystem::new(Some(SqliteStateStore::new(file.path()).unwrap()));
    oms.restore_state().unwrap();
    oms
}

fn submit(oms: &mut OrderManagementSystem) -> Fill {
    let mut order = Order::new("AAA", OrderSide::Buy, 2., OrderType::Limit);
    order.limit_price = Some(15.);
    Fill {
        fill_id: "early".into(),
        order_id: oms.submit_order(order).unwrap(),
        broker_order_id: "broker".into(),
        symbol: "AAA".into(),
        side: OrderSide::Buy,
        quantity: 1.,
        price: 10.,
        commission: 0.25,
        filled_at: Utc::now(),
    }
}

fn second(first: &Fill) -> Fill {
    Fill {
        fill_id: "late".into(),
        price: 12.,
        ..first.clone()
    }
}

#[test]
fn replay_after_restart_requires_the_original_execution_including_time_and_cost() {
    let file = NamedTempFile::new().unwrap();
    let mut oms = open(&file);
    let first = submit(&mut oms);
    let id = &first.order_id;
    oms.mark_submitted(id, "broker").unwrap();
    oms.state_store()
        .unwrap()
        .save_metadata("cash", "321")
        .unwrap();
    oms.set_cash(321.);
    oms.on_fill(first.clone()).unwrap();
    assert_eq!(oms.cash(), 321.);
    let updated = oms.get_order(id).unwrap().updated_at;
    drop(oms);

    let mut oms = open(&file);
    oms.on_fill(first.clone()).unwrap();
    for change in [
        (|f: &mut Fill| f.price += 1.) as fn(&mut Fill),
        |f| f.quantity = 0.5,
        |f| f.commission = 0.,
        |f| f.filled_at += chrono::Duration::nanoseconds(1),
    ] {
        let mut conflict = first.clone();
        change(&mut conflict);
        assert!(oms.on_fill(conflict.clone()).is_err());
        assert!(oms.state_store().unwrap().save_fill(&conflict).is_err());
    }
    let mut other = submit(&mut oms);
    other.broker_order_id = "other".into();
    oms.mark_submitted(&other.order_id, "other").unwrap();
    assert!(oms.on_fill(other).is_err());
    assert_eq!(oms.get_order(id).unwrap().updated_at, updated);
    assert_eq!(oms.get_position("AAA").unwrap().quantity, 1.);

    oms.on_fill(second(&first)).unwrap();
    drop(oms);
    let mut oms = open(&file);
    oms.on_fill(first.clone()).unwrap();
    oms.on_fill(second(&first)).unwrap();
    assert!(oms
        .on_fill(Fill {
            fill_id: "extra".into(),
            ..first.clone()
        })
        .is_err());
    let order = oms.get_order(id).unwrap();
    assert_eq!(order.status, OrderStatus::Filled);
    assert_eq!(order.filled_quantity, 2.);
    assert_eq!(order.avg_fill_price, 11.);
    assert_eq!(oms.get_position("AAA").unwrap().quantity, 2.);
    assert_eq!(oms.get_position("AAA").unwrap().avg_cost, 11.);
    assert_eq!(oms.cash(), 321.);
    assert_eq!(oms.state_store().unwrap().load_fills().unwrap().len(), 2);
}

#[test]
fn storeless_replays_and_cancellation_preserve_the_last_partial() {
    let mut oms = OrderManagementSystem::new(None);
    let mut first = submit(&mut oms);
    oms.mark_submitted(&first.order_id, "broker").unwrap();
    first.quantity = 2. - 1e-10;
    oms.on_fill(first.clone()).unwrap();
    let order = oms.get_order(&first.order_id).unwrap();
    assert_eq!(order.status, OrderStatus::PartiallyFilled);
    let mut over = second(&first);
    over.quantity = order.remaining_quantity().next_up();
    assert!(oms.on_fill(over).is_err());
    oms.cancel_order(&first.order_id).unwrap();
    oms.on_fill(first.clone()).unwrap();
    let mut different = first.clone();
    different.price = 11.;
    assert!(oms.on_fill(different).is_err());
    let mut last = second(&first);
    last.quantity = 2. - first.quantity;
    assert!(matches!(
        oms.on_fill(last),
        Err(OmsError::OrderTerminal(..))
    ));
    assert_eq!(oms.get_position("AAA").unwrap().quantity, first.quantity);
}

#[test]
fn a_sale_must_meet_its_limit_and_move_inventory_before_it_can_queue() {
    let mut oms = OrderManagementSystem::new_in_memory().unwrap();
    let first = submit(&mut oms);
    oms.mark_submitted(&first.order_id, "broker").unwrap();
    oms.on_fill(first.clone()).unwrap();
    let mut sale = Order::new("AAA", OrderSide::Sell, 1., OrderType::Limit);
    sale.limit_price = Some(11.);
    let mut fill = Fill {
        fill_id: "sale".into(),
        order_id: oms.submit_order(sale).unwrap(),
        broker_order_id: "seller".into(),
        side: OrderSide::Sell,
        ..first
    };
    assert!(oms.on_fill(fill.clone()).is_err());
    fill.price = 11.;
    fill.quantity = f64::EPSILON / 8.;
    assert!(oms.on_fill(fill.clone()).is_err());
    assert!(oms.pending_fills.is_empty());
    fill.quantity = 1.;
    oms.on_fill(fill.clone()).unwrap();
    oms.mark_submitted(&fill.order_id, "seller").unwrap();
    oms.on_fill(fill).unwrap();
    assert_eq!(oms.get_position("AAA").unwrap().quantity, 0.);
    assert_eq!(oms.get_position("AAA").unwrap().avg_cost, 0.);
    assert_eq!(oms.cash(), 0.);
}

#[test]
fn malformed_or_mismatched_callbacks_never_enter_the_queue_or_ledger() {
    let mut oms = OrderManagementSystem::new_in_memory().unwrap();
    let first = submit(&mut oms);
    let invalid: [fn(&mut Fill); 15] = [
        |f| f.fill_id.clear(),
        |f| f.fill_id = "bad\n".into(),
        |f| f.broker_order_id = " ".into(),
        |f| f.order_id = "unknown".into(),
        |f| f.symbol = "BBB".into(),
        |f| f.side = OrderSide::Sell,
        |f| f.quantity = f64::NAN,
        |f| f.quantity = 0.,
        |f| f.quantity = -1.,
        |f| f.quantity = 2.1,
        |f| f.price = f64::INFINITY,
        |f| f.price = 0.,
        |f| f.price = 15.01,
        |f| f.commission = -1.,
        |f| f.commission = f64::NAN,
    ];
    for acknowledged in [false, true] {
        if acknowledged {
            oms.mark_submitted(&first.order_id, "broker").unwrap();
        }
        for change in invalid {
            let mut fill = first.clone();
            change(&mut fill);
            assert!(oms.on_fill(fill).is_err());
        }
        assert!(oms.pending_fills.is_empty());
        assert!(oms.get_position("AAA").is_none());
        assert!(oms.state_store().unwrap().load_fills().unwrap().is_empty());
    }
    let mut wrong = first.clone();
    wrong.broker_order_id = "other".into();
    assert!(oms.on_fill(wrong).is_err());
    oms.on_fill(first).unwrap();
}

#[test]
fn terminal_poll_rolls_back_early_executions_when_cash_cannot_commit() {
    let file = NamedTempFile::new().unwrap();
    let mut oms = open(&file);
    let fill = submit(&mut oms);
    oms.on_fill(fill.clone()).unwrap();
    let mut report = oms.get_order(&fill.order_id).unwrap().clone();
    report.broker_order_id = Some(fill.broker_order_id.clone());
    report.status = OrderStatus::Cancelled;
    report.filled_quantity = fill.quantity;
    report.avg_fill_price = fill.price;
    let mut holding = Position::new(&fill.symbol);
    holding.apply_fill(&fill);
    holding.market_price = fill.price;
    let positions = HashMap::from([(fill.symbol.clone(), holding)]);
    let post = |book: &mut OrderManagementSystem| {
        book.commit_reconciliation("paper:test", std::slice::from_ref(&report), &positions, 90.)
    };
    let db = rusqlite::Connection::open(file.path()).unwrap();
    db.execute_batch(
        "CREATE TRIGGER reject_cash BEFORE INSERT ON metadata
         WHEN NEW.key='cash' BEGIN SELECT RAISE(ABORT,'cash failure'); END;",
    )
    .unwrap();
    assert!(post(&mut oms)
        .unwrap_err()
        .to_string()
        .contains("cash failure"));
    for state in [&oms, &open(&file)] {
        assert_eq!(
            state.get_order(&fill.order_id).unwrap().status,
            OrderStatus::Pending
        );
        assert!(state.get_position(&fill.symbol).is_none());
        assert_eq!(state.pending_fills["broker"].len(), 1);
        let store = state.state_store().unwrap();
        assert!(store.load_fills().unwrap().is_empty());
        assert!(store.load_metadata("execution_account").unwrap().is_none());
    }
    db.execute_batch("DROP TRIGGER reject_cash;").unwrap();
    post(&mut oms).unwrap();
    let restored = open(&file);
    assert_eq!(restored.cash(), 90.);
    assert_eq!(restored.get_position(&fill.symbol).unwrap().quantity, 1.);
    assert!(restored.pending_fills.is_empty());
    assert_eq!(
        restored.state_store().unwrap().load_fills().unwrap().len(),
        1
    );
}

#[test]
fn failed_early_batch_keeps_the_mapping_unpublished_and_retries_both_fills_once() {
    let file = NamedTempFile::new().unwrap();
    let mut oms = open(&file);
    let first = submit(&mut oms);
    let id = &first.order_id;
    oms.on_fill(first.clone()).unwrap();
    oms.on_fill(first.clone()).unwrap();
    let mut conflict = first.clone();
    conflict.price = 11.;
    assert!(oms.on_fill(conflict).is_err());
    let mut over = second(&first);
    over.quantity = 1.1;
    assert!(oms.on_fill(over).is_err());
    oms.on_fill(second(&first)).unwrap();
    assert!(oms.mark_submitted(id, "wrong").is_err());
    assert!(oms.cancel_order(id).is_err());
    drop(oms);
    let mut oms = open(&file);
    assert_eq!(oms.pending_fills["broker"].len(), 2);
    assert!(oms
        .state_store()
        .unwrap()
        .load_order_snapshot()
        .unwrap()
        .fills
        .is_empty());
    let db = rusqlite::Connection::open(file.path()).unwrap();
    db.execute_batch(
        "CREATE TRIGGER fail_second BEFORE INSERT ON fills WHEN NEW.fill_id='late'
         BEGIN SELECT RAISE(ABORT, 'injected failure'); END;",
    )
    .unwrap();
    assert!(oms.mark_submitted(id, "broker").is_err());
    assert!(oms.broker_id_map.is_empty());
    assert_eq!(oms.pending_fills["broker"].len(), 2);
    for state in [&oms, &open(&file)] {
        assert_eq!(state.get_order(id).unwrap().status, OrderStatus::Pending);
        assert!(state.get_position("AAA").is_none());
        assert!(state
            .state_store()
            .unwrap()
            .load_fills()
            .unwrap()
            .is_empty());
    }
    db.execute_batch("DROP TRIGGER fail_second;").unwrap();
    drop(oms);
    let mut oms = open(&file);
    oms.mark_submitted(id, "broker").unwrap();
    assert!(oms.pending_fills.is_empty());
    let restored = open(&file);
    assert!(restored.pending_fills.is_empty());
    assert_eq!(restored.get_order(id).unwrap().status, OrderStatus::Filled);
    assert_eq!(restored.get_position("AAA").unwrap().quantity, 2.);
    assert_eq!(
        restored.state_store().unwrap().load_fills().unwrap().len(),
        2
    );
}

#[test]
fn failed_position_write_rolls_back_fill_and_order_before_publication() {
    let file = NamedTempFile::new().unwrap();
    let mut oms = open(&file);
    let first = submit(&mut oms);
    let id = &first.order_id;
    oms.mark_submitted(id, "broker").unwrap();
    oms.on_fill(first.clone()).unwrap();
    let db = rusqlite::Connection::open(file.path()).unwrap();
    db.execute_batch(
        "CREATE TRIGGER fail_position BEFORE INSERT ON positions
         BEGIN SELECT RAISE(ABORT, 'injected failure'); END;",
    )
    .unwrap();
    assert!(oms.on_fill(second(&first)).is_err());
    for state in [&oms, &open(&file)] {
        assert_eq!(state.get_order(id).unwrap().filled_quantity, 1.);
        assert_eq!(state.get_position("AAA").unwrap().quantity, 1.);
        assert_eq!(state.state_store().unwrap().load_fills().unwrap().len(), 1);
    }
    db.execute_batch("DROP TRIGGER fail_position;").unwrap();
    oms.on_fill(second(&first)).unwrap();
    assert_eq!(open(&file).get_position("AAA").unwrap().quantity, 2.);
}

#[test]
fn stale_callbacks_cannot_replace_a_newer_position_or_reopen_a_cancelled_order() {
    let file = NamedTempFile::new().unwrap();
    let mut writer = open(&file);
    let first = submit(&mut writer);
    writer.mark_submitted(&first.order_id, "broker").unwrap();
    let mut other = submit(&mut writer);
    other.fill_id = "other-fill".into();
    other.broker_order_id = "other".into();
    writer.mark_submitted(&other.order_id, "other").unwrap();
    let mut stale = open(&file);
    writer.on_fill(first.clone()).unwrap();
    assert!(stale.on_fill(other.clone()).is_err());
    assert!(stale.get_position("AAA").is_none());
    stale.restore_state().unwrap();
    writer.cancel_order(&first.order_id).unwrap();
    assert!(stale.on_fill(second(&first)).is_err());
    stale.restore_state().unwrap();
    stale.on_fill(other).unwrap();
    let current = open(&file);
    assert_eq!(
        current.get_order(&first.order_id).unwrap().status,
        OrderStatus::Cancelled
    );
    assert_eq!(current.get_position("AAA").unwrap().quantity, 2.);
    assert_eq!(
        current.state_store().unwrap().load_fills().unwrap().len(),
        2
    );
}

#[test]
fn stale_acknowledgements_cancellations_and_replays_cannot_hide_a_new_fill() {
    let file = NamedTempFile::new().unwrap();
    let mut writer = open(&file);
    let first = submit(&mut writer);
    let id = &first.order_id;
    let mut pending = open(&file);
    writer.mark_submitted(id, "broker").unwrap();
    let mut submitted = open(&file);
    writer.on_fill(first.clone()).unwrap();
    for stale in [&mut pending, &mut submitted] {
        assert!(stale.mark_submitted(id, "broker").is_err());
        assert!(stale.cancel_order(id).is_err());
        assert!(stale.on_fill(first.clone()).is_err());
        assert!(stale.get_position("AAA").is_none());
        stale.restore_state().unwrap();
        stale.on_fill(first.clone()).unwrap();
        assert_eq!(
            stale.get_order(id).unwrap().status,
            OrderStatus::PartiallyFilled
        );
        assert_eq!(stale.get_position("AAA").unwrap().quantity, 1.);
    }
}

#[test]
fn queue_ownership_and_prefix_are_checked_in_memory_and_in_the_ledger() {
    let file = NamedTempFile::new().unwrap();
    let mut writer = open(&file);
    let first = submit(&mut writer);
    let mut other = submit(&mut writer);
    other.fill_id = "other-fill".into();
    let mut stale = open(&file);
    writer.on_fill(first.clone()).unwrap();
    let store = writer.state_store().unwrap();
    assert!(store.save_fill(&first).is_err());
    assert!(store
        .save_order(writer.get_order(&first.order_id).unwrap())
        .is_err());
    let mut different = second(&first);
    different.broker_order_id = "wrong".into();
    for oms in [&mut writer, &mut stale] {
        assert!(oms.on_fill(different.clone()).is_err());
        assert!(oms.on_fill(other.clone()).is_err());
        assert!(oms.mark_submitted(&other.order_id, "broker").is_err());
        assert!(oms.mark_submitted(&first.order_id, "wrong").is_err());
        assert!(oms.cancel_order(&first.order_id).is_err());
    }
    assert!(stale.mark_submitted(&first.order_id, "broker").is_err());
    assert!(stale.on_fill(first.clone()).is_err());
    stale.restore_state().unwrap();
    writer.on_fill(second(&first)).unwrap();
    assert!(stale.mark_submitted(&first.order_id, "broker").is_err());
    assert!(stale.on_fill(first.clone()).is_err());
    writer.mark_submitted(&first.order_id, "broker").unwrap();
    stale.restore_state().unwrap();
    assert!(stale.pending_fills.is_empty());
    assert_eq!(stale.get_position("AAA").unwrap().quantity, 2.);
    stale.on_fill(first).unwrap();
}

#[test]
fn an_interrupted_queue_write_or_invalid_restore_does_not_publish_partial_state() {
    let file = NamedTempFile::new().unwrap();
    let mut oms = open(&file);
    let first = submit(&mut oms);
    let db = rusqlite::Connection::open(file.path()).unwrap();
    db.execute_batch(
        "CREATE TRIGGER fail_stage BEFORE INSERT ON pending_fills
         BEGIN SELECT RAISE(ABORT, 'injected failure'); END;",
    )
    .unwrap();
    assert!(oms.on_fill(first.clone()).is_err());
    assert!(oms.pending_fills.is_empty());
    assert!(open(&file).pending_fills.is_empty());

    db.execute_batch("DROP TRIGGER fail_stage;").unwrap();
    oms.on_fill(first.clone()).unwrap();
    oms.on_fill(second(&first)).unwrap();
    db.execute(
        "UPDATE pending_fills SET broker_order_id='other' WHERE fill_id='late'",
        [],
    )
    .unwrap();
    assert!(oms.restore_state().is_err());
    assert_eq!(oms.pending_fills["broker"].len(), 2);
    assert!(oms.mark_submitted(&first.order_id, "broker").is_err());
    assert!(oms.get_position("AAA").is_none());
    assert!(oms.state_store().unwrap().load_fills().unwrap().is_empty());
}

#[test]
fn a_later_quote_survives_a_fill_staged_against_the_previous_mark() {
    for external in [None, Some(45.)] {
        let file = NamedTempFile::new().unwrap();
        let mut oms = open(&file);
        let first = submit(&mut oms);
        oms.mark_submitted(&first.order_id, "broker").unwrap();
        oms.on_fill(first.clone()).unwrap();
        oms.update_market_price("AAA", 39.);
        oms.update_market_price("AAA", 40.);
        if let Some(price) = external {
            let mut marked = oms.get_position("AAA").unwrap().clone();
            marked.market_price = price;
            SqliteStateStore::new(file.path())
                .unwrap()
                .save_position(&marked)
                .unwrap();
        }
        oms.on_fill(second(&first)).unwrap();
        for state in [&oms, &open(&file)] {
            let pos = state.get_position("AAA").unwrap();
            assert_eq!(pos.quantity, 2.);
            assert_eq!(pos.market_price, external.unwrap_or(40.));
        }
    }
}

#[test]
fn a_legacy_read_only_store_needs_no_queue_migration() {
    let file = NamedTempFile::new().unwrap();
    let first = submit(&mut open(&file));
    let db = rusqlite::Connection::open(file.path()).unwrap();
    db.execute_batch("DROP TABLE pending_fills").unwrap();
    let reader = SqliteStateStore::open_read_only(file.path()).unwrap();
    let mut oms = OrderManagementSystem::new(Some(reader));
    oms.restore_state().unwrap();
    assert!(oms.get_order(&first.order_id).is_some());
    assert!(oms.pending_fills.is_empty());
    assert!(db.prepare("SELECT * FROM pending_fills").is_err());
}

#[test]
fn two_decimal_partial_fills_settle_and_flatten_exactly() {
    let mut oms = OrderManagementSystem::new_in_memory().unwrap();
    for (side, broker, remaining) in [(OrderSide::Buy, "buy", 0.3), (OrderSide::Sell, "sell", 0.)] {
        let id = oms
            .submit_order(Order::new("AAA", side, 0.3, OrderType::Market))
            .unwrap();
        for quantity in [0.1, 0.2] {
            oms.on_fill(Fill {
                fill_id: format!("{broker}-{quantity}"),
                order_id: id.clone(),
                broker_order_id: broker.into(),
                symbol: "AAA".into(),
                side,
                quantity,
                price: 10.,
                commission: 0.,
                filled_at: Utc::now(),
            })
            .unwrap();
        }
        oms.restore_state().unwrap();
        oms.mark_submitted(&id, broker).unwrap();
        assert_eq!(oms.get_order(&id).unwrap().filled_quantity, 0.3);
        assert_eq!(oms.get_position("AAA").unwrap().quantity, remaining);
    }
    assert_eq!(oms.get_position("AAA").unwrap().avg_cost, 0.);
}
