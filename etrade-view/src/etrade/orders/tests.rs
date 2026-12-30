use super::super::tests::{
    asked, later, log_in, position, server, server_with, Server, Shared, RULES,
};
use super::*;

const PLACE: &str = "POST /v1/accounts/JIdOIAcSpwR1Jva7RQBraQ/orders/place.json";

/// E*TRADE's preview of an order, in the form of the example in its description.
fn preview_of(symbol: &str, action: &str, quantity: f64, limit: f64, stop: f64) -> Value {
    json!({ "PreviewOrderResponse": { "orderType": "EQ", "totalOrderValue": 446.99,
        "Order": [{ "orderTerm": "GOOD_FOR_DAY", "limitPrice": limit, "stopPrice": stop,
            "Instrument": [{ "Product": { "symbol": symbol, "securityType": "EQ" },
                "orderAction": action, "quantityType": "QUANTITY", "quantity": quantity }],
            "messages": { "Message": [{ "code": 1042, "type": "WARNING",
                "description": "200|You have an existing open order." }] },
            "estimatedCommission": 0, "estimatedTotalAmount": 446.99 }],
        "PreviewIds": [{ "previewId": 1020563279 }] } })
}

fn placed() -> (u16, Value) {
    (
        200,
        json!({ "PlaceOrderResponse": { "OrderIds": [{ "orderId": 485 }] } }),
    )
}

async fn ready() -> (Shared, Etrade, String) {
    let (server, etrade) = server().await;
    {
        let mut server = server.lock().unwrap();
        server.positions = vec![json!([
            position(1, "AAA", 10.0, 100.0),
            position(2, "BBB", -4.0, 100.0)
        ])];
        server.preview = Some(preview_of("AAA", "SELL", 10.0, 44.7, 0.0));
        server.placed = Some(placed());
    }
    let account = log_in(&etrade).await.accounts[0].id.clone();
    asked(&server);
    (server, etrade, account)
}

fn close(account: &str, quantity: f64, limit: Option<f64>) -> Wish {
    Wish {
        account: account.into(),
        what: What::Close {
            position: 1,
            quantity,
            limit,
        },
    }
}

#[tokio::test]
async fn sends_exactly_what_the_person_saw_and_only_once() {
    let (server, etrade, account) = ready().await;
    let preview = etrade
        .prepare(close(&account, 10.0, Some(44.7)))
        .await
        .unwrap();
    assert_eq!(
        (preview.total, preview.commission),
        (Some(446.99), Some(0.0))
    );
    assert_eq!(preview.warnings, ["You have an existing open order."]);
    assert!(preview.can_be_sent);
    assert!(
        !asked(&server).contains(&PLACE.to_owned()),
        "a preview sends nothing"
    );

    let sent = etrade.send(&preview.id).await.unwrap();
    assert_eq!(sent.order, Some(485));
    assert_eq!(
        asked(&server).iter().filter(|page| *page == PLACE).count(),
        1
    );
    let bodies = server.lock().unwrap().bodies.clone();
    let [seen, order] = &bodies[..] else {
        panic!("{bodies:?}")
    };
    let (seen, mut order) = (
        seen["PreviewOrderRequest"].clone(),
        order["PlaceOrderRequest"].clone(),
    );
    let previews = order.as_object_mut().unwrap().remove("PreviewIds").unwrap();
    assert_eq!(previews, json!([{ "previewId": 1020563279 }]));
    assert_eq!(order, seen);
    assert_eq!(seen["clientOrderId"].as_str().unwrap().len(), 20);
    let one = &seen["Order"][0];
    assert_eq!(
        (&one["priceType"], &one["limitPrice"]),
        (&json!("LIMIT"), &json!("44.7"))
    );
    assert_eq!(one["Instrument"][0]["orderAction"], "SELL");
    assert_eq!(one["Instrument"][0]["quantity"], "10");

    let again = etrade.send(&preview.id).await.unwrap_err().0;
    assert!(again.contains("used already"), "{again}");
    assert!(!asked(&server).contains(&PLACE.to_owned()));
}

#[tokio::test]
async fn never_repeats_an_order_after_an_unclear_answer() {
    for (answer, told) in [
        ((500, json!({})), "did not say whether"),
        (
            (200, json!({ "PlaceOrderResponse": {} })),
            "did not say whether",
        ),
        (
            (
                400,
                json!({ "Error": { "code": 1, "message": "Not enough shares." } }),
            ),
            "E*TRADE says: Not enough shares.",
        ),
    ] {
        let (server, etrade, account) = ready().await;
        let preview = etrade
            .prepare(close(&account, 10.0, Some(44.7)))
            .await
            .unwrap();
        server.lock().unwrap().placed = Some(answer);
        let refused = etrade.send(&preview.id).await.unwrap_err().0;
        assert!(refused.contains(told), "{refused}");
        assert!(etrade.send(&preview.id).await.is_err());
        assert_eq!(
            asked(&server).iter().filter(|page| *page == PLACE).count(),
            1
        );
        let is_unclear = told.contains("did not say");
        let next = etrade.prepare(close(&account, 10.0, Some(44.7))).await;
        assert_eq!(next.is_err(), is_unclear);
        if !is_unclear {
            continue;
        }
        assert!(next.unwrap_err().0.contains("Wait a minute"));
        // After a minute the account has to be seen first, and then it goes on.
        let mut session = etrade.session.lock().await;
        let since = Instant::now().checked_sub(TIME_TO_APPEAR).unwrap();
        session.unclear.insert(account.clone(), since);
        drop(session);
        server.lock().unwrap().waiting = Some(waiting("AAA", "SELL", 40.0, 10.0));
        let next = etrade.prepare(close(&account, 10.0, Some(44.7))).await;
        assert!(next.unwrap_err().0.contains("Orders wait for 10"));
        server.lock().unwrap().waiting = None;
        later(&etrade).await;
        let next = etrade.prepare(close(&account, 10.0, Some(44.7))).await;
        assert!(next.is_ok());
    }
}

fn waiting(symbol: &str, action: &str, stop: f64, quantity: f64) -> Value {
    json!({ "OrdersResponse": { "Order": [{ "orderId": 96, "OrderDetail": [{
        "status": "OPEN", "stopPrice": stop, "Instrument": [{
            "Product": { "symbol": symbol, "securityType": "EQ" }, "orderAction": action,
            "orderedQuantity": quantity, "filledQuantity": 0 }] }] }] } })
}

#[tokio::test]
async fn of_two_previews_for_the_same_shares_only_one_is_sent() {
    let (server, etrade, account) = ready().await;
    let mut ids = Vec::new();
    for _ in 0..2 {
        let wish = close(&account, 10.0, Some(44.7));
        ids.push(etrade.prepare(wish).await.unwrap().id);
    }
    asked(&server);
    etrade.send(&ids[0]).await.unwrap();
    // E*TRADE's list does not have it yet, and still the other one is worth nothing.
    assert!(etrade.send(&ids[1]).await.is_err());
    let pages = asked(&server);
    assert_eq!(pages.iter().filter(|page| *page == PLACE).count(), 1);
}

#[tokio::test]
async fn sends_nothing_when_the_account_is_not_what_it_was() {
    let sold = |server: &mut Server| {
        server.positions = vec![json!([position(1, "AAA", 4.0, 100.0)])];
    };
    let gone = |server: &mut Server| {
        server.positions = vec![json!([position(2, "BBB", -4.0, 100.0)])];
    };
    let other = |server: &mut Server| {
        server.positions = vec![json!([position(1, "ZZZ", 10.0, 100.0)])];
    };
    let waits = |server: &mut Server| {
        server.waiting = Some(waiting("AAA", "SELL", 40.0, 7.0));
    };
    let unknown = |server: &mut Server| server.waiting = Some(json!({ "something": "else" }));
    let silent = |server: &mut Server| server.first_too = true;
    let over = |server: &mut Server| server.login_over = true;
    type Change = fn(&mut Server);
    let cases: [(Change, &str); 7] = [
        (sold, "has only 4"),
        (gone, "not there any more"),
        (other, "not the same as in the preview"),
        (waits, "Orders wait for 7 of the 10"),
        (unknown, "could sell twice"),
        (silent, "does not show this account"),
        (over, "Log in at E*TRADE first"),
    ];
    for (change, told) in cases {
        let (server, etrade, account) = ready().await;
        let wish = close(&account, 10.0, Some(44.7));
        let preview = etrade.prepare(wish).await.unwrap();
        asked(&server);
        change(&mut server.lock().unwrap());
        let refused = etrade.send(&preview.id).await.unwrap_err().0;
        assert!(refused.contains(told), "{refused}");
        assert!(!asked(&server).contains(&PLACE.to_owned()), "{told}");
    }
}

#[tokio::test]
async fn refuses_a_preview_of_something_else() {
    let (server, etrade, account) = ready().await;
    for wrong in [
        preview_of("AAA", "SELL", 100.0, 44.7, 0.0),
        preview_of("AAA", "BUY", 10.0, 44.7, 0.0),
        preview_of("ZZZ", "SELL", 10.0, 44.7, 0.0),
        preview_of("AAA", "SELL", 10.0, 4.47, 0.0),
    ] {
        server.lock().unwrap().preview = Some(wrong);
        let refused = etrade
            .prepare(close(&account, 10.0, Some(44.7)))
            .await
            .unwrap_err()
            .0;
        assert!(refused.contains("another order"), "{refused}");
    }
    assert!(etrade.session.lock().await.prepared.is_empty());
}

#[tokio::test]
async fn ends_with_the_preview_while_orders_are_off() {
    let rules = Rules {
        sends_orders: false,
        ..RULES
    };
    let (server, etrade) = server_with(rules, None).await;
    server.lock().unwrap().positions = vec![json!([position(1, "AAA", 10.0, 100.0)])];
    server.lock().unwrap().preview = Some(preview_of("AAA", "SELL", 10.0, 44.7, 0.0));
    let account = log_in(&etrade).await.accounts[0].id.clone();
    let preview = etrade
        .prepare(close(&account, 10.0, Some(44.7)))
        .await
        .unwrap();
    assert!(!preview.can_be_sent);
    asked(&server);
    assert!(etrade.send(&preview.id).await.is_err());
    assert!(etrade.cancel(&account, 96).await.is_err());
    assert!(asked(&server).is_empty());
}

#[tokio::test]
async fn an_old_preview_is_worth_nothing() {
    let (server, etrade, account) = ready().await;
    let preview = etrade
        .prepare(close(&account, 10.0, Some(44.7)))
        .await
        .unwrap();
    asked(&server);
    let mut session = etrade.session.lock().await;
    let old = Instant::now().checked_sub(TIME_TO_DECIDE).unwrap();
    session.prepared.get_mut(&preview.id).unwrap().at = old;
    drop(session);
    assert!(etrade
        .send(&preview.id)
        .await
        .unwrap_err()
        .0
        .contains("too old"));
    assert!(asked(&server).is_empty());
}

#[tokio::test]
async fn cancels_and_looks_again() {
    let (server, etrade, account) = ready().await;
    etrade.cancel(&account, 96).await.unwrap();
    let pages = asked(&server);
    assert_eq!(
        pages[0],
        "PUT /v1/accounts/JIdOIAcSpwR1Jva7RQBraQ/orders/cancel.json"
    );
    assert!(pages.len() > 1);
    let bodies = server.lock().unwrap().bodies.clone();
    assert_eq!(bodies, [json!({ "CancelOrderRequest": { "orderId": 96 } })]);
}

#[tokio::test]
async fn does_not_sell_the_same_shares_twice() {
    let (server, etrade, account) = ready().await;
    server.lock().unwrap().waiting = Some(json!({ "OrdersResponse": { "Order": [{ "orderId": 96,
        "OrderDetail": [{ "status": "OPEN", "stopPrice": 40, "Instrument": [{
            "Product": { "symbol": "AAA", "securityType": "EQ" }, "orderAction": "SELL",
            "orderedQuantity": 8, "filledQuantity": 1 }] }] }] } }));
    later(&etrade).await;
    let refused = etrade
        .prepare(close(&account, 4.0, None))
        .await
        .unwrap_err()
        .0;
    assert_eq!(refused, "Orders wait for 7 of the 10. Cancel them first");
    // Without the list nobody knows.
    server.lock().unwrap().waiting = Some(json!({ "something": "else" }));
    later(&etrade).await;
    let refused = etrade
        .prepare(close(&account, 4.0, None))
        .await
        .unwrap_err()
        .0;
    assert!(refused.contains("could sell twice"), "{refused}");
}

#[tokio::test]
async fn checks_a_wish_before_anybody_is_asked() {
    let (server, etrade, account) = ready().await;
    let stop = |position, stop| What::Stop {
        position,
        quantity: 4.0,
        stop,
        keep: true,
    };
    let buy = |symbol: &str, quantity, limit| What::Buy {
        symbol: symbol.into(),
        quantity,
        limit,
    };
    for (what, told) in [
        (
            What::Close {
                position: 1,
                quantity: 11.0,
                limit: None,
            },
            "has only 10",
        ),
        (
            What::Close {
                position: 1,
                quantity: 0.0,
                limit: None,
            },
            "more than 0",
        ),
        (
            What::Close {
                position: 1,
                quantity: f64::NAN,
                limit: None,
            },
            "more than 0",
        ),
        (
            What::Close {
                position: 1,
                quantity: 1.0,
                limit: Some(1.234),
            },
            "whole cents",
        ),
        (
            What::Close {
                position: 9,
                quantity: 1.0,
                limit: None,
            },
            "not there any more",
        ),
        (stop(1, 45.0), "below the price"),
        (stop(2, 44.0), "above the price"),
        (buy("AAA", 10.0, 101.0), "may buy for $1000 at most"),
        (buy("A/B", 1.0, 1.0), "not the symbol"),
        (buy("", 1.0, 1.0), "not the symbol"),
    ] {
        let wish = Wish {
            account: account.clone(),
            what,
        };
        let refused = etrade.prepare(wish).await.unwrap_err().0;
        assert!(refused.contains(told), "{refused}");
    }
    let elsewhere = Wish {
        account: "other".into(),
        what: stop(1, 40.0),
    };
    assert!(etrade.prepare(elsewhere).await.is_err());
    assert!(asked(&server).is_empty());
}

#[test]
fn gets_out_of_each_kind_the_right_way() {
    let mut held = Position {
        id: 1,
        name: "AAA Jan 15 '27 $95.50 Put".into(),
        symbol: "AAA".into(),
        kind: Kind::Option,
        option: Some(super::super::Terms {
            call: false,
            strike: 95.5,
            expires: "2027-01-15".parse().unwrap(),
        }),
        quantity: 2.0,
        price: Some(3.0),
        value: Some(600.0),
        day_gain: None,
        gain: None,
        cost: None,
        lots: vec![],
        stop: None,
        stops: vec![],
    };
    let mut account = Account {
        id: "a".into(),
        name: "Individual".into(),
        number: "4290".into(),
        taxable: true,
        value: Some(1_000.0),
        cash: Some(50.0),
        positions: vec![held.clone()],
        orders: Some(vec![]),
        problem: None,
    };
    let what = What::Close {
        position: 1,
        quantity: 2.0,
        limit: Some(2.95),
    };
    let content = draft(&what, &account, &RULES).unwrap().content("abc");
    assert_eq!(content["orderType"], "OPTN");
    let one = &content["Order"][0]["Instrument"][0];
    assert_eq!(one["orderAction"], "SELL_CLOSE");
    assert_eq!(
        one["Product"],
        json!({ "securityType": "OPTN", "symbol": "AAA", "callPut": "PUT",
        "expiryYear": "2027", "expiryMonth": "1", "expiryDay": "15", "strikePrice": "95.5" })
    );
    let half = What::Close {
        position: 1,
        quantity: 0.5,
        limit: None,
    };
    assert!(draft(&half, &account, &RULES)
        .unwrap_err()
        .0
        .contains("whole"));

    for (kind, quantity, action) in [
        (Kind::Option, -2.0, Action::BuyClose),
        (Kind::Stock, 2.0, Action::Sell),
        (Kind::Fund, 2.0, Action::Sell),
        (Kind::Stock, -2.0, Action::BuyToCover),
    ] {
        (held.kind, held.quantity) = (kind, quantity);
        assert_eq!(way_out(&held, 2.0, &account).unwrap(), action);
    }
    held.kind = Kind::Other;
    assert!(way_out(&held, 1.0, &account).is_err());

    // Not with money that is not there.
    let buy = What::Buy {
        symbol: "bbb".into(),
        quantity: 1.0,
        limit: 50.01,
    };
    assert!(draft(&buy, &account, &RULES)
        .unwrap_err()
        .0
        .contains("$50.00 in cash"));
    account.cash = Some(50.01);
    let content = draft(&buy, &account, &RULES).unwrap().content("abc");
    assert_eq!(
        content["Order"][0]["Instrument"][0]["Product"]["symbol"],
        "BBB"
    );
    account.cash = None;
    assert!(draft(&buy, &account, &RULES).is_err());
}

#[test]
fn reads_a_wish_from_the_dashboard() {
    let wish: Wish = serde_json::from_value(json!({ "account": "a", "what": "stop", "position": 1,
        "quantity": 2.5, "stop": 40, "keep": true }))
    .unwrap();
    assert_eq!(
        wish.what,
        What::Stop {
            position: 1,
            quantity: 2.5,
            stop: 40.0,
            keep: true
        }
    );
    let wish: Wish =
        serde_json::from_value(json!({ "account": "a", "what": "close", "position": 1,
        "quantity": 2, "limit": null }))
        .unwrap();
    assert_eq!(
        wish.what,
        What::Close {
            position: 1,
            quantity: 2.0,
            limit: None
        }
    );
    let sell_short = json!({ "account": "a", "what": "sell_short", "symbol": "A", "quantity": 1 });
    assert!(serde_json::from_value::<Wish>(sell_short).is_err());
}
