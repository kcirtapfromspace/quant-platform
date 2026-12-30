use super::*;
use axum::{
    extract::{Request, State},
    http::{header, StatusCode as Status},
    response::{IntoResponse, Response},
    Router,
};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex as Lock};

const KEY: &str = "made-up-key";
const SECRET: &str = "made-up-secret";
/// Both have characters that have to be encoded, like the ones in E*TRADE's examples.
const REQUEST_TOKEN: &str = "/iQRgQ+request=";
const ACCESS_TOKEN: &str = "/VbiNY+access=";
const TOKEN_SECRET: &str = "XCF9Rz/token+secret=";
const ACCOUNT_KEY: &str = "JIdOIAcSpwR1Jva7RQBraQ";

/// What the made-up E*TRADE does, and what it was asked.
#[derive(Default)]
pub(super) struct Server {
    pub asked: Vec<String>,
    /// The bodies of the orders, in the same order.
    pub bodies: Vec<Value>,
    /// What comes back for an order: a preview, or one that is placed.
    pub preview: Option<Value>,
    pub placed: Option<(u16, Value)>,
    pub waiting: Option<Value>,
    pub events: Vec<Value>,
    pub no_markers: bool,
    nonces: HashSet<String>,
    pub asleep: bool,
    pub login_over: bool,
    broken: Option<u16>,
    /// There is a second account, and its balance answers with this error.
    second: Option<u16>,
    /// The first one does as well.
    pub first_too: bool,
    pub positions: Vec<Value>,
}

pub(super) type Shared = Arc<Lock<Server>>;

fn parts(header: &str) -> Vec<(String, String)> {
    let parts = header.strip_prefix("OAuth realm=\"\",").unwrap().split(',');
    let decode = |text: &str| {
        let url = Url::parse(&format!("form:?x={text}")).unwrap();
        let value = url.query_pairs().next().unwrap().1.into_owned();
        value
    };
    let pair = |part: &str| {
        let (name, value) = part.split_once('=').unwrap();
        (name.to_owned(), decode(value.trim_matches('"')))
    };
    parts.map(pair).collect()
}

async fn answer(State(server): State<Shared>, request: Request) -> Response {
    let (request, body) = request.into_parts();
    let body = axum::body::to_bytes(body, 100_000).await.unwrap();
    let request = Request::from_parts(request, axum::body::Body::empty());
    let mut server = server.lock().unwrap();
    if !body.is_empty() {
        assert_eq!(request.headers()[header::CONTENT_TYPE], "application/json");
        server.bodies.push(serde_json::from_slice(&body).unwrap());
    }
    let path = request.uri().path().to_owned();
    let query = request.uri().query().unwrap_or_default().to_owned();
    server.asked.push(format!("{} {path}", request.method()));

    // Checks the signature as E*TRADE does: from what arrived.
    let header = request.headers()[header::AUTHORIZATION].to_str().unwrap();
    let mut oauth = parts(header);
    let part = |name: &str| {
        let found = oauth.iter().find(|(n, _)| n == name);
        found.map(|(_, value)| value.clone()).unwrap_or_default()
    };
    let (token, given) = (part("oauth_token"), part("oauth_signature"));
    let (code, callback) = (part("oauth_verifier"), part("oauth_callback"));
    assert_eq!(part("oauth_consumer_key"), KEY);
    assert_eq!(part("oauth_signature_method"), "HMAC-SHA1");
    assert!(server.nonces.insert(part("oauth_nonce")), "a used nonce");
    oauth.retain(|(name, _)| name != "oauth_signature");
    let url = Url::parse(&format!("http://server/?{query}")).unwrap();
    oauth.extend(url.query_pairs().into_owned());
    let host = request.headers()[header::HOST].to_str().unwrap();
    let signed: Vec<_> = oauth.iter().map(|(n, v)| (&n[..], v.clone())).collect();
    let token_secret = if token.is_empty() { "" } else { TOKEN_SECRET };
    let address = format!("http://{host}{path}");
    let method = request.method();
    assert_eq!(
        given,
        signature(method, &address, &signed, SECRET, token_secret)
    );

    if let Some(status) = server.broken {
        return Status::from_u16(status).unwrap().into_response();
    }
    let hand_out = |token: &str| {
        let (token, secret) = (encode(token), encode(TOKEN_SECRET));
        format!("oauth_token={token}&oauth_token_secret={secret}").into_response()
    };
    let not_allowed = || Status::UNAUTHORIZED.into_response();
    match path.as_str() {
        "/oauth/request_token" if callback == "oob" => return hand_out(REQUEST_TOKEN),
        "/oauth/access_token" if token == REQUEST_TOKEN && code == "WXYZ89" => {
            return hand_out(ACCESS_TOKEN)
        }
        _ if token != ACCESS_TOKEN || server.login_over => return not_allowed(),
        "/oauth/renew_access_token" => {
            server.asleep = false;
            return "Access Token has been renewed".into_response();
        }
        "/oauth/revoke_access_token" => return "Revoked".into_response(),
        _ if server.asleep => return not_allowed(),
        _ => {}
    }
    let account = |id: &str, key: &str, status: &str, institution: &str| {
        json!({ "accountId": id, "accountIdKey": key, "accountMode": "MARGIN", "accountName": "",
                "accountDesc": "INDIVIDUAL", "accountStatus": status, "institutionType": institution })
    };
    let page: usize = part_of(&url, "pageNumber").unwrap_or(1);
    let failed = |status: u16| {
        let text = r#"{"Error":{"code":102,"message":"no balance for 840107777"}}"#;
        (Status::from_u16(status).unwrap(), text).into_response()
    };
    let json = match path.strip_prefix("/v1/accounts/").unwrap() {
        "list.json" => {
            let mut accounts = vec![
                account("840104290", ACCOUNT_KEY, "ACTIVE", "BROKERAGE"),
                account("840100001", "closed", "CLOSED", "BROKERAGE"),
                account("840100002", "bank", "ACTIVE", "BANK"),
            ];
            if server.second.is_some() {
                accounts.push(account("840107777", "second", "ACTIVE", "BROKERAGE"));
            }
            json!({ "AccountListResponse": { "Accounts": { "Account": accounts } } })
        }
        "second/balance.json" => return failed(server.second.unwrap()),
        "JIdOIAcSpwR1Jva7RQBraQ/balance.json" if server.first_too => return failed(500),
        "JIdOIAcSpwR1Jva7RQBraQ/balance.json" => {
            assert_eq!(query, "instType=BROKERAGE&realTimeNAV=true");
            json!({ "BalanceResponse": { "accountId": "840104290", "Computed": {
                "netCash": 93921.44, "RealTimeValues": { "totalAccountValue": 101527.04 } } } })
        }
        "JIdOIAcSpwR1Jva7RQBraQ/portfolio.json" => {
            if server.positions.is_empty() {
                return Status::NO_CONTENT.into_response();
            }
            json!({ "PortfolioResponse": { "AccountPortfolio": [{ "accountId": "840104290",
                "Position": server.positions[page - 1], "totalPages": server.positions.len() }] } })
        }
        "JIdOIAcSpwR1Jva7RQBraQ/orders.json" => {
            assert_eq!(query, "count=100&status=OPEN");
            match &server.waiting {
                Some(waiting) => waiting.clone(),
                None => return Status::NO_CONTENT.into_response(),
            }
        }
        "JIdOIAcSpwR1Jva7RQBraQ/orders/preview.json" => {
            assert_eq!(request.method(), "POST");
            server.preview.clone().unwrap()
        }
        "JIdOIAcSpwR1Jva7RQBraQ/orders/place.json" => {
            assert_eq!(request.method(), "POST");
            let (status, answer) = server.placed.clone().unwrap();
            return (Status::from_u16(status).unwrap(), axum::Json(answer)).into_response();
        }
        "JIdOIAcSpwR1Jva7RQBraQ/orders/cancel.json" => {
            assert_eq!(request.method(), "PUT");
            json!({ "CancelOrderResponse": { "orderId": 96 } })
        }
        "JIdOIAcSpwR1Jva7RQBraQ/transactions.json" => {
            if server.events.is_empty() {
                return Status::NO_CONTENT.into_response();
            }
            if server.no_markers {
                // By day, the newest first, and only the first page.
                let to = url.query_pairs().find(|(n, _)| n == "endDate").unwrap().1;
                let to = NaiveDate::parse_from_str(&to, "%m%d%Y").unwrap();
                let day = |e: &&Value| day_of(e["transactionDate"].as_i64().unwrap());
                let page: Vec<_> = server.events.iter().filter(|e| day(e) <= to).collect();
                let page = &page[..page.len().min(EVENTS_A_PAGE)];
                let list = json!({ "TransactionListResponse": { "Transaction": page } });
                return axum::Json(list).into_response();
            }
            let at = part_of(&url, "marker").unwrap_or(0);
            let next = (at + 1 < server.events.len()).then(|| (at + 1).to_string());
            json!({ "TransactionListResponse": { "Transaction": server.events[at],
                "moreTransactions": next.is_some(), "marker": next } })
        }
        other => panic!("nobody may ask for {other}"),
    };
    axum::Json(json).into_response()
}

fn part_of(url: &Url, name: &str) -> Option<usize> {
    let mut pairs = url.query_pairs();
    pairs.find(|(n, _)| n == name)?.1.parse().ok()
}

pub(super) const RULES: Rules = Rules {
    sends_orders: true,
    largest_buy: 1_000.0,
    has_practice: false,
};

pub(super) fn position(id: i64, symbol: &str, quantity: f64, cost: f64) -> Value {
    json!({ "positionId": id, "Product": { "symbol": symbol, "securityType": "EQ" },
            "symbolDescription": "a longer name", "quantity": quantity, "marketValue": 134.09,
            "daysGain": -3.92, "totalCost": cost, "totalGain": 134.09 - cost,
            "Quick": { "lastTrade": 44.7, "quoteStatus": "DELAYED" } })
}

pub(super) async fn server() -> (Shared, Etrade) {
    server_with(RULES, None).await
}

pub(super) async fn server_with(rules: Rules, history: Option<History>) -> (Shared, Etrade) {
    let shared = Shared::default();
    let app = Router::new().fallback(answer).with_state(shared.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (
        shared,
        Etrade::at(&address, Keys::made_up(), rules, history, None).unwrap(),
    )
}

pub(super) async fn log_in(etrade: &Etrade) -> View {
    etrade.begin_login().await.unwrap();
    etrade.finish_login(" WXYZ89 ").await.unwrap()
}

/// The next look asks again.
pub(super) async fn later(etrade: &Etrade) {
    etrade.session.lock().await.looked = None;
}

pub(super) fn asked(server: &Shared) -> Vec<String> {
    std::mem::take(&mut server.lock().unwrap().asked)
}

#[test]
fn signs_the_example_of_the_standard() {
    // RFC 5849, section 1.2: the photo that the printing service fetches.
    let signed = [
        ("oauth_consumer_key", "dpf43f3p2l4k3l03"),
        ("oauth_token", "nnch734d00sl2jdk"),
        ("oauth_signature_method", "HMAC-SHA1"),
        ("oauth_timestamp", "137131202"),
        ("oauth_nonce", "chapoH"),
        ("file", "vacation.jpg"),
        ("size", "original"),
    ]
    .map(|(name, value)| (name, value.to_owned()));
    let address = "http://photos.example.net/photos";
    assert_eq!(
        signature(
            &Method::GET,
            address,
            &signed,
            "kd94hf93k423kf44",
            "pfkkdhi9sl3r4s00"
        ),
        "MdpQcU8iPSUjWoN/UDMsK2sui9I="
    );
}

#[test]
fn has_two_addresses_and_only_one_way_to_an_order() {
    assert_eq!(ETRADE, "https://api.etrade.com");
    assert_eq!(SANDBOX, "https://apisb.etrade.com");
    let code = include_str!("../etrade.rs");
    assert_eq!(code.matches("https://").count(), 3, "and the login page");
    // The pages that change something are asked for by the module of the orders, each of them once.
    let without_spaces = |code: &str| code.split_whitespace().collect::<String>();
    let (code, orders) = (
        without_spaces(code),
        without_spaces(include_str!("orders.rs")),
    );
    for page in ["Preview", "Place", "Cancel"] {
        let asks = format!("Page::{page}{{account:&key,");
        let times = |code: &str| code.matches(&asks).count();
        assert_eq!((times(&code), times(&orders)), (0, 1), "{page}");
    }
}

#[test]
fn practice_never_reaches_the_real_accounts() {
    let off = Rules {
        sends_orders: false,
        ..RULES
    };
    let real = Etrade::new(Keys::made_up(), off, None, None).unwrap();
    assert!(!real.is_practice() && !real.rules.sends_orders);
    let practice = Etrade::practice(Keys::made_up(), off).unwrap();
    assert!(practice.is_practice() && practice.rules.sends_orders);
    assert_eq!(practice.address, SANDBOX);
    assert!(practice.history.is_none());
}

#[test]
fn takes_only_the_number_out_of_an_error() {
    for (text, code) in [
        (
            r#"{"Error":{"code":102,"message":"no data for 840104290"}}"#,
            Some("102"),
        ),
        (
            "<Error>\n<code>1019</code><message>840104290</message></Error>",
            Some("1019"),
        ),
        ("<code></code><message>840104290</message>", None),
        ("code: 840104290", None),
        ("nothing here", None),
        ("code", None),
        ("", None),
    ] {
        assert_eq!(error_code(text), code, "{text}");
    }
}

#[test]
fn says_which_file_is_wrong_and_never_what_is_in_it() {
    let folder = std::env::temp_dir().join(format!("etrade-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&folder).unwrap();
    let wrong = || format!("{:#}", Keys::from_folder(&folder).err().unwrap());
    assert!(wrong().contains("no file for the key"));
    std::fs::write(folder.join("key"), "a1b2\n").unwrap();
    assert!(wrong().contains("no file for the secret"));
    for value in [
        "",
        "<sensitive>",
        "op://vault/sensitive",
        "sensitive 1",
        "sensitive\t2",
    ] {
        std::fs::write(folder.join("secret"), value).unwrap();
        let text = wrong();
        assert!(text.contains("the secret is"), "{text}");
        assert!(!text.contains("sensitive"), "{text}");
    }
    std::fs::write(folder.join("secret"), "c3d4\n").unwrap();
    let keys = Keys::from_folder(&folder).unwrap();
    assert_eq!((&*keys.key, &*keys.secret), ("a1b2", "c3d4"));
    std::fs::remove_dir_all(folder).unwrap();
}

#[tokio::test]
async fn a_person_logs_in_looks_and_logs_out() {
    let (server, etrade) = server().await;
    let pages = [
        json!([
            position(1, "AAA", 3.0, 100.0),
            position(2, "BBB", -120.0, 0.0)
        ]),
        json!([
            position(2, "BBB", -120.0, 0.0),
            position(3, "CCC", 0.5, 10.0)
        ]),
    ];
    server.lock().unwrap().positions = pages.into();

    let before = etrade.view().await;
    assert!(!before.logged_in && before.accounts.is_empty());
    assert!(asked(&server).is_empty(), "nobody has logged in yet");

    let page = Url::parse(&etrade.begin_login().await.unwrap()).unwrap();
    assert_eq!(page.host_str(), Some("us.etrade.com"));
    let given: Vec<_> = page.query_pairs().into_owned().collect();
    let expected = [("key", KEY), ("token", REQUEST_TOKEN)];
    assert_eq!(given, expected.map(|(n, v)| (n.to_owned(), v.to_owned())));

    let view = etrade.finish_login("WXYZ89").await.unwrap();
    assert!(view.logged_in && view.updated_at.is_some());
    assert_eq!(view.problem, None);
    let [account] = &view.accounts[..] else {
        panic!("only the open brokerage account belongs here: {view:?}")
    };
    assert_eq!((&*account.name, &*account.number), ("INDIVIDUAL", "4290"));
    assert_eq!(account.value, Some(101_527.04));
    assert_eq!(account.cash, Some(93_921.44));
    let held: Vec<_> = account
        .positions
        .iter()
        .map(|p| (&*p.symbol, p.quantity))
        .collect();
    assert_eq!(held, [("AAA", 3.0), ("BBB", -120.0), ("CCC", 0.5)]);
    assert_eq!(account.positions[0].price, Some(44.7));
    assert!((account.positions[0].gain.unwrap() - 34.09).abs() < 1e-9);
    // Without a known cost there is no gain, whatever E*TRADE says.
    assert_eq!(account.positions[1].gain, None);

    // Nothing in it lets anybody in, or names the account.
    let sent = serde_json::to_string(&view).unwrap();
    for hidden in [
        KEY,
        SECRET,
        ACCESS_TOKEN,
        TOKEN_SECRET,
        ACCOUNT_KEY,
        "840104290",
    ] {
        assert!(!sent.contains(hidden), "{hidden}");
    }

    // A second look at once does not ask again.
    let requests = asked(&server);
    assert_eq!(etrade.view().await, view);
    assert!(asked(&server).is_empty());
    assert_eq!(
        requests,
        [
            "GET /oauth/request_token",
            "GET /oauth/access_token",
            "GET /v1/accounts/list.json",
            "GET /v1/accounts/JIdOIAcSpwR1Jva7RQBraQ/balance.json",
            "GET /v1/accounts/JIdOIAcSpwR1Jva7RQBraQ/portfolio.json",
            "GET /v1/accounts/JIdOIAcSpwR1Jva7RQBraQ/portfolio.json",
            "GET /v1/accounts/JIdOIAcSpwR1Jva7RQBraQ/orders.json",
        ]
    );

    let out = etrade.log_out().await;
    assert!(!out.logged_in && out.accounts.is_empty() && out.problem.is_none());
    assert_eq!(asked(&server), ["GET /oauth/revoke_access_token"]);
    later(&etrade).await;
    assert_eq!(etrade.view().await, out);
    assert!(asked(&server).is_empty());
}

#[tokio::test]
async fn an_account_can_be_empty() {
    let (_, etrade) = server().await;
    let view = log_in(&etrade).await;
    assert_eq!(view.problem, None);
    assert!(view.accounts[0].positions.is_empty());
}

#[tokio::test]
async fn wakes_up_a_login_and_notices_when_it_is_over() {
    let (server, etrade) = server().await;
    log_in(&etrade).await;
    asked(&server);

    server.lock().unwrap().asleep = true;
    later(&etrade).await;
    let view = etrade.view().await;
    assert!(view.logged_in && view.problem.is_none());
    assert_eq!(asked(&server)[1], "GET /oauth/renew_access_token");

    server.lock().unwrap().login_over = true;
    later(&etrade).await;
    let view = etrade.view().await;
    assert!(!view.logged_in && view.accounts.is_empty());
    assert_eq!(view.problem, None, "this is so every midnight");
    asked(&server);
    etrade.view().await;
    assert!(asked(&server).is_empty(), "it asks without a login");
}

#[tokio::test]
async fn keeps_the_last_numbers_while_etrade_is_broken() {
    let (server, etrade) = server().await;
    let good = log_in(&etrade).await;
    // 302 as well: it must not follow to another address.
    for status in [500, 302] {
        server.lock().unwrap().broken = Some(status);
        later(&etrade).await;
        let view = etrade.view().await;
        assert!(view.logged_in && view.accounts == good.accounts);
        assert_eq!(view.updated_at, good.updated_at);
        assert!(view.problem.unwrap().contains(&status.to_string()));
    }
    let out = etrade.log_out().await;
    assert!(!out.logged_in && out.accounts.is_empty());
    assert!(out.problem.unwrap().contains("did not confirm"));
}

#[tokio::test]
async fn a_code_works_once_and_only_after_the_login_page() {
    let (server, etrade) = server().await;
    let reason = |answer: Result<View, Refused>| answer.unwrap_err().0;

    assert!(reason(etrade.finish_login("WXYZ89").await).contains("Start again"));
    assert!(reason(etrade.finish_login("https://elsewhere").await).contains("not a code"));
    assert!(asked(&server).is_empty());

    etrade.begin_login().await.unwrap();
    assert!(reason(etrade.finish_login("WRONG1").await).contains("does not accept this code"));
    assert!(reason(etrade.finish_login("WXYZ89").await).contains("Start again"));

    // An error on the way says nothing about the code.
    etrade.begin_login().await.unwrap();
    server.lock().unwrap().broken = Some(500);
    assert!(reason(etrade.finish_login("WXYZ89").await).contains("error 500"));
    server.lock().unwrap().broken = None;
    assert!(etrade.finish_login("WXYZ89").await.unwrap().logged_in);
}

#[tokio::test]
async fn one_account_that_fails_does_not_hide_the_others() {
    let (server, etrade) = server().await;
    let good = log_in(&etrade).await.accounts;
    server.lock().unwrap().second = Some(500);
    later(&etrade).await;
    let view = etrade.view().await;
    assert_eq!(view.problem, None);
    let [first, second] = &view.accounts[..] else {
        panic!("both belong here: {view:?}")
    };
    assert_eq!(*first, good[0]);
    assert_eq!(
        (&*second.number, second.value, second.cash),
        ("7777", None, None)
    );
    let problem = second.problem.as_deref();
    assert_eq!(problem, Some("E*TRADE answered with error 500, code 102"));

    // When none answers, the last numbers stay.
    server.lock().unwrap().first_too = true;
    later(&etrade).await;
    let worse = etrade.view().await;
    assert_eq!(
        (worse.accounts, worse.updated_at),
        (view.accounts, view.updated_at)
    );
    assert!(worse.problem.unwrap().contains("code 102"));

    // A login that ends in the middle is not a problem of one account.
    server.lock().unwrap().second = Some(401);
    server.lock().unwrap().first_too = false;
    later(&etrade).await;
    let view = etrade.view().await;
    assert!(!view.logged_in && view.accounts.is_empty());
}

#[tokio::test]
async fn reads_options_purchases_and_stops() {
    let (server, etrade) = server().await;
    let mut fund = position(1, "VTI", 10.0, 100.0);
    fund["Product"]["securitySubType"] = json!("ETF");
    fund["positionLot"] = json!([
        { "acquiredDate": 1_767_330_000_000_i64, "remainingQty": 4, "totalCost": 40, "totalGain": 14 },
        { "acquiredDate": 1_704_258_000_000_i64, "remainingQty": 6, "totalCost": 0, "totalGain": 80 },
    ]);
    let mut option = position(2, "AAA", 1.0, 300.0);
    option["Product"] = json!({ "symbol": "AAA", "securityType": "OPTN", "callPut": "PUT",
        "expiryYear": 27, "expiryMonth": 1, "expiryDay": 15, "strikePrice": 95.5 });
    option["symbolDescription"] = json!("AAA Jan 15 '27 $95.50 Put");
    let mut stock = position(3, "AAA", 5.0, 100.0);
    stock["dateAcquired"] = json!(-68_400_000);
    let mut bond = position(4, "912828XX", 1.0, 100.0);
    bond["Product"]["securityType"] = json!("BOND");
    {
        let mut server = server.lock().unwrap();
        server.positions = vec![json!([fund, option, stock, bond])];
        // One of something can come without a list, and a number as a text.
        server.waiting = Some(
            json!({ "OrdersResponse": { "Order": { "orderId": "96", "OrderDetail": {
            "status": "OPEN", "stopPrice": "40.5", "limitPrice": 0, "orderTerm": "GOOD_UNTIL_CANCEL",
            "Instrument": { "Product": { "symbol": "AAA", "securityType": "EQ" },
                "orderAction": "SELL", "orderedQuantity": 5, "filledQuantity": 0 } } } } }),
        );
    }
    let view = log_in(&etrade).await;
    let account = &view.accounts[0];
    let [fund, option, stock, bond] = &account.positions[..] else {
        panic!("{account:?}")
    };
    let day = |text: &str| text.parse::<NaiveDate>().unwrap();
    assert_eq!(fund.kind, Kind::Fund);
    let lots: Vec<_> = fund
        .lots
        .iter()
        .map(|l| (l.bought, l.quantity, l.gain))
        .collect();
    assert_eq!(
        lots,
        [
            (day("2024-01-03"), 6.0, None),
            (day("2026-01-02"), 4.0, Some(14.0))
        ]
    );
    assert_eq!((option.kind, &*option.symbol), (Kind::Option, "AAA"));
    assert_eq!(option.name, "AAA Jan 15 '27 $95.50 Put");
    let terms = option.option.as_ref().unwrap();
    assert_eq!(
        (terms.call, terms.strike, terms.expires),
        (false, 95.5, day("2027-01-15"))
    );
    // The stop is for the shares, and not for the option of the same company.
    assert_eq!((stock.stop, option.stop), (Some(40.5), None));
    assert!(stock.lots.is_empty(), "a date before 1970 is none");
    assert_eq!(bond.kind, Kind::Other);
    let [order] = account.orders.as_deref().unwrap() else {
        panic!("{account:?}")
    };
    assert_eq!(
        (order.id, order.limit, order.until_cancelled),
        (96, None, true)
    );
}

#[tokio::test]
async fn a_stop_counts_only_for_what_it_gets_out_of() {
    let (server, etrade) = server().await;
    let option = |id, strike: f64| {
        let mut option = position(id, "AAA", 2.0, 300.0);
        option["Product"] = json!({ "symbol": "AAA", "securityType": "OPTN", "callPut": "PUT",
            "expiryYear": 2027, "expiryMonth": 1, "expiryDay": 15, "strikePrice": strike });
        option
    };
    let order = |status: &str, product: Value, action: &str, stop: f64, all: f64, filled: f64| {
        json!({ "orderId": 96, "OrderDetail": [{ "status": status, "stopPrice": stop,
            "Instrument": [{ "Product": product, "orderAction": action,
                "orderedQuantity": all, "filledQuantity": filled }] }] })
    };
    let share = |symbol: &str| json!({ "symbol": symbol, "securityType": "EQ" });
    let put = |strike: &str| {
        json!({ "symbol": "AAA", "securityType": "OPTN", "callPut": "PUT", "expiryYear": "27",
            "expiryMonth": "1", "expiryDay": "15", "strikePrice": strike })
    };
    {
        let mut server = server.lock().unwrap();
        server.positions = vec![json!([
            position(1, "AAA", 10.0, 100.0),
            position(2, "BBB", -10.0, 100.0),
            option(3, 90.0),
            option(4, 95.5),
            position(5, "CCC", 5.0, 100.0),
            position(6, "CCC", 5.0, 100.0),
            position(7, "DDD", 10.0, 100.0),
            position(8, "EEE", 10.0, 100.0),
        ])];
        server.waiting = Some(json!({ "OrdersResponse": { "Order": [
            order("OPEN", share("AAA"), "SELL", 38.0, 3.0, 0.0),
            order("INDIVIDUAL_FILLS", share("AAA"), "SELL", 40.0, 6.0, 2.0),
            order("OPEN", share("BBB"), "BUY_TO_COVER", 52.0, 4.0, 0.0),
            order("OPEN", share("BBB"), "BUY_TO_COVER", 50.0, 1.0, 0.0),
            order("OPEN", put("95.5"), "SELL_CLOSE", 2.0, 2.0, 0.0),
            order("OPEN", share("CCC"), "SELL", 40.0, 7.0, 0.0),
            order("CANCEL_REQUESTED", share("DDD"), "SELL", 40.0, 10.0, 0.0),
            order("OPEN", share("EEE"), "SELL", 40.0, 8.0, 0.0),
            order("OPEN", share("EEE"), "SELL", 35.0, 8.0, 0.0),
        ] } }));
    }
    let view = log_in(&etrade).await;
    let stops: Vec<_> = (view.accounts[0].positions.iter())
        .map(|p| {
            let stops: Vec<_> = p.stops.iter().map(|s| (s.price, s.quantity)).collect();
            assert_eq!(p.stop, stops.first().map(|s| s.0));
            stops
        })
        .collect();
    let expected: [&[(f64, f64)]; 8] = [
        &[(40.0, 4.0), (38.0, 3.0)],
        &[(50.0, 1.0), (52.0, 4.0)],
        &[],
        &[(2.0, 2.0)],
        &[(40.0, 5.0)],
        &[(40.0, 2.0)],
        &[],
        &[(40.0, 8.0), (35.0, 2.0)],
    ];
    assert_eq!(stops, expected);
}

#[test]
fn knows_which_accounts_are_taxed_every_year() {
    for (kind, mode, taxed) in [
        ("INDIVIDUAL", "MARGIN", true),
        ("JTWROS", "CASH", true),
        ("CONTRIBUTORY", "IRA", false),
        ("ROTHIRA", "CASH", false),
        ("ROTH_INDIVIDUAL_K", "CASH", false),
        ("IRA_ROLLOVER", "CASH", false),
        ("PROFIT_SHARING", "CASH", false),
    ] {
        assert_eq!(is_taxable(Some(kind), Some(mode)), taxed, "{kind}");
    }
}

#[tokio::test]
async fn writes_down_values_and_what_happened() {
    let (server, etrade) = server_with(RULES, Some(History::in_memory())).await;
    let event = |id: i64, kind: &str, product: Value, amount: f64| {
        json!({ "transactionId": id, "transactionDate": 1_797_570_000_000_i64, "amount": amount,
            "transactionType": kind, "description": "ACH REFID:1234",
            "brokerage": { "product": product, "quantity": 2, "price": 5 } })
    };
    server.lock().unwrap().events = vec![
        json!([event(1, "Bought", json!({ "symbol": "AAA" }), -10.0)]),
        json!(event(2, "Transfer", json!({}), 500.0)),
    ];
    let view = log_in(&etrade).await;
    let id = &view.accounts[0].id;
    let history = etrade.history().unwrap();
    let asks = |server: &Shared| {
        asked(server)
            .iter()
            .filter(|page| page.contains("transactions"))
            .count()
    };
    assert_eq!(asks(&server), 0, "nobody has to wait for it at the login");
    etrade.write_down().await;
    assert_eq!(asks(&server), 2);
    let events = history.events(id, 10).unwrap();
    let told: Vec<_> = events
        .iter()
        .map(|e| (&*e.kind, e.symbol.as_deref(), e.amount))
        .collect();
    assert_eq!(
        told,
        [("Transfer", None, 500.0), ("Bought", Some("AAA"), -10.0)]
    );
    let now = Utc::now().timestamp_millis();
    assert_eq!(
        history.since(id).unwrap(),
        Some(day_of(now) - Days::new(OLDEST_EVENT))
    );
    for account in [id, ALL] {
        let balances = etrade.balances(account, Range::Day).unwrap();
        assert_eq!(balances.points.len(), 1);
        assert_eq!(balances.points[0].value, 101_527.04);
    }
    // Once a day is enough for what happened.
    later(&etrade).await;
    etrade.write_down().await;
    assert_eq!(asks(&server), 0);
}

#[tokio::test]
async fn gets_all_of_the_list_when_etrade_does_not_say_how() {
    let (server, etrade) = server_with(RULES, Some(History::in_memory())).await;
    let last = Utc::now().timestamp_millis() - 86_400_000;
    server.lock().unwrap().no_markers = true;
    server.lock().unwrap().events = (0..120_i64)
        .map(|i| {
            // Three on each day.
            json!({ "transactionId": i, "transactionDate": last - i / 3 * 86_400_000,
                "amount": 1, "transactionType": "Dividend" })
        })
        .collect();
    let id = log_in(&etrade).await.accounts[0].id.clone();
    etrade.write_down().await;
    let history = etrade.history().unwrap();
    assert_eq!(history.events(&id, 1_000).unwrap().len(), 120);

    // It cannot be complete when one day has more than a page.
    let (server, etrade) = server_with(RULES, Some(History::in_memory())).await;
    server.lock().unwrap().no_markers = true;
    server.lock().unwrap().events = (0..60_i64)
        .map(|i| json!({ "transactionId": i, "transactionDate": last, "amount": 1 }))
        .collect();
    log_in(&etrade).await;
    etrade.write_down().await;
    assert_eq!(etrade.history().unwrap().since(&id).unwrap(), None);
}

#[tokio::test]
async fn the_accounts_stay_after_the_login() {
    let file = std::env::temp_dir().join(format!("etrade-{}.db", uuid::Uuid::new_v4()));
    let history = || Some(History::open(&file).unwrap());
    let (server, etrade) = server_with(RULES, history()).await;
    server.lock().unwrap().positions = vec![json!([position(1, "AAA", 2.0, 80.0)])];
    let inside = log_in(&etrade).await;
    assert_eq!(inside.priced_at, None);

    // Midnight.
    server.lock().unwrap().login_over = true;
    later(&etrade).await;
    let after = etrade.view().await;
    assert!(!after.logged_in && after.problem.is_none());
    assert_eq!(after.accounts, inside.accounts);
    assert_eq!(
        after.updated_at.unwrap() / 1_000,
        inside.updated_at.unwrap() / 1_000
    );
    assert_eq!(after.advice, inside.advice);
    assert_eq!(after.risk.len(), 2, "the account, and all together");
    // They are only for looking.
    let wish = json!({ "account": after.accounts[0].id, "what": "close", "position": 1,
        "quantity": 1, "limit": 1 });
    let wish = serde_json::from_value(wish).unwrap();
    assert!(etrade.prepare(wish).await.is_err());

    // A restart, and this time there are prices.
    let now = Utc::now().timestamp_millis();
    let close = |at, close| crate::prices::Close {
        at,
        close,
        shares: None,
    };
    let known = crate::prices::Known {
        days: Arc::new([("AAA".into(), vec![close(now - 3 * 86_400_000, 40.0)])].into()),
        hours: Arc::new([("AAA".into(), vec![close(now, 50.0)])].into()),
    };
    let prices = Some(Prices::made_up(known));
    let etrade = Etrade::new(Keys::made_up(), RULES, history(), prices).unwrap();
    let view = etrade.view().await;
    assert!(!view.logged_in);
    let (then, held) = (&inside.accounts[0], &view.accounts[0].positions[0]);
    assert_eq!((held.price, held.value), (Some(50.0), Some(100.0)));
    assert_eq!(held.day_gain, Some(20.0));
    let more = 100.0 - then.positions[0].value.unwrap();
    assert_eq!(view.accounts[0].value, Some(then.value.unwrap() + more));
    assert_eq!(view.priced_at, Some(now));
    assert_eq!(view.updated_at, after.updated_at);
    let points = etrade.balances(ALL, Range::Day).unwrap().points;
    assert_eq!(points.len(), 1, "written down a moment ago");
    std::fs::remove_file(file).unwrap();
}
