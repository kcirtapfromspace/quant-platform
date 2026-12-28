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
struct Server {
    asked: Vec<String>,
    nonces: HashSet<String>,
    asleep: bool,
    login_over: bool,
    broken: Option<u16>,
    /// There is a second account, and its balance answers with this error.
    second: Option<u16>,
    /// The first one does as well.
    first_too: bool,
    positions: Vec<Value>,
}

type Shared = Arc<Lock<Server>>;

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
    let mut server = server.lock().unwrap();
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
    assert_eq!(given, signature(&address, &signed, SECRET, token_secret));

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
        other => panic!("nobody may ask for {other}"),
    };
    axum::Json(json).into_response()
}

fn part_of(url: &Url, name: &str) -> Option<usize> {
    let mut pairs = url.query_pairs();
    pairs.find(|(n, _)| n == name)?.1.parse().ok()
}

fn position(id: i64, symbol: &str, quantity: f64, cost: f64) -> Value {
    json!({ "positionId": id, "Product": { "symbol": symbol, "securityType": "EQ" },
            "symbolDescription": "a longer name", "quantity": quantity, "marketValue": 134.09,
            "daysGain": -3.92, "totalCost": cost, "totalGain": 134.09 - cost,
            "Quick": { "lastTrade": 44.7, "quoteStatus": "DELAYED" } })
}

async fn server() -> (Shared, Etrade) {
    let shared = Shared::default();
    let app = Router::new().fallback(answer).with_state(shared.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (shared, Etrade::at(&address, Keys::made_up()).unwrap())
}

async fn log_in(etrade: &Etrade) -> View {
    etrade.begin_login().await.unwrap();
    etrade.finish_login(" WXYZ89 ").await.unwrap()
}

/// The next look asks again.
async fn later(etrade: &Etrade) {
    etrade.session.lock().await.looked = None;
}

fn asked(server: &Shared) -> Vec<String> {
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
        signature(address, &signed, "kd94hf93k423kf44", "pfkkdhi9sl3r4s00"),
        "MdpQcU8iPSUjWoN/UDMsK2sui9I="
    );
}

#[test]
fn has_one_address_and_no_way_to_an_order() {
    assert_eq!(ETRADE, "https://api.etrade.com");
    let code = include_str!("../etrade.rs");
    assert_eq!(
        code.matches("https://").count(),
        2,
        "E*TRADE and its login page"
    );
    // Orders are at /v1/accounts/…/orders, and are sent with POST and PUT.
    for forbidden in [
        "/orders",
        "orders/",
        "preview.json",
        "place.json",
        ".post(",
        ".put(",
        ".delete(",
        ".request(",
        "Method::",
    ] {
        assert!(!code.contains(forbidden), "{forbidden}");
    }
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
    assert_eq!(view.problem.unwrap(), "The login has ended. Log in again");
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
