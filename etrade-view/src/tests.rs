use super::*;
use axum::body::Body;
use http_body_util::BodyExt;
use tower::ServiceExt;

const HOST: &str = "quant.example.ts.net";
const JSON: &str = "application/json";
const PASSWORD: &str = "made-up-password-of-the-gate-0123456789";

type Answer = (StatusCode, axum::http::HeaderMap, String);

/// Through the gate.
async fn ask(request: axum::http::request::Builder) -> Answer {
    ask_directly(request.header(PASSWORD_HEADER, PASSWORD)).await
}

async fn ask_directly(request: axum::http::request::Builder) -> Answer {
    let gate = Gate {
        host: HOST.into(),
        password: PASSWORD.into(),
    };
    let rules = Rules {
        sends_orders: false,
        largest_buy: 1_000.0,
        has_practice: true,
    };
    let real = Etrade::new(Keys::made_up(), rules, None, None).unwrap();
    let practice = Etrade::practice(Keys::made_up(), rules).unwrap();
    let app = router(Arc::new(real), Some(Arc::new(practice)), gate);
    let request = request.body(Body::from(r#"{"id":"none"}"#)).unwrap();
    let answer = app.oneshot(request).await.unwrap();
    let (parts, body) = answer.into_parts();
    let body = body.collect().await.unwrap().to_bytes();
    let body = String::from_utf8_lossy(&body).into_owned();
    assert!(!format!("{:?}{body}", parts.headers).contains(PASSWORD));
    (parts.status, parts.headers, body)
}

#[tokio::test]
async fn answers_only_under_the_name_of_the_dashboard() {
    // The accounts are in the dashboard now. Old bookmarks lead there.
    for old in ["/etrade", "/etrade/"] {
        let (_, headers, _) = ask(Request::get(old).header("host", HOST)).await;
        assert_eq!(headers["location"], "/#etrade");
        assert_eq!(headers["cache-control"], "no-store");
    }

    let (_, _, body) = ask(Request::get("/etrade/accounts").header("host", HOST)).await;
    let view: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(view["logged_in"], false);
    assert_eq!(view["accounts"], json!([]));
    assert_eq!(
        (&view["sends_orders"], &view["has_practice"]),
        (&json!(false), &json!(true))
    );
    let practice = Request::get("/etrade/practice/accounts").header("host", HOST);
    let view: serde_json::Value = serde_json::from_str(&ask(practice).await.2).unwrap();
    assert_eq!(view["sends_orders"], true);

    for host in [
        "elsewhere.example",
        "10.244.0.9:8099",
        "quant.example.ts.net.evil.example",
    ] {
        let (status, _, _) = ask(Request::get("/etrade/accounts").header("host", host)).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{host}");
    }
    let (status, _, body) = ask(Request::get("/health").header("host", "10.244.0.9:8099")).await;
    assert_eq!((status, &*body), (StatusCode::OK, "ok"));
}

#[tokio::test]
async fn takes_nothing_that_another_website_could_send() {
    for path in [
        "/etrade/login",
        "/etrade/login/finish",
        "/etrade/logout",
        "/etrade/orders/preview",
        "/etrade/orders/send",
        "/etrade/orders/cancel",
        "/etrade/practice/orders/send",
    ] {
        for kind in ["text/plain", "application/x-www-form-urlencoded"] {
            let request = Request::post(path).header("host", HOST);
            let (status, _, _) = ask(request.header("content-type", kind)).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{path} {kind}");
        }
        // The question that a browser asks first, before it sends JSON from another website.
        let request = Request::options(path).header("host", HOST);
        let request = request.header("origin", "https://elsewhere.example");
        let (status, headers, _) = ask(request).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert!(!headers.contains_key("access-control-allow-origin"));
    }
}

#[tokio::test]
async fn sends_no_real_order_while_that_is_switched_off() {
    let send = |path| {
        Request::post(path)
            .header("host", HOST)
            .header("content-type", JSON)
    };
    let (status, _, body) = ask(send("/etrade/orders/send")).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(body.contains("switched off"), "{body}");
    // In the sandbox it is on, and there is no preview to say yes to.
    let (status, _, body) = ask(send("/etrade/practice/orders/send")).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(body.contains("ask for a new one"), "{body}");
}

#[tokio::test]
async fn reads_a_history_that_is_not_there_as_empty() {
    let (status, _, body) =
        ask(Request::get("/etrade/balances/all?range=week").header("host", HOST)).await;
    let balances: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!((status, &balances["points"]), (StatusCode::OK, &json!([])));
}

#[tokio::test]
async fn answers_nobody_who_comes_around_the_gate() {
    let pages = [
        Request::get as fn(&'static str) -> axum::http::request::Builder,
        Request::post,
    ];
    let paths = [
        "/etrade",
        "/etrade/",
        "/etrade/accounts",
        "/etrade/login",
        "/etrade/login/finish",
        "/etrade/logout",
        "/etrade/orders/send",
        "/etrade/balances/all",
        "/etrade/practice/accounts",
        "/etrade/anything",
        "/",
    ];
    let long = format!("{PASSWORD}0");
    for path in paths {
        for page in pages {
            let request = || page(path).header("host", HOST).header("content-type", JSON);
            let mut answers = vec![ask_directly(request()).await.0];
            for wrong in ["", "wrong", &PASSWORD[1..], &long] {
                let request = request().header(PASSWORD_HEADER, wrong);
                answers.push(ask_directly(request).await.0);
            }
            // The first of two counts, so a second one cannot help.
            let request = request().header(PASSWORD_HEADER, "wrong");
            answers.push(ask(request).await.0);
            assert_eq!(answers, [StatusCode::FORBIDDEN; 6], "{path}");
        }
    }
    let (status, _, body) = ask_directly(Request::get("/health")).await;
    assert_eq!((status, &*body), (StatusCode::OK, "ok"));
}
