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
    let app = router(Etrade::new(Keys::made_up()).unwrap(), gate);
    let request = request.body(Body::from("{}")).unwrap();
    let answer = app.oneshot(request).await.unwrap();
    let (parts, body) = answer.into_parts();
    let body = body.collect().await.unwrap().to_bytes();
    let body = String::from_utf8_lossy(&body).into_owned();
    assert!(!format!("{:?}{body}", parts.headers).contains(PASSWORD));
    (parts.status, parts.headers, body)
}

#[tokio::test]
async fn answers_only_under_the_name_of_the_dashboard() {
    let (status, headers, body) = ask(Request::get("/etrade/").header("host", HOST)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers["cache-control"], "no-store");
    assert!(body.contains("It cannot trade."));

    let (_, headers, _) = ask(Request::get("/etrade").header("host", HOST)).await;
    assert_eq!(headers["location"], "/etrade/");

    let (_, _, body) = ask(Request::get("/etrade/accounts").header("host", HOST)).await;
    let view: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(view["logged_in"], false);
    assert_eq!(view["accounts"], json!([]));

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
    for path in ["/etrade/login", "/etrade/login/finish", "/etrade/logout"] {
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
async fn has_no_page_for_orders() {
    for path in [
        "/etrade/orders",
        "/etrade/orders/preview",
        "/etrade/orders/place",
        "/orders",
    ] {
        for request in [Request::get(path), Request::post(path)] {
            let request = request.header("host", HOST).header("content-type", JSON);
            assert_eq!(ask(request).await.0, StatusCode::NOT_FOUND, "{path}");
        }
    }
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
