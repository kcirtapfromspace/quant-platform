//! Alpaca Markets REST broker adapter.
//!
//! Implements the [`Broker`] trait against the Alpaca v2 REST API.
//!
//! # Authentication
//! Pass your key and secret directly to [`AlpacaBrokerAdapter::new`], or let
//! [`AlpacaBrokerAdapter::from_env`] read `APCA_API_KEY_ID` and
//! `APCA_API_SECRET_KEY` from the environment.
//!
//! # Paper trading
//! Pass `paper: true` to route requests to `https://paper-api.alpaca.markets`
//! instead of the live endpoint.

use reqwest::blocking::Client;
use reqwest::header::{HeaderMap, HeaderValue, InvalidHeaderValue};
use serde::{Deserialize, Serialize};
use tracing::debug;

use crate::broker::{
    valid_broker_id, AccountInfo, Broker, BrokerError, BrokerOrder, BrokerPosition,
};
use crate::models::{Order, OrderSide, OrderStatus, OrderType, TimeInForce};

// ── Constants ─────────────────────────────────────────────────────────────────

const LIVE_BASE_URL: &str = "https://api.alpaca.markets";
const PAPER_BASE_URL: &str = "https://paper-api.alpaca.markets";

// ── Adapter ───────────────────────────────────────────────────────────────────

pub struct AlpacaBrokerAdapter {
    client: Client,
    base_url: String,
}

impl AlpacaBrokerAdapter {
    /// Create a new adapter with explicit credentials.
    ///
    /// Set `paper = true` to use Alpaca's paper-trading endpoint.
    pub fn new(key_id: &str, secret_key: &str, paper: bool) -> Result<Self, BrokerError> {
        let base_url = if paper { PAPER_BASE_URL } else { LIVE_BASE_URL };
        Self::with_base_url(key_id, secret_key, base_url.to_string())
    }

    /// Create a new adapter reading credentials from environment variables
    /// (`APCA_API_KEY_ID` and `APCA_API_SECRET_KEY`).
    pub fn from_env(paper: bool) -> Result<Self, BrokerError> {
        let key_id = std::env::var("APCA_API_KEY_ID")
            .map_err(|_| BrokerError::Config("APCA_API_KEY_ID not set".into()))?;
        let secret_key = std::env::var("APCA_API_SECRET_KEY")
            .map_err(|_| BrokerError::Config("APCA_API_SECRET_KEY not set".into()))?;
        Self::new(&key_id, &secret_key, paper)
    }

    fn with_base_url(
        key_id: &str,
        secret_key: &str,
        base_url: String,
    ) -> Result<Self, BrokerError> {
        let mut headers = HeaderMap::new();
        headers.insert(
            "APCA-API-KEY-ID",
            HeaderValue::from_str(key_id).map_err(header_err)?,
        );
        headers.insert(
            "APCA-API-SECRET-KEY",
            HeaderValue::from_str(secret_key).map_err(header_err)?,
        );

        let client = Client::builder()
            .default_headers(headers)
            .redirect(reqwest::redirect::Policy::none())
            .timeout(std::time::Duration::from_secs(10))
            .build()
            .map_err(BrokerError::Http)?;

        Ok(Self { client, base_url })
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }
}

fn header_err(e: InvalidHeaderValue) -> BrokerError {
    BrokerError::Config(format!("invalid header value: {e}"))
}

// ── Alpaca API request/response shapes ────────────────────────────────────────

#[derive(Serialize)]
struct AlpacaOrderRequest<'a> {
    symbol: &'a str,
    client_order_id: &'a str,
    /// Fractional quantities are supported; Alpaca accepts decimal strings.
    qty: String,
    side: &'a str,
    #[serde(rename = "type")]
    order_type: &'a str,
    time_in_force: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    limit_price: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_price: Option<String>,
}

#[derive(Deserialize)]
struct AlpacaOrderResponse {
    id: String,
    client_order_id: String,
}

#[derive(Deserialize)]
struct AlpacaOrderDetails {
    id: String,
    client_order_id: String,
    symbol: String,
    side: String,
    qty: String,
    filled_qty: String,
    filled_avg_price: Option<String>,
    status: String,
}

#[derive(Deserialize)]
struct AlpacaAccountResponse {
    id: String,
    equity: String,
    last_equity: String,
    trading_blocked: bool,
    account_blocked: bool,
    /// A person stopped trading, on the dashboard or at Alpaca.
    trade_suspended_by_user: bool,
    cash: String,
    buying_power: String,
    portfolio_value: String,
    currency: String,
    status: String,
}

#[derive(Deserialize)]
struct AlpacaPositionResponse {
    symbol: String,
    qty: String,
    avg_entry_price: String,
    market_value: String,
    unrealized_pl: String,
}

// ── Broker implementation ─────────────────────────────────────────────────────

impl<'a> TryFrom<&'a Order> for AlpacaOrderRequest<'a> {
    type Error = BrokerError;

    fn try_from(order: &'a Order) -> Result<Self, Self::Error> {
        if !(1e-9..(1_u64 << f64::MANTISSA_DIGITS) as f64).contains(&order.quantity)
            || order.id.trim().is_empty()
        {
            return Err(BrokerError::Config(
                "invalid order ID or share quantity".into(),
            ));
        }
        if order.quantity.fract() != 0. && order.time_in_force != TimeInForce::Day {
            return Err(BrokerError::Config(
                "fractional share orders require Day".into(),
            ));
        }
        let needs_limit = matches!(order.order_type, OrderType::Limit | OrderType::StopLimit);
        let needs_stop = matches!(order.order_type, OrderType::Stop | OrderType::StopLimit);
        if order.limit_price.is_some() != needs_limit || order.stop_price.is_some() != needs_stop {
            return Err(BrokerError::Config("prices do not match order type".into()));
        }
        let qty = format_qty(order.quantity);
        if parse_f64(&qty)? != order.quantity {
            return Err(BrokerError::Config("inexact broker share quantity".into()));
        }
        Ok(Self {
            symbol: &order.symbol,
            client_order_id: &order.id,
            qty,
            side: order.side.as_str(),
            order_type: order.order_type.as_str(),
            time_in_force: order.time_in_force.as_str(),
            limit_price: order.limit_price.map(format_stock_price).transpose()?,
            stop_price: order.stop_price.map(format_stock_price).transpose()?,
        })
    }
}

impl AlpacaBrokerAdapter {
    /// Check the exact wire representation without a client or a network request.
    pub fn validate_order(order: &Order) -> Result<(), BrokerError> {
        AlpacaOrderRequest::try_from(order).map(|_| ())
    }
}

impl Broker for AlpacaBrokerAdapter {
    fn submit_order(&self, order: &Order) -> Result<String, BrokerError> {
        let req = AlpacaOrderRequest::try_from(order)?;
        debug!(symbol = %order.symbol, qty = %req.qty, side = order.side.as_str(), "submitting order to Alpaca");

        let resp = self.client.post(self.url("/v2/orders")).json(&req).send()?;

        check_status(&resp)?;
        let body: AlpacaOrderResponse = resp.json()?;
        if !valid_broker_id(&body.id) || body.client_order_id != order.id {
            return Err(BrokerError::Config(
                "unmatched broker order confirmation".into(),
            ));
        }
        Ok(body.id)
    }

    fn get_account(&self) -> Result<AccountInfo, BrokerError> {
        let resp = self.client.get(self.url("/v2/account")).send()?;
        check_status(&resp)?;

        let body: AlpacaAccountResponse = resp.json()?;
        if body.trading_blocked || body.account_blocked {
            return Err(BrokerError::Config("broker account is blocked".into()));
        }
        if body.trade_suspended_by_user {
            return Err(BrokerError::Config(
                "trading was stopped by a person".into(),
            ));
        }
        Ok(AccountInfo {
            id: body.id,
            equity: parse_f64(&body.equity)?,
            last_equity: parse_f64(&body.last_equity)?,
            cash: parse_f64(&body.cash)?,
            buying_power: parse_f64(&body.buying_power)?,
            portfolio_value: parse_f64(&body.portfolio_value)?,
            currency: body.currency,
            status: body.status,
        })
    }

    fn get_positions(&self) -> Result<Vec<BrokerPosition>, BrokerError> {
        let resp = self.client.get(self.url("/v2/positions")).send()?;
        check_status(&resp)?;

        let body: Vec<AlpacaPositionResponse> = resp.json()?;
        body.into_iter()
            .map(|p| {
                Ok(BrokerPosition {
                    symbol: p.symbol,
                    qty: parse_f64(&p.qty)?,
                    avg_entry_price: parse_f64(&p.avg_entry_price)?,
                    market_value: parse_f64(&p.market_value)?,
                    unrealized_pl: parse_f64(&p.unrealized_pl)?,
                })
            })
            .collect()
    }

    fn has_open_orders(&self) -> Result<bool, BrokerError> {
        // Presence is enough to block. Avoid accidental omission by a page limit.
        let resp = self
            .client
            .get(self.url("/v2/orders?status=open&limit=1"))
            .send()?;
        check_status(&resp)?;
        let orders: Vec<serde_json::Value> = resp.json()?;
        Ok(!orders.is_empty())
    }

    fn get_order_by_client_id(&self, client_order_id: &str) -> Result<BrokerOrder, BrokerError> {
        let resp = self
            .client
            .get(self.url("/v2/orders:by_client_order_id"))
            .query(&[("client_order_id", client_order_id)])
            .send()?;
        check_status(&resp)?;
        let order: AlpacaOrderDetails = resp.json()?;
        let status = match order.status.as_str() {
            "filled" => OrderStatus::Filled,
            "canceled" => OrderStatus::Cancelled,
            "rejected" => OrderStatus::Rejected,
            "expired" => OrderStatus::Expired,
            "partially_filled" => OrderStatus::PartiallyFilled,
            "new" | "pending_new" | "accepted" => OrderStatus::Accepted,
            // "done_for_day" and "replaced" are not proof that exposure is settled.
            _ => return Err(BrokerError::Config("unresolved broker order status".into())),
        };
        Ok(BrokerOrder {
            id: order.id,
            client_order_id: order.client_order_id,
            symbol: order.symbol,
            side: OrderSide::from_str(&order.side)
                .ok_or_else(|| BrokerError::Config("invalid broker order side".into()))?,
            quantity: parse_f64(&order.qty)?,
            filled_quantity: parse_f64(&order.filled_qty)?,
            avg_fill_price: order
                .filled_avg_price
                .as_deref()
                .map(parse_f64)
                .transpose()?
                .unwrap_or(0.0),
            status,
        })
    }

    fn cancel_order(&self, broker_order_id: &str) -> Result<(), BrokerError> {
        debug!(broker_order_id, "cancelling Alpaca order");
        let resp = self
            .client
            .delete(self.url(&format!("/v2/orders/{broker_order_id}")))
            .send()?;
        check_status(&resp)?;
        Ok(())
    }
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Largest valid USD equity buy limit at or below the reference mark.
/// At and above one dollar the increment is a cent. Below one dollar it
/// is one ten-thousandth of a dollar. Reject marks below the minimum tick
/// or too large to distinguish adjacent ticks in an f64.
pub fn buy_limit_price(reference: f64) -> Result<f64, BrokerError> {
    let scale = if reference >= 1. { 100. } else { 10_000. };
    let tick = 1. / scale;
    if !reference.is_finite() || reference < tick || reference.next_up() - reference >= tick {
        return Err(BrokerError::Config(
            "invalid or unrepresentable stock mark".into(),
        ));
    }
    // Flooring the product directly can turn an exact 1.16 mark into 1.15.
    // Compare the nearest tick in dollars first, then step down in integer
    // ticks if needed. Never add an epsilon that could cross the mark.
    let mut ticks = (reference * scale).round();
    if ticks / scale > reference {
        ticks -= 1.;
    }
    let price = ticks / scale;
    if price <= 0. || price > reference {
        return Err(BrokerError::Config("unrepresentable buy limit".into()));
    }
    Ok(price)
}

/// Serialization must not change a price that the caller already approved.
fn format_stock_price(price: f64) -> Result<String, BrokerError> {
    if buy_limit_price(price)? != price {
        return Err(BrokerError::Config("off-tick stock price".into()));
    }
    Ok(if price >= 1. {
        format!("{price:.2}")
    } else {
        format!("{price:.4}")
    })
}

/// Format a quantity for the Alpaca API.  Whole numbers are sent as integers;
/// fractional quantities keep up to 9 decimal places.
fn format_qty(qty: f64) -> String {
    if qty.fract() == 0.0 {
        format!("{qty:.0}")
    } else {
        format!("{qty:.9}")
    }
}

/// An unavailable broker balance or position must never be treated as zero.
fn parse_f64(s: &str) -> Result<f64, BrokerError> {
    s.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| BrokerError::Config("invalid or unavailable broker decimal".into()))
}

/// Consume the response status, returning `BrokerError::Api` on non-2xx.
fn check_status(resp: &reqwest::blocking::Response) -> Result<(), BrokerError> {
    if resp.status().is_success() {
        return Ok(());
    }
    Err(BrokerError::Api {
        status: resp.status().as_u16(),
        message: resp
            .status()
            .canonical_reason()
            .unwrap_or("unknown")
            .to_string(),
    })
}

// ── Unit tests (mock HTTP) ────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{Order, OrderSide, OrderType};
    use mockito::Server;

    fn make_adapter(server: &mockito::ServerGuard) -> AlpacaBrokerAdapter {
        AlpacaBrokerAdapter {
            client: Client::new(),
            base_url: server.url(),
        }
    }

    // ── submit_order ─────────────────────────────────────────────────────────

    #[test]
    fn test_submit_order_returns_broker_id() {
        let mut server = Server::new();
        let mut order = Order::new("AAPL", OrderSide::Buy, 10.0, OrderType::Market);
        order.id = "intent-001".into();
        let mock = server
            .mock("POST", "/v2/orders")
            .match_body(mockito::Matcher::Json(serde_json::json!({
                "symbol": "AAPL",
                "client_order_id": "intent-001",
                "qty":"10",
                "side":"buy",
                "type":"market",
                "time_in_force":"day"
            })))
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(r#"{"id":"alpaca-order-abc123","client_order_id":"intent-001","status":"pending_new"}"#)
            .create();

        let adapter = make_adapter(&server);
        let broker_id = adapter.submit_order(&order).unwrap();
        assert_eq!(broker_id, "alpaca-order-abc123");
        mock.assert();
    }

    #[test]
    fn buy_limits_preserve_exact_ticks_and_never_cross_the_mark() {
        for (mark, expected) in [
            (1.16, 1.16),
            (1.16999, 1.16),
            (1.16_f64.next_down(), 1.15),
            (1.16_f64.next_up(), 1.16),
            (1.0, 1.0),
            (1.0_f64.next_down(), 0.9999),
            (0.12349999, 0.1234),
            (0.00019999, 0.0001),
            (0.0001, 0.0001),
        ] {
            assert_eq!(crate::buy_limit_price(mark).unwrap(), expected);
        }
        for invalid in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
            0.,
            -1.,
            0.0001_f64.next_down(),
        ] {
            assert!(crate::buy_limit_price(invalid).is_err());
        }

        // Cover every sub-dollar tick plus cent increments through $1,000,
        // including the immediate representable values on either side.
        for (scale, range) in [(10_000., 2..10_000), (100., 101..100_001)] {
            for n in range {
                let tick = f64::from(n) / scale;
                let previous = f64::from(n - 1) / scale;
                assert_eq!(buy_limit_price(tick).unwrap(), tick);
                assert_eq!(buy_limit_price(tick.next_down()).unwrap(), previous);
                assert_eq!(buy_limit_price(tick.next_up()).unwrap(), tick);
            }
        }
    }

    #[test]
    fn fractional_day_buy_sends_the_exact_approved_decimal_limit() {
        let mut server = Server::new();
        let adapter = make_adapter(&server);
        for (mark, expected) in [
            (1.16, "1.16"),
            (1.0099, "1.00"),
            (0.15999, "0.1599"),
            (0.7, "0.7000"),
            (0.0001, "0.0001"),
        ] {
            let mut order = Order::new("AAA", OrderSide::Buy, 1.123456789, OrderType::Limit);
            order.limit_price = Some(crate::buy_limit_price(mark).unwrap());
            let mock = server
                .mock("POST", "/v2/orders")
                .match_body(mockito::Matcher::Json(serde_json::json!({
                    "symbol": "AAA", "client_order_id": order.id, "side": "buy",
                    "qty": "1.123456789", "time_in_force": "day",
                    "type": "limit", "limit_price": expected,
                })))
                .with_status(200)
                .with_body(serde_json::json!({"id":"ack","client_order_id":order.id}).to_string())
                .create();
            assert_eq!(adapter.submit_order(&order).unwrap(), "ack");
            assert!(expected.parse::<f64>().unwrap() <= mark);
            mock.assert();
        }
    }

    #[test]
    fn whole_share_stop_limit_preserves_both_sub_dollar_prices() {
        let mut server = Server::new();
        let adapter = make_adapter(&server);
        let mut order = Order::new("AAA", OrderSide::Sell, 2., OrderType::StopLimit);
        order.time_in_force = TimeInForce::Gtc;
        order.stop_price = Some(0.1255);
        order.limit_price = Some(0.125);
        let mock = server
            .mock("POST", "/v2/orders")
            .match_body(mockito::Matcher::Json(serde_json::json!({
                "symbol": "AAA", "client_order_id": order.id, "side": "sell", "qty": "2",
                "type": "stop_limit", "time_in_force": "gtc",
                "limit_price": "0.1250", "stop_price": "0.1255",
            })))
            .with_status(200)
            .with_body(serde_json::json!({"id":"ack","client_order_id":order.id}).to_string())
            .create();
        assert_eq!(adapter.submit_order(&order).unwrap(), "ack");
        mock.assert();
    }

    #[test]
    fn malformed_limit_or_stop_and_incompatible_fractional_orders_never_post() {
        let mut server = Server::new();
        let post = server.mock("POST", "/v2/orders").expect(0).create();
        let adapter = make_adapter(&server);
        let reject = |order: &Order| {
            assert!(matches!(
                adapter.submit_order(order),
                Err(BrokerError::Config(_))
            ))
        };
        let mut order = Order::new("AAA", OrderSide::Buy, 0.25, OrderType::Limit);
        reject(&order);
        for value in [
            f64::NAN,
            f64::INFINITY,
            0.,
            -1.,
            0.00001,
            0.12345,
            1.001,
            1.16_f64.next_down(),
        ] {
            order.limit_price = Some(value);
            reject(&order);
        }
        order.limit_price = Some(1.16);
        for tif in [TimeInForce::Gtc, TimeInForce::Ioc, TimeInForce::Fok] {
            order.time_in_force = tif;
            reject(&order);
        }
        order.time_in_force = TimeInForce::Day;
        order.order_type = OrderType::Market;
        reject(&order);
        order.order_type = OrderType::StopLimit;
        reject(&order);
        order.stop_price = Some(0.98765);
        reject(&order);
        order.order_type = OrderType::Limit;
        order.stop_price = Some(1.15);
        reject(&order);
        order.stop_price = None;
        order.quantity = 2_f64.powi(64);
        reject(&order);
        post.assert();
    }

    #[test]
    fn inexact_share_precision_is_rejected_before_post() {
        let mut server = Server::new();
        let post = server.mock("POST", "/v2/orders").expect(0).create();
        let adapter = make_adapter(&server);
        for qty in [f64::NAN, f64::INFINITY, 0., -1., 1e-10, 0.1000000001] {
            let order = Order::new("ABC", OrderSide::Buy, qty, OrderType::Market);
            assert!(matches!(
                adapter.submit_order(&order),
                Err(BrokerError::Config(_))
            ));
        }
        post.assert();
    }

    #[test]
    fn test_submit_order_api_error_propagates() {
        let mut server = Server::new();
        let _m = server
            .mock("POST", "/v2/orders")
            .with_status(422)
            .with_header("content-type", "application/json")
            .with_body(r#"{"code":40010001,"message":"qty is required"}"#)
            .create();

        let adapter = make_adapter(&server);
        let order = Order::new("AAPL", OrderSide::Buy, 10.0, OrderType::Market);
        let err = adapter.submit_order(&order).unwrap_err();
        assert!(matches!(err, BrokerError::Api { status: 422, .. }));
    }

    // ── get_account ──────────────────────────────────────────────────────────

    #[test]
    fn test_get_account_parses_fields() {
        let mut server = Server::new();
        let _m = server
            .mock("GET", "/v2/account")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(
                r#"{
                    "id": "acct-001",
                    "equity": "125000.50",
                    "last_equity": "123000.00",
                    "account_blocked": false,
                    "trading_blocked": false,
                    "trade_suspended_by_user": false,
                    "cash": "50000.00",
                    "buying_power": "200000.00",
                    "portfolio_value": "125000.50",
                    "currency": "USD",
                    "status": "ACTIVE"
                }"#,
            )
            .create();

        let adapter = make_adapter(&server);
        let info = adapter.get_account().unwrap();
        assert_eq!(info.id, "acct-001");
        assert!((info.equity - 125_000.50).abs() < 1e-6);
        assert!((info.cash - 50_000.0).abs() < 1e-6);
        assert_eq!(info.currency, "USD");
        assert_eq!(info.status, "ACTIVE");
    }

    // ── get_positions ────────────────────────────────────────────────────────

    #[test]
    fn test_get_positions_returns_all_positions() {
        let mut server = Server::new();
        let _m = server
            .mock("GET", "/v2/positions")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(
                r#"[
                    {
                        "symbol": "AAPL",
                        "qty": "10",
                        "avg_entry_price": "150.00",
                        "market_value": "1600.00",
                        "unrealized_pl": "100.00"
                    },
                    {
                        "symbol": "TSLA",
                        "qty": "5",
                        "avg_entry_price": "700.00",
                        "market_value": "3600.00",
                        "unrealized_pl": "100.00"
                    }
                ]"#,
            )
            .create();

        let adapter = make_adapter(&server);
        let positions = adapter.get_positions().unwrap();
        assert_eq!(positions.len(), 2);
        assert_eq!(positions[0].symbol, "AAPL");
        assert!((positions[0].qty - 10.0).abs() < 1e-9);
        assert!((positions[0].avg_entry_price - 150.0).abs() < 1e-6);
        assert_eq!(positions[1].symbol, "TSLA");
    }

    // ── cancel_order ─────────────────────────────────────────────────────────

    #[test]
    fn test_cancel_order_success() {
        let mut server = Server::new();
        let _m = server
            .mock("DELETE", "/v2/orders/broker-order-xyz")
            .with_status(204)
            .create();

        let adapter = make_adapter(&server);
        adapter.cancel_order("broker-order-xyz").unwrap();
    }

    // ── format_qty helper ────────────────────────────────────────────────────

    #[test]
    fn test_format_qty_whole_number() {
        assert_eq!(format_qty(10.0), "10");
        assert_eq!(format_qty(1.0), "1");
    }

    #[test]
    fn test_format_qty_fractional() {
        assert_eq!(format_qty(1.5), "1.500000000");
    }

    #[test]
    fn partial_execution_on_a_cancelled_order_survives_lookup_after_lost_ack() {
        let mut server = Server::new();
        let mock = server
            .mock("GET", "/v2/orders:by_client_order_id")
            .match_query(mockito::Matcher::UrlEncoded(
                "client_order_id".into(),
                "intent-1".into(),
            ))
            .with_status(200)
            .with_body(
                r#"{"id":"one","client_order_id":"intent-1","symbol":"AAPL","side":"buy",
                "qty":"2.125","filled_qty":"1.125","filled_avg_price":"160","status":"canceled"}"#,
            )
            .create();
        let adapter = make_adapter(&server);
        let order = adapter.get_order_by_client_id("intent-1").unwrap();
        assert_eq!(order.status, OrderStatus::Cancelled);
        assert_eq!(order.filled_quantity, 1.125);
        assert_eq!(order.quantity, 2.125);
        mock.assert();
    }

    #[test]
    fn any_open_order_blocks_rebalancing() {
        let mut server = Server::new();
        let mock = server
            .mock("GET", "/v2/orders?status=open&limit=1")
            .with_status(200)
            .with_body(r#"[{"symbol":"OTHER"}]"#)
            .create();
        assert!(make_adapter(&server).has_open_orders().unwrap());
        mock.assert();
    }

    #[test]
    fn invalid_quantities_are_never_posted() {
        let mut server = Server::new();
        let mock = server.mock("POST", "/v2/orders").expect(0).create();
        let adapter = make_adapter(&server);
        for q in [f64::NAN, f64::INFINITY, -1., 0., 1e-10] {
            let order = Order::new("AAPL", OrderSide::Buy, q, OrderType::Market);
            assert!(adapter.submit_order(&order).is_err());
        }
        mock.assert();
    }

    #[test]
    fn bad_broker_balances_never_become_zero() {
        for raw in ["", "NaN", "-inf", "garbage"] {
            assert!(parse_f64(raw).is_err());
        }
        for (blocked, stopped, equity) in [
            (true, false, "12500"),
            (false, true, "12500"),
            (false, false, ""),
        ] {
            let mut server = Server::new();
            let mock = server
                .mock("GET", "/v2/account")
                .with_status(200)
                .with_body(
                    serde_json::json!({
                        "id":"account","account_blocked":false,"trading_blocked":blocked,
                        "trade_suspended_by_user":stopped,
                        "equity":equity,"last_equity":"12500","portfolio_value":"12500",
                        "buying_power":"12400","cash":"12400","currency":"USD","status":"ACTIVE"
                    })
                    .to_string(),
                )
                .create();
            assert!(make_adapter(&server).get_account().is_err());
            mock.assert();
        }
    }
}
