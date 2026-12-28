use axum::{extract::State, Json};
use chrono::{DateTime, NaiveDate, Utc};
use quant_risk::{ExposureLimits, TradingHalt};
use serde::Serialize;
use std::{collections::HashMap, sync::Arc};

use super::portfolio::{load_book, Book};
use crate::{error::ApiResult, AppState};

#[derive(Serialize)]
pub struct RiskMetrics {
    pub gross_exposure: f64,
    pub net_exposure: f64,
    pub gross_exposure_pct: Option<f64>,
    pub net_exposure_pct: Option<f64>,
    pub unrealized_pnl: f64,
    pub n_long: usize,
    pub n_short: usize,
    pub portfolio_value: Option<f64>,
    pub rolling_vol_30d: Option<f64>,
    pub max_drawdown: Option<f64>,
    pub as_of_utc: Option<String>,
    pub market_session: Option<NaiveDate>,
    pub data_status: &'static str,
}

pub async fn get_risk(State(state): State<Arc<AppState>>) -> ApiResult<Json<RiskMetrics>> {
    let (book, prom) = tokio::task::spawn_blocking(move || {
        (
            load_book(state.oms_db_path.as_deref()),
            std::fs::read_to_string(&state.metrics_file).unwrap_or_default(),
        )
    })
    .await?;
    let book = book?;
    let summary = snapshot(Some(&book), &prom, Utc::now());
    let gross_exposure = book
        .positions
        .iter()
        .map(|p| p.market_value().abs())
        .sum::<f64>();
    let net_exposure = book.positions.iter().map(|p| p.market_value()).sum::<f64>();
    let denominator = book.nav.filter(|v| *v > 0.0);
    Ok(Json(RiskMetrics {
        gross_exposure,
        net_exposure,
        gross_exposure_pct: denominator.map(|v| gross_exposure / v),
        net_exposure_pct: denominator.map(|v| net_exposure / v),
        unrealized_pnl: book.positions.iter().map(|p| p.unrealized_pnl()).sum(),
        n_long: book.positions.iter().filter(|p| p.quantity > 0.0).count(),
        n_short: book.positions.iter().filter(|p| p.quantity < 0.0).count(),
        portfolio_value: book.nav,
        rolling_vol_30d: gauge(&prom, "quant_rolling_vol_30d").filter(|v| *v >= 0.0),
        max_drawdown: summary.max_drawdown,
        as_of_utc: summary.as_of_utc,
        market_session: summary.market_session,
        data_status: summary.data_status,
    }))
}

/// Optional measurements distinguish missing observations from a measured zero.
/// circuitBreakerArmed preserves the existing UI meaning of a latched halt.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RiskSnapshotView {
    pub var95: Option<f64>,
    pub var99: Option<f64>,
    pub drawdown: Option<f64>,
    pub max_drawdown: Option<f64>,
    pub circuit_breaker_armed: Option<bool>,
    pub halt_reason: Option<String>,
    pub drawdown_limit: Option<f64>,
    pub daily_halt_limit: Option<f64>,
    pub daily_return: Option<f64>,
    pub cash_weight: Option<f64>,
    pub position_limit_utilization: Vec<PositionLimitEntry>,
    pub as_of_utc: Option<String>,
    pub market_session: Option<NaiveDate>,
    pub data_status: &'static str,
    pub source: &'static str,
    /// The first day that the daily program was there to trade, and the account's value then.
    pub since: Option<NaiveDate>,
    pub start_value: Option<f64>,
    /// The account's value when the program last looked.
    pub last_value: Option<f64>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PositionLimitEntry {
    pub symbol: String,
    pub utilization: f64,
}

pub async fn get_risk_snapshot(
    State(state): State<Arc<AppState>>,
) -> ApiResult<Json<RiskSnapshotView>> {
    let view = tokio::task::spawn_blocking(move || {
        let ledger = state.oms_db_path.as_deref();
        let book = load_book(ledger);
        let prom = std::fs::read_to_string(&state.metrics_file).unwrap_or_default();
        let mut view = snapshot(book.as_ref().ok(), &prom, Utc::now());
        // Not the same as a program that never started: it can have halted.
        if book.is_err() && ledger.is_some_and(|path| std::path::Path::new(path).exists()) {
            view.source = "unreadable";
        }
        view
    })
    .await?;
    Ok(Json(view))
}

fn number(map: &HashMap<String, String>, name: &str) -> Option<f64> {
    map.get(name)?.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Only accept a single exact, unlabeled gauge. Timestamp is optional.
fn gauge(text: &str, name: &str) -> Option<f64> {
    let mut rows = text
        .lines()
        .map(str::split_whitespace)
        .filter(|r| r.clone().next() == Some(name));
    let mut row = rows.next()?;
    if rows.next().is_some() {
        return None;
    }
    let value: f64 = row.nth(1)?.parse().ok()?;
    if let Some(timestamp) = row.next() {
        timestamp.parse::<i64>().ok()?;
    }
    (value.is_finite() && row.next().is_none()).then_some(value)
}

fn snapshot(book: Option<&Book>, prom: &str, now: DateTime<Utc>) -> RiskSnapshotView {
    let empty = HashMap::new();
    let meta = book.map(|b| &b.risk).unwrap_or(&empty);
    let recorded = !meta.is_empty();
    let peak = number(meta, "risk_peak_nav").filter(|v| *v > 0.0);
    let last = number(meta, "risk_last_nav").filter(|v| *v >= 0.0);
    let day_start = number(meta, "risk_day_start_nav").filter(|v| *v > 0.0);
    let drawdown = if recorded {
        peak.zip(last)
            .filter(|(h, v)| v <= h)
            .map(|(h, v)| (h - v) / h)
    } else {
        gauge(prom, "quant_paper_drawdown_current")
            .or_else(|| gauge(prom, "quant_current_drawdown"))
            .map(f64::abs)
            .filter(|v| *v <= 1.0)
    };
    let max_drawdown = if recorded {
        number(meta, "risk_max_drawdown")
    } else {
        gauge(prom, "quant_max_drawdown").map(f64::abs)
    }
    .filter(|v| (0.0..=1.0).contains(v) && *v + 1e-10 >= drawdown.unwrap_or(0.0));
    let daily_return = day_start
        .zip(last)
        .map(|(s, v)| (v - s) / s)
        .filter(|v| v.is_finite());
    let market_session = meta
        .get("risk_session")
        .and_then(|s| s.parse::<NaiveDate>().ok());
    let budget =
        number(meta, "risk_capital_budget").filter(|v| *v > 0. && last.is_some_and(|n| *v <= n));
    let drawdown_limit = number(meta, "risk_max_drawdown_limit").filter(|v| *v > 0.0 && *v < 1.0);
    let daily_halt_limit = number(meta, "risk_daily_halt_limit").filter(|v| *v < 0.0 && *v > -1.0);
    let halt = meta.get("risk_halted").map(String::as_str);
    let timestamp = meta
        .get("risk_updated_at")
        .and_then(|t| DateTime::parse_from_rfc3339(t).ok())
        .map(|t| t.with_timezone(&Utc));
    let nav = book.and_then(|b| b.nav).filter(|v| *v > 0.0);
    let coherent = nav
        .zip(last)
        .is_some_and(|(n, v)| (n - v).abs() <= 0.01_f64.max(n * 1e-8));
    let consistent_halt = match (
        halt.and_then(TradingHalt::from_record),
        drawdown,
        daily_return,
        drawdown_limit,
        daily_halt_limit,
    ) {
        (Some(latch), Some(dd), Some(day), Some(max_dd), Some(limit)) => {
            Some(latch.next(true, dd, day, max_dd, limit) == Some(latch))
        }
        _ => None,
    };
    let observed = max_drawdown.is_some()
        && consistent_halt == Some(true)
        && coherent
        && market_session.is_some()
        && budget.is_some();
    let inconsistent = consistent_halt == Some(false)
        || peak.zip(day_start).is_some_and(|(h, d)| h < d)
        || market_session.is_some_and(|d| d > now.date_naive());
    let old_session = market_session.is_some_and(|d| (now.date_naive() - d).num_days() > 1);
    let data_status = match timestamp {
        Some(t) if t > now + chrono::Duration::minutes(5) => "invalid",
        Some(t) if old_session || now - t > chrono::Duration::hours(36) => "stale",
        Some(_) if inconsistent => "invalid",
        Some(_) if observed => "available",
        _ if recorded || drawdown.is_some() || max_drawdown.is_some() => "partial",
        _ => "unavailable",
    };
    let circuit_breaker_armed = match halt {
        Some("drawdown" | "daily") => Some(true),
        Some("none") if data_status == "available" => Some(false),
        _ => None,
    };
    let mut utilization = Vec::new();
    if let (Some(b), Some(capital)) = (book, budget.filter(|_| coherent)) {
        let limit = ExposureLimits::default().max_position_fraction;
        for p in &b.positions {
            utilization.push(PositionLimitEntry {
                symbol: p.symbol.clone(),
                utilization: p.market_value().abs() / (capital * limit),
            });
        }
    }
    RiskSnapshotView {
        var95: gauge(prom, "quant_var_95").filter(|v| *v >= 0.0),
        var99: gauge(prom, "quant_var_99").filter(|v| *v >= 0.0),
        drawdown,
        max_drawdown,
        daily_return,
        circuit_breaker_armed,
        drawdown_limit,
        daily_halt_limit,
        halt_reason: halt
            .filter(|s| matches!(*s, "drawdown" | "daily"))
            .map(str::to_owned),
        cash_weight: nav.zip(book.and_then(|b| b.cash)).map(|(n, c)| c / n),
        position_limit_utilization: utilization,
        as_of_utc: timestamp.map(|t| t.to_rfc3339()),
        market_session,
        data_status,
        source: if recorded {
            "oms"
        } else if prom.is_empty() {
            "unavailable"
        } else {
            "metrics"
        },
        since: book.and_then(|b| b.since),
        start_value: number(meta, "risk_initial_nav").filter(|v| *v > 0.0),
        last_value: last,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_or_ambiguous_gauges_are_unknown_and_zero_is_a_measurement() {
        for bad in [
            "",
            "m_bad 1",
            "m{tag=\"x\"} 1",
            "m NaN",
            "m inf",
            "m 1\nm 2",
            "m 1 extra",
        ] {
            assert_eq!(gauge(bad, "m"), None);
        }
        assert_eq!(gauge("# HELP m\nm_total 5\nm 0 12345", "m"), Some(0.0));
        let view = snapshot(None, "quant_max_drawdown 0.2", Utc::now());
        assert_eq!(view.max_drawdown, Some(0.2));
        assert_eq!(view.drawdown, None);
        assert_eq!(view.circuit_breaker_armed, None);
        assert_eq!(view.var95, None);
    }
}
