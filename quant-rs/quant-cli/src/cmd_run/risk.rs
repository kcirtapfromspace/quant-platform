//! Assess equity before orders and at local settlement. A halt must survive a restart.

use anyhow::{ensure, Context, Result};
use chrono::{NaiveDate, Utc};
use quant_oms::SqliteStateStore;
use quant_risk::{updated_peak, DrawdownCircuitBreaker, TradingHalt};

#[derive(Clone, Copy)]
pub(super) struct RiskLimits {
    pub max_drawdown: f64,
    pub daily_halt: f64,
}

pub(super) struct Assessment {
    pub entries: Vec<(&'static str, String)>,
    pub nav: f64,
    halt: TradingHalt,
    daily: f64,
    dd: f64,
}

impl RiskLimits {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.max_drawdown > 0.0 && self.max_drawdown < 1.0,
            "drawdown threshold must be in (0,1)"
        );
        ensure!(
            self.daily_halt > -1.0 && self.daily_halt < 0.0,
            "daily P&L halt must be in (-1,0)"
        );
        Ok(())
    }

    /// Use the broker's prior closing equity when available, otherwise the last
    /// marked local book. No failure path substitutes starting cash for a loss.
    pub fn check(
        self,
        store: &SqliteStateStore,
        session: NaiveDate,
        starting_cash: f64,
        nav: f64,
        prior_close: Option<f64>,
    ) -> Result<f64> {
        let assessment = self.assess(store, session, starting_cash, nav, prior_close)?;
        store.save_metadata_batch(&assessment.entries)?;
        assessment.approve()
    }

    /// A settled book and its halt must commit together, even on a loss.
    /// Separate computing the decision from persisting or acting on it.
    pub fn assess(
        self,
        store: &SqliteStateStore,
        session: NaiveDate,
        starting_cash: f64,
        nav: f64,
        prior_close: Option<f64>,
    ) -> Result<Assessment> {
        self.validate()?;
        ensure!(
            starting_cash.is_finite() && starting_cash > 0.0,
            "invalid starting cash"
        );
        ensure!(nav.is_finite() && nav > 0.0, "invalid current NAV");
        let values = store.load_risk_metadata()?;
        // For a new broker book the configured allocation is a spending cap.
        // Prior close is the first observed baseline, even on a smaller account.
        let mut initial_nav = prior_close.unwrap_or(starting_cash);
        let mut peak = initial_nav;
        let mut day_start = initial_nav;
        let mut worst = 0.0_f64;
        let mut prior_halt = TradingHalt::Clear;
        let mut same_session = false;
        if !values.is_empty() {
            let read = |key: &str| {
                values
                    .get(key)
                    .with_context(|| format!("missing {key} in OMS"))
            };
            let number = |key: &str| -> Result<f64> {
                let value: f64 = read(key)?.parse()?;
                ensure!(value.is_finite(), "invalid {key} in OMS");
                Ok(value)
            };
            let previous_session: NaiveDate = read("risk_session")?.parse()?;
            let timestamp = chrono::DateTime::parse_from_rfc3339(read("risk_updated_at")?)?;
            ensure!(
                timestamp <= Utc::now() + chrono::Duration::minutes(5),
                "risk timestamp in the future"
            );
            let previous_limits = Self {
                max_drawdown: number("risk_max_drawdown_limit")?,
                daily_halt: number("risk_daily_halt_limit")?,
            };
            previous_limits.validate()?;
            ensure!(
                previous_session <= session,
                "OMS risk session is in the future"
            );
            initial_nav = number("risk_initial_nav")?;
            peak = number("risk_peak_nav")?;
            worst = number("risk_max_drawdown")?;
            let last = number("risk_last_nav")?;
            let prior_day_start = number("risk_day_start_nav")?;
            ensure!(
                initial_nav > 0.
                    && peak >= last.max(prior_day_start).max(initial_nav)
                    && last > 0.0
                    && prior_day_start > 0.0
                    && (0.0..=1.0).contains(&worst)
                    && worst >= (peak - last) / peak,
                "invalid persisted NAV or drawdown"
            );
            same_session = previous_session == session;
            if same_session {
                day_start = prior_day_start;
            } else if prior_close.is_none() {
                day_start = last;
            }
            prior_halt = TradingHalt::from_record(read("risk_halted")?)
                .context("unknown risk halt state")?;
            // A missing latch in an inconsistent record must never clear a stop.
            ensure!(
                prior_halt.next(
                    true,
                    (peak - last) / peak,
                    (last - prior_day_start) / prior_day_start,
                    previous_limits.max_drawdown,
                    previous_limits.daily_halt,
                ) == Some(prior_halt),
                "inconsistent persisted risk state"
            );
        } else {
            ensure!(
                store.load_metadata("execution_session")?.is_none(),
                "risk history missing from initialized OMS"
            );
        }
        ensure!(
            day_start.is_finite() && day_start > 0.0,
            "invalid day-start NAV"
        );
        peak = updated_peak(peak, nav, day_start).context("invalid high-water mark")?;
        let cb = DrawdownCircuitBreaker::new(self.max_drawdown);
        let dd = cb.checked_drawdown(peak, nav).context("invalid drawdown")?;
        let daily = (nav - day_start) / day_start;
        let halt = prior_halt
            .next(same_session, dd, daily, self.max_drawdown, self.daily_halt)
            .context("invalid risk measurements")?;
        let entries = vec![
            ("risk_session", session.to_string()),
            ("risk_initial_nav", initial_nav.to_string()),
            ("risk_peak_nav", peak.to_string()),
            ("risk_capital_budget", starting_cash.min(nav).to_string()),
            ("risk_day_start_nav", day_start.to_string()),
            ("risk_last_nav", nav.to_string()),
            ("risk_max_drawdown", worst.max(dd).to_string()),
            ("risk_halted", halt.as_str().into()),
            ("risk_max_drawdown_limit", self.max_drawdown.to_string()),
            ("risk_daily_halt_limit", self.daily_halt.to_string()),
            ("risk_updated_at", Utc::now().to_rfc3339()),
        ];
        Ok(Assessment {
            entries,
            nav,
            halt,
            daily,
            dd,
        })
    }
}

impl Assessment {
    pub fn approve(&self) -> Result<f64> {
        let Self {
            halt, daily, dd, ..
        } = *self;
        ensure!(
            halt != TradingHalt::Drawdown,
            "CIRCUIT BREAKER TRIPPED: {:.2}% drawdown from peak. Manual reset required.",
            dd * 100.0
        );
        ensure!(
            halt != TradingHalt::Daily,
            "DAILY P&L HALT: {:.2}% since day start. Halted for this session.",
            daily * 100.0
        );
        Ok(daily)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: RiskLimits = RiskLimits {
        max_drawdown: 0.08,
        daily_halt: -0.03,
    };

    #[test]
    fn paper_cap_is_not_a_historical_portfolio_high() {
        let store = SqliteStateStore::new(":memory:").unwrap();
        let day: NaiveDate = "2026-03-30".parse().unwrap();
        assert_eq!(
            LIMITS
                .check(&store, day, 100_000., 50_000., Some(50_000.))
                .unwrap(),
            0.
        );
        let meta = store.load_risk_metadata().unwrap();
        assert_eq!(meta["risk_peak_nav"], "50000");
        assert_eq!(meta["risk_initial_nav"], "50000");
        assert_eq!(meta["risk_halted"], "none");
        assert!(LIMITS
            .check(
                &store,
                day.succ_opt().unwrap(),
                100_000.,
                46_000.,
                Some(50_000.)
            )
            .is_err());
        assert_eq!(
            store.load_risk_metadata().unwrap()["risk_halted"],
            "drawdown"
        );
    }

    #[test]
    fn restart_retains_peak_even_when_nav_exceeds_initial_cash() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let day: NaiveDate = "2026-03-30".parse().unwrap();
        let store = SqliteStateStore::new(tmp.path()).unwrap();
        LIMITS.check(&store, day, 100., 125., None).unwrap();
        drop(store);
        let store = SqliteStateStore::new(tmp.path()).unwrap();
        let next = day.succ_opt().unwrap();
        assert!(LIMITS.check(&store, next, 100., 115., None).is_err());
        assert!(LIMITS.check(&store, next, 100., 130., None).is_err());
        let snapshot = SqliteStateStore::open_read_only(tmp.path())
            .unwrap()
            .load_risk_metadata()
            .unwrap();
        assert_eq!(snapshot["risk_halted"], "drawdown");
        assert_eq!(snapshot["risk_max_drawdown"], "0.08");
        assert_eq!(snapshot["risk_day_start_nav"], "125");
        assert_eq!(snapshot["risk_max_drawdown_limit"], "0.08");
        assert_eq!(snapshot["risk_daily_halt_limit"], "-0.03");
    }

    #[test]
    fn daily_halt_uses_prior_close_and_survives_recovery_until_next_session() {
        let store = SqliteStateStore::new(":memory:").unwrap();
        let day: NaiveDate = "2026-03-30".parse().unwrap();
        assert!(LIMITS.check(&store, day, 90., 97., Some(100.)).is_err());
        assert!(LIMITS.check(&store, day, 90., 98., Some(98.)).is_err());
        assert_eq!(store.load_risk_metadata().unwrap()["risk_halted"], "daily");
        assert_eq!(
            LIMITS
                .check(&store, day.succ_opt().unwrap(), 90., 98., None)
                .unwrap(),
            0.
        );
        assert_eq!(store.load_risk_metadata().unwrap()["risk_halted"], "none");
    }

    #[test]
    fn missing_equity_and_corrupt_state_never_reset_the_peak() {
        let store = SqliteStateStore::new(":memory:").unwrap();
        let day: NaiveDate = "2026-03-30".parse().unwrap();
        for invalid in [0., -1., f64::INFINITY, f64::NAN] {
            assert!(LIMITS.check(&store, day, 100., invalid, None).is_err());
        }
        store.save_metadata("risk_peak_nav", "NaN").unwrap();
        assert!(LIMITS.check(&store, day, 100., 100., None).is_err());
        assert_eq!(store.load_risk_metadata().unwrap()["risk_peak_nav"], "NaN");
    }
}

#[cfg(test)]
#[test]
fn corrupted_latch_cannot_restore_trading_after_loss() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let store = SqliteStateStore::new(tmp.path()).unwrap();
    let day: NaiveDate = "2025-07-01".parse().unwrap();
    let limits = RiskLimits {
        max_drawdown: 0.1,
        daily_halt: -0.05,
    };
    assert!(limits.check(&store, day, 100., 80., None).is_err());
    store.save_metadata("risk_halted", "none").unwrap();
    let err = limits
        .check(&store, day.succ_opt().unwrap(), 100., 110., None)
        .unwrap_err();
    assert!(err.to_string().contains("inconsistent persisted risk"));
}
