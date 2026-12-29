//! What a person can do with the paper account at Alpaca: close a position, cancel an order, and
//! stop all trading.
//!
//! Stopping is a setting of the account at Alpaca, not a note in this server. So it also holds for
//! every other program with a key for the account, and when this server is gone. Nothing here lifts
//! it by itself, not even to close a position.

use std::{
    future::Future,
    sync::{Arc, OnceLock},
    time::Duration,
};

use tokio::{sync::Mutex, time::sleep};
use tracing::info;

use crate::{
    alpaca::Alpaca,
    error::{ApiError, ApiResult},
    live::{self, AccountView},
    AppState,
};

/// Alpaca takes a moment to cancel an order. This is how often, and how long apart, to look.
const LOOKS: usize = 10;
const LOOK_PAUSE: Duration = Duration::from_millis(500);

#[derive(Default)]
pub struct Controls {
    alpaca: OnceLock<Alpaca>,
    /// One change at a time: each looks at the account before it changes it.
    turn: Mutex<()>,
}

impl Controls {
    pub fn connect(&self, alpaca: Alpaca) {
        let _ = self.alpaca.set(alpaca);
    }

    /// For questions about prices, which change nothing.
    pub fn alpaca(&self) -> Option<&Alpaca> {
        self.alpaca.get()
    }
}

/// Runs a change to its end, also when the browser that asked for it is gone, and returns the
/// account after it.
async fn run<F>(
    state: &Arc<AppState>,
    change: impl FnOnce(Alpaca) -> F + Send + 'static,
) -> ApiResult<AccountView>
where
    F: Future<Output = ApiResult<()>> + Send,
{
    let state = state.clone();
    let task = tokio::spawn(async move {
        let alpaca = state.controls.alpaca.get().cloned();
        let alpaca =
            alpaca.ok_or_else(|| ApiError::NotFound("No trading account is connected.".into()))?;
        let _turn = state.controls.turn.lock().await;
        let result = change(alpaca.clone()).await;
        // The dashboards should also see what a failed change has done.
        let refreshed = live::refresh_account(&state, &alpaca).await;
        result?;
        refreshed.map_err(|problem| {
            ApiError::Unavailable(format!(
                "It is done, but the account could not be read again: {problem}."
            ))
        })?;
        Ok(state.live.account())
    });
    task.await?
}

/// Sells a whole position at the market price, or buys it back if it is short. While the market is
/// closed, the order waits until it opens.
pub async fn close(state: &Arc<AppState>, symbol: String) -> ApiResult<AccountView> {
    run(state, |alpaca| async move {
        let positions = alpaca.positions().await.map_err(unanswered)?;
        let position = positions.iter().find(|position| position.symbol == symbol);
        let position = position.ok_or_else(|| {
            ApiError::NotFound(format!("There is no open position in {symbol} any more."))
        })?;
        let open = alpaca
            .open_orders(Some(&symbol))
            .await
            .map_err(unanswered)?;
        if open.iter().any(|order| order.closes(position)) {
            return Err(ApiError::Refused(format!(
                "An order that closes {symbol} is already waiting."
            )));
        }
        // Another order can hold shares back, and could open the position again later.
        cancel_all(&alpaca, Some(&symbol)).await?;
        alpaca.close(&symbol).await?;
        info!("a person closed the position in {symbol}");
        Ok(())
    })
    .await
}

pub async fn cancel(state: &Arc<AppState>, order: String) -> ApiResult<AccountView> {
    run(state, |alpaca| async move {
        let open = alpaca.open_orders(None).await.map_err(unanswered)?;
        // Also keeps anything that is not an order's id out of the address that Alpaca gets.
        if !open.iter().any(|known| known.id == order) {
            return Err(ApiError::NotFound(
                "This order is not open any more.".into(),
            ));
        }
        alpaca.cancel(&order).await?;
        info!("a person cancelled order {order}");
        Ok(())
    })
    .await
}

/// Blocks new orders first, so that none can come in while the open ones are cancelled.
pub async fn stop(state: &Arc<AppState>) -> ApiResult<AccountView> {
    run(state, |alpaca| async move {
        alpaca.suspend(true).await?;
        info!("a person stopped trading");
        cancel_all(&alpaca, None).await.map_err(|problem| {
            let reason = problem.reason();
            ApiError::Unavailable(format!(
                "New orders are blocked, but not every open order is cancelled. {reason}"
            ))
        })
    })
    .await
}

pub async fn resume(state: &Arc<AppState>) -> ApiResult<AccountView> {
    run(state, |alpaca| async move {
        alpaca.suspend(false).await?;
        info!("a person allowed trading again");
        Ok(())
    })
    .await
}

/// Cancels the open orders of one stock or of all, and waits until Alpaca has done it.
async fn cancel_all(alpaca: &Alpaca, symbol: Option<&str>) -> ApiResult<()> {
    let mut refused = None;
    for _ in 0..LOOKS {
        let open = alpaca.open_orders(symbol).await.map_err(unanswered)?;
        if open.is_empty() {
            return Ok(());
        }
        refused = None;
        for order in open.iter().filter(|order| order.status != "pending_cancel") {
            // One that was just filled cannot be cancelled. The next look tells.
            if let Err(problem) = alpaca.cancel(&order.id).await {
                refused = Some(problem);
            }
        }
        sleep(LOOK_PAUSE).await;
    }
    let reason = refused.map_or_else(
        || "Alpaca is still cancelling an open order. Try again in a moment.".into(),
        |problem| problem.reason(),
    );
    Err(ApiError::Unavailable(reason))
}

fn unanswered(problem: anyhow::Error) -> ApiError {
    ApiError::Unavailable(format!("{problem}, so nothing was changed. Try again."))
}
