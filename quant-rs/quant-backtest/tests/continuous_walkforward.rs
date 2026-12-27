use quant_backtest::{
    run_walk_forward, sharpe_ratio, try_run_walk_forward, try_run_walk_forward_with_allocator,
    PortfolioBacktestConfig, WalkForwardConfig,
};

fn windows(days: usize, n: usize) -> WalkForwardConfig {
    WalkForwardConfig {
        is_days: 2,
        oos_days: days,
        step_days: days,
        n_folds: n,
        expanding: true,
    }
}

fn portfolio(every: usize, fee: f64) -> PortfolioBacktestConfig {
    PortfolioBacktestConfig {
        initial_capital: 100.0,
        rebalance_every: every,
        commission_pct: fee,
    }
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} differs from {b}");
}

#[test]
fn first_day_losses_compound_across_windows() {
    let r = run_walk_forward(
        &["A".into()],
        &[0., 0., -0.12, 0., -0.12, 0.],
        &[1.; 6],
        &windows(2, 2),
        &portfolio(21, 0.),
    );
    assert_eq!(r.oos_start, 2);
    assert_eq!(r.oos_path.net_returns, [-0.12, 0., -0.12, 0.]);
    close(r.oos_path.equity_curve[3], 77.44);
    close(r.oos_path.drawdown_curve[3], -0.2256);
    close(r.oos_max_drawdown, 0.2256);
    close(r.worst_fold_drawdown, 0.12);
    for fold in r.folds {
        close(fold.oos_max_drawdown, 0.12);
    }
    assert_eq!(r.oos_path.n_rebalances, 1);
}

#[test]
fn continuous_metrics_use_raw_returns_even_when_fold_has_no_losses() {
    let r = run_walk_forward(
        &["A".into()],
        &[0., 0., 0.25, 0.25, -0.01, 0.01],
        &[1.; 6],
        &windows(2, 2),
        &portfolio(1, 0.),
    );
    assert!(r.folds[0].oos_profit_factor.is_infinite());
    close(r.oos_profit_factor, 51.);
    close(r.oos_sharpe, sharpe_ratio(&[0.25, 0.25, -0.01, 0.01]));
    close(r.oos_max_drawdown, 0.01);
}

#[test]
fn changing_fold_length_cannot_reset_positions_cadence_or_fees() {
    let symbols = ["A".into(), "B".into()];
    let returns = [
        0., 0., 0., 0., 1., 0., 0.5, 0., 0., -0.2, 0., 0., 0., 0., 0., 0.,
    ];
    let scores = [
        0., 0., 1., 1., 0., 1., 0., 1., 0., 1., 1., 0., 1., 0., 1., 0.,
    ];
    let cfg = portfolio(3, 0.001);
    let r = run_walk_forward(&symbols, &returns, &scores, &windows(2, 3), &cfg);
    let whole = run_walk_forward(&symbols, &returns, &scores, &windows(6, 1), &cfg);
    let path = r.oos_path;
    assert_eq!(path.equity_curve, whole.oos_path.equity_curve);
    assert_eq!(path.net_returns, whole.oos_path.net_returns);
    assert_eq!(path.commission, whole.oos_path.commission);
    assert_eq!(path.n_rebalances, 2);
    // First decision holds equal weights. A doubles, then increases 50%,
    // then B loses 20%. These are passive changes, not daily trades.
    close(path.net_returns[0], 0.5 - 0.001);
    close(path.net_returns[1], 1. / 3.);
    close(path.net_returns[2], -0.05);
    close(path.asset_attribution[0].weight_series[2], 0.75);
    close(path.commission[0], 0.001);
    close(path.commission[1], 0.);
    close(path.commission[2], 0.);
    // On the fourth OOS bar the actual A holding is 15/19, and is sold for B.
    close(path.turnover[3], 15. / 19.);
    close(path.commission[3], 0.001 * 30. / 19.);
    close(path.net_returns[3], -path.commission[3]);
    assert_eq!(&path.turnover[4..], &[0., 0.]);
    close(path.asset_attribution[1].weight_series[5], 1.);
}

#[test]
fn a_neutral_score_holds_drifted_weights() {
    let r = run_walk_forward(
        &["A".into(), "B".into()],
        &[0., 0., 0., 0., 1., 0., 0., 0.],
        &[0., 0., 1., 1., 0., -1., 0., 0.],
        &windows(1, 2),
        &portfolio(1, 0.001),
    );
    assert_eq!(r.oos_path.n_rebalances, 1);
    close(r.oos_path.asset_attribution[0].weight_series[1], 2. / 3.);
    close(r.oos_path.commission[1], 0.);
}

#[test]
fn same_day_and_future_scores_cannot_affect_current_return() {
    let symbols = ["A".into(), "B".into()];
    let returns = [0., 0., 0., 0., 0.3, -0.2, 0.1, -0.1];
    let scores = [0., 0., 1., 0., 0., 1., 1., 0.];
    let a = run_walk_forward(
        &symbols,
        &returns,
        &scores,
        &windows(1, 2),
        &portfolio(1, 0.),
    );
    let mut changed = scores;
    changed[4..].copy_from_slice(&[1., 0., 0., 1.]);
    let b = run_walk_forward(
        &symbols,
        &returns,
        &changed,
        &windows(1, 2),
        &portfolio(1, 0.),
    );
    assert_eq!(a.oos_path.net_returns, [0.3, -0.1]);
    assert_eq!(b.oos_path.net_returns, [0.3, 0.1]);
}

#[test]
fn custom_policy_observes_only_available_history_and_prior_holdings() {
    let mut cfg = windows(2, 2);
    cfg.expanding = false;
    let returns = [0., 0.01, 0.02, 0.03, 0.04, 0.05];
    let scores = [0., 1., 2., 3., 4., 5.];
    let r = try_run_walk_forward_with_allocator(
        &["A".into()],
        &returns,
        &scores,
        &cfg,
        &portfolio(1, 0.),
        |input| {
            let t = input.bar;
            assert_eq!(input.signals, [scores[t - 1]]);
            if input.history.len() < 2 {
                return Ok(input.weights.to_vec());
            } // IS warmup
            let start = if t >= 4 { 2 } else { 0 };
            assert_eq!(input.history, &returns[start..t]);
            if t == 2 {
                assert_eq!(input.weights, [0.]);
                Ok(vec![0.5]) // Half the portfolio remains in cash.
            } else {
                assert!(input.weights[0] > 0.5);
                Ok(input.weights.to_vec())
            }
        },
    )
    .unwrap();
    assert_eq!(r.oos_path.n_rebalances, 1);
    close(
        r.oos_path.equity_curve[3],
        50. + 50. * 1.02 * 1.03 * 1.04 * 1.05,
    );
}

#[test]
fn total_loss_is_absorbing() {
    let r = run_walk_forward(
        &["A".into()],
        &[0., 0., -1., 0.4, 0.4, 0.4],
        &[1.; 6],
        &windows(2, 2),
        &portfolio(1, 0.),
    );
    assert_eq!(r.oos_path.equity_curve, [0.; 4]);
    assert_eq!(r.oos_path.net_returns, [-1., 0., 0., 0.]);
    assert_eq!(r.oos_max_drawdown, 1.);
    assert_eq!(r.oos_path.n_rebalances, 1);
}

#[test]
fn rejects_overlaps_gaps_invalid_data_and_bad_allocations() {
    let syms = ["A".into()];
    let bt = portfolio(1, 0.);
    let wf = windows(2, 2);
    let run = |wf: &WalkForwardConfig, bt: &PortfolioBacktestConfig| {
        try_run_walk_forward(&syms, &[0.; 6], &[1.; 6], wf, bt)
    };
    for step in [0, 1, 3] {
        assert!(run(
            &WalkForwardConfig {
                step_days: step,
                ..wf
            },
            &bt
        )
        .is_err());
    }
    assert!(run(
        &WalkForwardConfig {
            is_days: usize::MAX,
            ..wf
        },
        &bt
    )
    .is_err());
    assert!(run(&windows(5, 1), &bt).is_err());
    assert!(run(&wf, &portfolio(0, 0.)).is_err());
    assert!(run(&wf, &portfolio(1, -0.01)).is_err());
    assert!(run(&wf, &portfolio(1, f64::NAN)).is_err());
    assert!(try_run_walk_forward(&syms, &[f64::NAN; 6], &[1.; 6], &wf, &bt).is_err());
    assert!(try_run_walk_forward(&syms, &[-1.01; 6], &[1.; 6], &wf, &bt).is_err());
    assert!(try_run_walk_forward(&syms, &[0.; 6], &[f64::NAN; 6], &wf, &bt).is_err());
    for target in [vec![], vec![1.1], vec![-1.], vec![f64::NAN]] {
        assert!(
            try_run_walk_forward_with_allocator(&syms, &[0.; 6], &[1.; 6], &wf, &bt, |_| Ok(
                target.clone()
            ))
            .is_err()
        );
    }
}

#[test]
fn zero_variance_window_cannot_inflate_efficiency() {
    let r = run_walk_forward(
        &["A".into()],
        &[0.001; 32],
        &[1.; 32],
        &windows(30, 1),
        &portfolio(21, 0.),
    );
    assert!(r.folds[0].is_sharpe > 0.0);
    assert_eq!(r.folds[0].oos_sharpe, 0.);
    assert_eq!(r.oos_sharpe, 0.);
    assert_eq!(r.wfe, 0.);
}
