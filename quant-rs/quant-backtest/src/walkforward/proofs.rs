//! Run with `cargo kani -p quant-backtest`. The bounds below apply only to
//! verification, never to the production API.

use super::*;

/// All usize lengths, including overflow and zero. Invalid windows must stop
/// before slicing or computing an available fold count (division by OOS).
#[kani::proof]
fn reject_invalid_window_lengths() {
    let cfg = WalkForwardConfig {
        is_days: kani::any(),
        oos_days: kani::any(),
        step_days: kani::any(),
        n_folds: kani::any(),
        expanding: kani::any(),
    };
    let valid = cfg.is_days != 0
        && cfg.oos_days != 0
        && cfg.n_folds != 0
        && cfg.step_days == cfg.oos_days
        && cfg.is_days <= usize::MAX - cfg.oos_days;
    assert!(cfg.validate().is_ok() == valid);
    if !valid {
        assert!(cfg.fold_count(kani::any()) == 0);
    }
    kani::cover!(cfg.step_days > cfg.oos_days && cfg.oos_days > 0, "gap");
    kani::cover!(cfg.step_days < cfg.oos_days && cfg.step_days > 0, "overlap");
    kani::cover!(
        cfg.is_days == usize::MAX && cfg.oos_days == 1 && cfg.step_days == 1 && cfg.n_folds > 0,
        "overflow"
    );
    kani::cover!(valid, "accepted configuration");
}

/// Check every possible pair of adjacent windows by selecting an arbitrary
/// fold index. No enumeration bound or heap model is needed for the vector.
#[kani::proof]
fn adjacent_windows_cover_each_test_bar_once() {
    let total = usize::from(kani::any::<u8>());
    let train = usize::from(kani::any::<u8>());
    let test = usize::from(kani::any::<u8>());
    let requested = usize::from(kani::any::<u8>());
    kani::assume(train > 0 && test > 0 && requested > 0);
    let cfg = WalkForwardConfig {
        is_days: train,
        oos_days: test,
        step_days: test,
        n_folds: requested,
        expanding: kani::any(),
    };
    let count = cfg.fold_count(total);
    assert!(count <= requested);
    assert!(count == requested || train + (count + 1) * test > total);
    kani::cover!(count == 0, "insufficient observations");
    kani::cover!(
        count == 3 && train + count * test == total,
        "three exactly fitting windows"
    );
    if count == 0 {
        return;
    }
    let i = usize::from(kani::any::<u8>());
    kani::assume(i < count);
    let w = cfg.window(i);
    assert!(w.fold_idx == i);
    assert!(w.is_start == if cfg.expanding { 0 } else { i * test });
    assert!(w.is_start < w.is_end && w.is_end == w.oos_start);
    assert!(w.oos_end - w.oos_start == test && w.oos_end <= total);
    if i == 0 {
        assert!(w.oos_start == train);
    } else {
        assert!(cfg.window(i - 1).oos_end == w.oos_start);
    }
    let bar = usize::from(kani::any::<u8>());
    kani::assume(bar >= w.oos_start && bar < w.oos_end);
    assert!(cfg.fold_for_oos_bar(bar) == i);
    assert!(bar - w.is_start >= train);
    assert!(cfg.expanding || bar - w.is_start < train + test);
    kani::cover!(
        !cfg.expanding && i > 0 && bar == w.oos_start,
        "rolling boundary"
    );
}

/// Exercise the full production default, including the short final window
/// case and the configured limit of 64 folds on longer input histories.
#[kani::proof]
fn default_windows_cover_full_history_up_to_configured_limit() {
    let cfg = WalkForwardConfig::default();
    let total: usize = kani::any();
    let count = cfg.fold_count(total);
    assert!(count <= 64);
    assert!((count == 64) == (total >= 2010));
    assert!((count == 0) == (total < 120));
    let end = 90 + 30 * count;
    assert!(count == 0 || end <= total);
    assert!(count == 64 || total < end + 30);
    kani::cover!(total == 2009 && count == 63, "one observation short");
    let bar: usize = kani::any();
    kani::assume(bar >= 90 && bar < end);
    let i = cfg.fold_for_oos_bar(bar);
    assert!(i < count);
    let w = cfg.window(i);
    assert!(w.is_start == 0 && w.is_end == w.oos_start);
    assert!(w.oos_start <= bar && bar < w.oos_end);
    assert!(w.oos_end <= total);
    kani::cover!(total == 2010 && i == 63 && bar == 2009, "last held return");
}
