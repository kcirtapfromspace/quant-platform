//! Descriptive moving-block bootstrap of paired out-of-sample daily returns.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairedInterval {
    pub sample_count: usize,
    pub block_len: usize,
    /// Arithmetic mean of candidate minus control in daily return units.
    pub mean_delta: f64,
    /// 2.5th and 97.5th percentiles of the resampled mean differences.
    pub lower: f64,
    pub upper: f64,
}

/// The caller must align both net-of-cost series to the same unique dates
/// in chronological order. No additional costs or annualization are applied.
///
/// All overlapping, non-wrapping blocks of `block_len` days are eligible.
/// Draw full blocks with replacement, taking only the required prefix of
/// the final draw to preserve sample length. Resampling paired differences
/// keeps the two portfolios on identical sampled dates. The interval only
/// describes this series and choice of block length.
pub fn paired_block_interval(
    candidate: &[f64],
    control: &[f64],
    block_len: usize,
    repetitions: usize,
    seed: u64,
) -> Result<PairedInterval, String> {
    let n = candidate.len();
    if n != control.len() || n < 2 {
        return Err("expected equal-length series with at least two paired days".into());
    }
    if !(1..n).contains(&block_len) {
        return Err("block length must be positive and shorter than the paired series".into());
    }
    if repetitions < 2 {
        return Err("expected at least two bootstrap repetitions".into());
    }

    // Prefix sums give constant-time block sums for both full and partial draws.
    let mut prefix = Vec::with_capacity(n + 1);
    prefix.push(0.0);
    for (i, (a, b)) in candidate.iter().zip(control).enumerate() {
        let total = prefix[i] + (a - b);
        if !total.is_finite() {
            return Err(format!("non-finite return or paired sum at index {i}"));
        }
        prefix.push(total);
    }
    let mut means = Vec::new();
    means
        .try_reserve_exact(repetitions)
        .map_err(|_| "too many bootstrap repetitions")?;
    let mut state = seed;
    for _ in 0..repetitions {
        let mut total = 0.0;
        for offset in (0..n).step_by(block_len) {
            let start = sample_start(&mut state, n - block_len + 1);
            let take = (n - offset).min(block_len);
            total += prefix[start + take] - prefix[start];
        }
        if !total.is_finite() {
            return Err("non-finite bootstrap sum".into());
        }
        means.push(total / n as f64);
    }
    means.sort_unstable_by(f64::total_cmp);
    let percentile = |p: f64| {
        let rank = p * (means.len() - 1) as f64;
        let t = rank.fract();
        (1.0 - t) * means[rank.floor() as usize] + t * means[rank.ceil() as usize]
    };
    Ok(PairedInterval {
        sample_count: n,
        block_len,
        mean_delta: prefix[n] / n as f64,
        lower: percentile(0.025),
        upper: percentile(0.975),
    })
}

// SplitMix64 with rejection of the incomplete modulo bucket. Seed zero is valid.
fn sample_start(state: &mut u64, count: usize) -> usize {
    let bound = count as u64;
    loop {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        if z >= bound.wrapping_neg() % bound {
            return (z % bound) as usize;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_dates_preserve_a_constant_paired_difference() {
        let control = [-0.25, 0.5, 0.125, 0.0, -0.5];
        let candidate = control.map(|v| v + 0.125);
        for block_len in 1..control.len() {
            let r = paired_block_interval(&candidate, &control, block_len, 256, 0).unwrap();
            assert_eq!((r.mean_delta, r.lower, r.upper), (0.125, 0.125, 0.125));
            assert_eq!((r.sample_count, r.block_len), (5, block_len));
        }
    }

    #[test]
    fn overlapping_blocks_truncate_the_last_draw_and_interpolate_percentiles() {
        let daily = [0.0, 0.01, 0.02, 0.03, 0.04];
        let run = || paired_block_interval(&daily, &[0.0; 5], 3, 8, 2).unwrap();
        let r = run();
        assert_eq!(r, run());
        // Three days plus two days per draw. Sorted sums in percentage
        // points for seed 2 are 4, 7, 7, 8, 10, 11, 12, 14.
        assert!((r.mean_delta - 0.02).abs() < 1e-14);
        assert!((r.lower - 0.00905).abs() < 1e-14);
        assert!((r.upper - 0.02730).abs() < 1e-14);
        let reverse = paired_block_interval(&[0.0; 5], &daily, 3, 8, 2).unwrap();
        assert!((reverse.lower + r.upper).abs() < 1e-14);
        assert!((reverse.upper + r.lower).abs() < 1e-14);
    }

    #[test]
    fn invalid_samples_and_parameters_return_errors() {
        let x = [0.01, 0.02, 0.03];
        for bad in [&[][..], &x[..1], &[0.0, f64::NAN], &[f64::INFINITY, 0.0]] {
            assert!(paired_block_interval(bad, bad, 1, 100, 0).is_err());
        }
        assert!(paired_block_interval(&x, &x[..2], 1, 100, 0).is_err());
        for (len, reps) in [
            (0, 100),
            (3, 100),
            (4, 100),
            (1, 0),
            (1, 1),
            (1, usize::MAX),
        ] {
            assert!(paired_block_interval(&x, &x, len, reps, 0).is_err());
        }
    }
}
