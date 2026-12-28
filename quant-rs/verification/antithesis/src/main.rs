//! Run once with `quant-antithesis /absolute/path/to/quant-test`.
//! For a resident container, run `--setup-only` once at readiness, then
//! `--after-setup /absolute/path/to/quant-test` for each workload invocation.
//! Set QUANT_FAULT_SEED to a decimal u64 to replay a scenario input.
//! The child is the offline Rust test executable, never the trading CLI.

use antithesis_sdk::{antithesis_init, assert_always, lifecycle, random};
use serde_json::json;
use std::{env, path::Path, process::Command};

const TEST: &str = "cmd_run::recovery_cases::antithesis_recovery";
const SEED: &str = "QUANT_FAULT_SEED";

fn replay_input() -> Result<Option<u64>, &'static str> {
    let Some(value) = env::var_os(SEED) else {
        return Ok(None);
    };
    value
        .to_str()
        .filter(|s| s.bytes().all(|c| c.is_ascii_digit()))
        .and_then(|s| s.parse().ok())
        .map(Some)
        .ok_or("QUANT_FAULT_SEED must be a decimal u64")
}

// libtest exits successfully even if an outdated --exact filter runs zero tests.
fn passed_once(stdout: &str) -> bool {
    let mut results = stdout.lines().filter(|s| s.starts_with("test result:"));
    let name = format!("test {TEST} ...");
    stdout.lines().any(|s| s == "running 1 test")
        && stdout.lines().any(|s| s.starts_with(&name))
        && results.next().is_some_and(|s| {
            s.starts_with("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured;")
        })
        && results.next().is_none()
}

// Compare observed case order, rejected reports and persisted outcomes with
// the requested schedule. Counting cases alone cannot detect a stuck selector.
fn witness(stdout: &str, seed: u64) -> Option<(&str, Vec<&str>)> {
    let mut cases: Vec<_> = stdout
        .lines()
        .filter(|s| s.starts_with("QUANT_FAULT_CASE") || s.starts_with("QUANT_FAULT_OK"))
        .collect();
    let marker = cases.pop()?;
    if marker != format!("QUANT_FAULT_OK seed={seed} cases=3 crashes=4 posts=6") {
        return None;
    }
    let mut faults = ["identity", "open", "position", "limit", "partial"];
    faults.rotate_left(((seed >> 8) % 5) as usize);
    let rejected = faults.join(",");
    let observations = 2 + ((seed >> 16) & 3);
    let first = 1 + (seed & 1);
    let second = 1 + ((seed >> 1) & 1);
    let status = if seed >> 63 == 0 {
        "Cancelled"
    } else {
        "Expired"
    };
    let mut expected = [
        format!("QUANT_FAULT_CASE seed={seed} accepted=0 crashes=1 posts=0"),
        format!("QUANT_FAULT_CASE seed={seed} accepted=1 crashes=1 posts=3 filled={first} status={status} rejected={rejected} observations={observations}"),
        format!("QUANT_FAULT_CASE seed={seed} accepted=2 crashes=2 posts=3 filled={second} status=Cancelled rejected={rejected} observations={observations}"),
    ];
    expected.rotate_left(((seed >> 2) % 3) as usize);
    (cases == expected).then_some((marker, cases))
}

fn main() -> Result<(), String> {
    antithesis_init();
    const USAGE: &str =
        "usage: quant-antithesis --setup-only | [--after-setup] /absolute/path/to/quant-test";
    let args: Vec<_> = env::args_os().skip(1).collect();
    let ready = || lifecycle::setup_complete(&json!({ "test": TEST }));
    let (binary, setup) = match args.as_slice() {
        [flag] if flag == "--setup-only" => {
            ready();
            return Ok(());
        }
        [binary] => (binary, true),
        [flag, binary] if flag == "--after-setup" => (binary, false),
        _ => return Err(USAGE.into()),
    };
    if !Path::new(binary).is_absolute() {
        return Err(USAGE.into());
    }
    let replay = replay_input()?;
    if setup {
        ready();
    }
    // One input directly selects a schedule and quantities, never a PRNG stream.
    let sample = replay.unwrap_or_else(random::get_random);
    let seed = sample.to_string();
    lifecycle::send_event("quant_fault_input", &json!({ "seed": seed }));
    let output = Command::new(binary)
        .args(["--exact", TEST, "--nocapture", "--test-threads=1"])
        .env_clear()
        .env(SEED, &seed)
        .output();

    let stdout = output
        .as_ref()
        .map(|o| String::from_utf8_lossy(&o.stdout))
        .unwrap_or_default();
    let passed = output.as_ref().is_ok_and(|o| o.status.success()) && passed_once(&stdout);
    let (marker, profile) = witness(&stdout, sample).unzip();
    let details = json!({
        "seed": seed,
        "exit_code": output.as_ref().ok().and_then(|o| o.status.code()),
        "passed_once": passed,
        "witness": marker,
        "profile": profile,
    });
    assert_always!(passed, "Exactly one offline recovery test passes", &details);
    assert_always!(
        passed && marker.is_some(),
        "Three recovery scenarios survive four crashes with six simulated submissions",
        &details
    );
    if let Some(line) = marker.filter(|_| passed) {
        println!("{line}");
        return Ok(());
    }
    let result = output
        .as_ref()
        .map_err(|e| format!("seed={seed} launch failed: {e}"))?;
    eprintln!("{stdout}{}", String::from_utf8_lossy(&result.stderr));
    Err(format!("recovery verification failed: {details}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MARKER: &str = "QUANT_FAULT_OK seed=42 cases=3 crashes=4 posts=6";

    #[test]
    fn require_one_named_success_and_its_exact_witness() {
        let stdout = format!(
            "running 1 test\ntest {TEST} ... \n\
             QUANT_FAULT_CASE seed=42 accepted=1 crashes=1 posts=3 filled=1 status=Cancelled rejected=identity,open,position,limit,partial observations=2\n\
             QUANT_FAULT_CASE seed=42 accepted=2 crashes=2 posts=3 filled=2 status=Cancelled rejected=identity,open,position,limit,partial observations=2\n\
             QUANT_FAULT_CASE seed=42 accepted=0 crashes=1 posts=0\n\
             {MARKER}\nok\n\n\
             test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 42 filtered out"
        );
        assert!(passed_once(&stdout));
        let (marker, cases) = witness(&stdout, 42).unwrap();
        assert_eq!(marker, MARKER);
        assert_eq!(cases.len(), 3);
        let mut reordered = cases.clone();
        reordered.rotate_left(1);
        assert!(witness(
            &stdout.replace(&cases.join("\n"), &reordered.join("\n")),
            42
        )
        .is_none());
        assert!(!passed_once(&stdout.replace(TEST, "another_test")));
        assert!(!passed_once(&stdout.replace("1 passed", "0 passed")));
        assert!(!passed_once(&stdout.repeat(2)));
        assert!(witness(&stdout, 43).is_none());
        assert!(witness(MARKER, 42).is_none());
        assert!(witness(&stdout.repeat(2), 42).is_none());
        for (old, new) in [
            ("accepted=0", "accepted=1"),
            ("posts=0", "posts=1"),
            ("cases=3", "cases=2"),
            ("crashes=4", "crashes=3"),
            ("posts=6", "posts=7"),
            ("filled=1", "filled=2"),
            ("status=Cancelled", "status=Expired"),
            ("identity,open", "open,identity"),
            ("observations=2", "observations=3"),
        ] {
            assert!(witness(&stdout.replace(old, new), 42).is_none());
        }
    }
}
