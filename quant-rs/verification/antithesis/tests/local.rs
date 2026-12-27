use serde_json::Value;
use std::{
    env, fs,
    process::{Command, Output},
};

const SEED: &str = "18446744073709551615";

fn invoke(mode: &str) -> (Output, Vec<Value>) {
    let log = env::temp_dir().join(format!("quant-sdk-{}-{mode}.jsonl", std::process::id()));
    fs::File::create_new(&log).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_quant-antithesis"));
    if !mode.is_empty() {
        command.arg(mode);
    }
    if mode != "--setup-only" {
        command.arg(env::current_exe().unwrap());
    }
    let result = command
        .env_clear()
        .env("ANTITHESIS_SDK_LOCAL_OUTPUT", &log)
        .env("QUANT_FAULT_SEED", SEED)
        .output()
        .unwrap();
    let records = fs::read_to_string(&log).unwrap();
    fs::remove_file(&log).unwrap();
    let events = records
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    (result, events)
}

#[test]
fn container_signals_readiness_once_before_workloads() {
    let (ready, setup) = invoke("--setup-only");
    assert!(ready.status.success());
    assert!(setup
        .iter()
        .any(|e| e["antithesis_setup"]["status"] == "complete"));
    assert!(!setup
        .iter()
        .any(|e| e["antithesis_assert"]["hit"] == true || e.get("quant_fault_input").is_some()));
    let (run, events) = invoke("--after-setup");
    assert!(!run.status.success());
    assert!(!events.iter().any(|e| e.get("antithesis_setup").is_some()));
    assert!(events.iter().any(|e| e["antithesis_assert"]["hit"] == true));
}

#[test]
fn zero_matching_tests_fail_in_the_process_and_the_sdk() {
    // This integration-test binary is genuine libtest with no recovery test.
    // It returns success for the driver's filter and must still be rejected.
    let (result, events) = invoke("");
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("running 0 tests"));
    assert!(events
        .iter()
        .any(|e| e["antithesis_setup"]["status"] == "complete"));
    assert!(events
        .iter()
        .any(|e| e["quant_fault_input"]["seed"] == SEED));
    let hits: Vec<_> = events
        .iter()
        .filter_map(|e| e.get("antithesis_assert"))
        .filter(|a| a["hit"] == true)
        .collect();
    assert_eq!(hits.len(), 2);
    for hit in hits {
        assert_eq!(hit["assert_type"], "always");
        assert_eq!(hit["condition"], false);
        assert_eq!(hit["details"]["exit_code"], 0);
        assert_eq!(hit["details"]["seed"], SEED);
    }
}
