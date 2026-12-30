//! CLI integration test verifying `Wife.exe sim --render-only` parses flags,
//! reads multi-turn NDJSON from stdin or `--script`, and emits deterministic NDJSON output.

use std::io::Write;
use std::process::{Command, Stdio};

use serde_json::{json, Value};

#[test]
fn sim_cli_render_only_steps_multi_turn_ndjson_deterministically() {
    let exe = env!("CARGO_BIN_EXE_wife-re");
    let script_lines = [
        json!({
            "op": "session.init",
            "step_id": "s0",
            "now_iso": "2026-12-30T22:00:00+08:00",
            "relationship_stage": 3
        }),
        json!({
            "op": "clock.advance",
            "step_id": "s1",
            "delta_secs": 30.0
        }),
        json!({
            "op": "user.turn",
            "step_id": "s2",
            "text": "Good evening, how was your day?"
        }),
        json!({
            "op": "user.turn",
            "step_id": "s3",
            "text": "Tell me one tiny thing you noticed just now."
        }),
    ];
    let payload: String = script_lines
        .iter()
        .map(|v| format!("{v}\n"))
        .collect();

    let run_once = || -> Vec<Value> {
        let mut child = Command::new(exe)
            .args([
                "sim",
                "--mode",
                "daily",
                "--render-only",
                "--seed",
                "42",
                "--his-lang",
                "zh",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn wife-re sim");
        {
            let mut stdin = child.stdin.take().expect("stdin piped");
            stdin.write_all(payload.as_bytes()).expect("write ndjson");
        }
        let out = child.wait_with_output().expect("wait wife-re sim");
        assert!(
            out.status.success(),
            "sim exited with {:?}, stderr={}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).expect("utf8 stdout");
        stdout
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str::<Value>(l).expect("valid response json"))
            .collect()
    };

    let run_a = run_once();
    let run_b = run_once();
    assert_eq!(run_a.len(), 4);
    assert_eq!(run_b.len(), 4);
    for (i, (a, b)) in run_a.iter().zip(run_b.iter()).enumerate() {
        assert_eq!(a["ok"], json!(true), "step {i} failed: {a}");
        assert_eq!(a["step_id"], json!(format!("s{i}")));
        assert_eq!(a["prompt_locales_hash"], b["prompt_locales_hash"]);
        assert_eq!(a["assembled"], b["assembled"]);
    }
    let msgs1 = run_a[2]["assembled"]["messages"]
        .as_array()
        .expect("turn 1 messages");
    assert_eq!(msgs1[0][0], json!("system"));
    assert!(
        msgs1[0][1].as_str().is_some_and(|s| !s.is_empty()),
        "turn 1 must assemble non-empty system prompt"
    );
    let msgs2 = run_a[3]["assembled"]["messages"]
        .as_array()
        .expect("turn 2 messages");
    assert!(
        msgs2[1][1]
            .as_str()
            .is_some_and(|s| s.contains("Tell me one tiny thing")),
        "turn 2 must carry user prompt cleanly: {}",
        run_a[3]
    );
}

#[test]
fn sim_cli_script_file_flag_runs_game_mode_cleanly() {
    let exe = env!("CARGO_BIN_EXE_wife-re");
    let ws = wife_core::TestWorkspace::new("sim_cli_script");
    let script_path = ws.path().join("script.ndjson");
    let content = format!(
        "{}\n{}\n",
        json!({"op": "session.init", "step_id": "init"}),
        json!({"op": "user.turn", "step_id": "turn1", "text": "Ready to play?"})
    );
    std::fs::write(&script_path, content).unwrap();

    let out = Command::new(exe)
        .args([
            "sim",
            "--mode",
            "game",
            "--unmasked",
            "--render-only",
            "--seed",
            "99",
            "--script",
            script_path.to_str().unwrap(),
        ])
        .output()
        .expect("run wife-re sim --script");
    assert!(
        out.status.success(),
        "sim --script failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<Value> = stdout
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["ok"], json!(true));
    assert_eq!(lines[1]["ok"], json!(true));
}
