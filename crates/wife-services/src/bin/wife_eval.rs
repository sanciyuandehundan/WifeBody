//! Local real-GPU batch evaluation CLI (`wife-eval`).
//!
//! Loads a managed native brain manifest via `WifeBrainKernel::from_manifest` and runs
//! probe JSONL packs strictly through the production `BrainClient` routing path
//! (`stream_turn` / `subtitle_call` / `adapter_call`), flushing one full JSON record
//! per probe for downstream blind evaluation.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use wife_i18n::Lang;
use wife_infer::w4m::RouterStatsDumpBuilder;
use wife_mind::brain::{production_max_tokens, SamplingParams, TurnRequest};
use wife_mind::protocol::{BeatMode, BodyLimits, SpeechContract, SpeechContractOptions};
use wife_services::native;
use wife_services::models_shelf::read_manifest;

const DEFAULT_SEED: u64 = 20261224;

#[derive(Debug)]
struct CliArgs {
    manifest: PathBuf,
    her_lang: Lang,
    his_lang: Lang,
    use_schema_for_aux: bool,
    mode: String,
    use_schema_for_speech: bool,
    input: PathBuf,
    output: PathBuf,
    dump_router_stats: Option<PathBuf>,
    seed: u64,
    think: bool,
}

#[derive(Debug, Deserialize)]
struct ProbeRow {
    id: String,
    task_id: String,
    #[serde(default)]
    language: String,
    #[serde(default)]
    group: String,
    #[serde(default)]
    label: String,
    #[serde(default)]
    beat_mode: Option<String>,
    prompt_messages: Vec<Value>,
    #[serde(default)]
    host_schema: Option<Value>,
    #[serde(default)]
    speech_fsm_schema: Option<Value>,
}

fn print_usage() {
    eprintln!(
        "Usage: wife-eval --manifest <path> --input <path> --output <path> [options]\n\
         Options:\n\
           --her-lang <ja>            (default: ja; only ja is supported)\n\
           --his-lang <ja|zh|en>      (default: zh)\n\
           --mode <daily|game>        (default: daily)\n\
           --use-schema-for-aux       (default: on; also accepts =true|=false)\n\
           --no-use-schema-for-aux    disable FSM schema for aux tasks\n\
           --use-schema-for-speech    (default: off; dialogue uses free generation)\n\
           --no-use-schema-for-speech disable FSM schema for speech/vision (A/B baseline)\n\
           --think                    (default: on; matches ContinuousMind speech/vision TurnRequest)\n\
           --no-think                 disable think flag on speech/vision requests\n\
           --dump-router-stats <path> write aggregated per-layer [256] router stats JSON\n\
           --seed <u64>               (default: 20261224)"
    );
}

fn parse_her_lang(raw: &str, flag: &str) -> Result<Lang> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ja" => Ok(Lang::Ja),
        other => bail!("invalid {flag}: {other} (only ja is supported for companion characters)"),
    }
}

fn parse_his_lang(raw: &str, flag: &str) -> Result<Lang> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ja" => Ok(Lang::Ja),
        "zh" => Ok(Lang::Zh),
        "en" => Ok(Lang::En),
        other => bail!("invalid {flag}: {other} (expected ja|zh|en)"),
    }
}

fn parse_bool(raw: &str, flag: &str) -> Result<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => bail!("invalid boolean for {flag}: {other}"),
    }
}

fn next_value<I: Iterator<Item = String>>(iter: &mut I, flag: &str) -> Result<String> {
    iter.next()
        .with_context(|| format!("missing value for {flag}"))
}

fn parse_args() -> Result<CliArgs> {
    let mut manifest: Option<PathBuf> = None;
    let mut her_lang = Lang::Ja;
    let mut his_lang = Lang::Zh;
    let mut mode = "daily".to_string();
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut dump_router_stats: Option<PathBuf> = None;
    let mut use_schema_for_aux = true;
    let mut use_schema_for_speech = false;
    let mut think = true;
    let mut seed = DEFAULT_SEED;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "-h" || arg == "--help" {
            print_usage();
            std::process::exit(0);
        }
        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (arg.as_str(), None),
        };
        let take_val = |iter: &mut std::iter::Skip<std::env::Args>, inline: Option<&str>, name: &str| -> Result<String> {
            match inline {
                Some(v) => Ok(v.to_string()),
                None => next_value(iter, name),
            }
        };
        match flag {
            "--manifest" => manifest = Some(PathBuf::from(take_val(&mut args, inline_val, flag)?)),
            "--her-lang" => her_lang = parse_her_lang(&take_val(&mut args, inline_val, flag)?, flag)?,
            "--his-lang" => his_lang = parse_his_lang(&take_val(&mut args, inline_val, flag)?, flag)?,
            "--mode" => {
                let v = take_val(&mut args, inline_val, flag)?.trim().to_ascii_lowercase();
                if v != "daily" && v != "game" {
                    bail!("invalid --mode: {v} (expected daily|game)");
                }
                mode = v;
            }
            "--input" => input = Some(PathBuf::from(take_val(&mut args, inline_val, flag)?)),
            "--output" => output = Some(PathBuf::from(take_val(&mut args, inline_val, flag)?)),
            "--use-schema-for-aux" => {
                use_schema_for_aux = match inline_val {
                    Some(v) => parse_bool(v, flag)?,
                    None => true,
                };
            }
            "--use-schema-for-speech" => {
                use_schema_for_speech = match inline_val {
                    Some(v) => parse_bool(v, flag)?,
                    None => true,
                };
            }
            "--no-use-schema-for-speech" => {
                use_schema_for_speech = false;
            }
            "--no-use-schema-for-aux" => {
                use_schema_for_aux = false;
            }
            "--think" => {
                think = match inline_val {
                    Some(v) => parse_bool(v, flag)?,
                    None => true,
                };
            }
            "--no-think" => {
                think = false;
            }
            "--dump-router-stats" => {
                dump_router_stats = Some(PathBuf::from(take_val(&mut args, inline_val, flag)?));
            }
            "--seed" => {
                let v = take_val(&mut args, inline_val, flag)?;
                seed = v.parse().with_context(|| format!("invalid --seed: {v}"))?;
            }
            other => bail!("unknown argument: {other}"),
        }
    }

    let manifest = manifest.context("missing required --manifest <path>")?;
    let input = input.context("missing required --input <path>")?;
    let output = output.context("missing required --output <path>")?;

    Ok(CliArgs {
        manifest,
        her_lang,
        his_lang,
        use_schema_for_aux,
        mode,
        use_schema_for_speech,
        input,
        output,
        dump_router_stats,
        seed,
        think,
    })
}

fn infer_beat_mode(row: &ProbeRow) -> BeatMode {
    if let Some(raw) = row.beat_mode.as_deref().map(str::trim) {
        match raw.to_ascii_lowercase().as_str() {
            "double" => return BeatMode::Double,
            "continue" => return BeatMode::Continue,
            "proactive" => return BeatMode::Proactive,
            "silent" => return BeatMode::Silent,
            "single" => return BeatMode::Single,
            _ => {}
        }
    }
    if let Some(order) = row
        .speech_fsm_schema
        .as_ref()
        .and_then(|s| s.get("x-key-order"))
        .and_then(Value::as_array)
    {
        let keys: Vec<&str> = order.iter().filter_map(Value::as_str).collect();
        if keys.first().copied() == Some("voice") {
            return BeatMode::Double;
        }
        if keys.first().copied() == Some("interpretation") {
            return if keys.contains(&"voice") {
                BeatMode::Proactive
            } else {
                BeatMode::Silent
            };
        }
    }
    BeatMode::Single
}

fn validate_dialogue_contract(row: &ProbeRow, raw_output: &str) -> std::result::Result<(), String> {
    let allow_body = row
        .speech_fsm_schema
        .as_ref()
        .and_then(|s| s.get("properties"))
        .and_then(Value::as_object)
        .map_or(true, |props| props.contains_key("body"));
    let contract = SpeechContract::from_beat_mode(
        infer_beat_mode(row),
        SpeechContractOptions {
            mobile: false,
            allow_body,
            body_limits: BodyLimits {
                doll_carrier: true,
                audio_intimate: true,
                doll_height_restricted: false,
                first_meeting: false,
            },
        },
    );
    contract.decode(raw_output).map(|_| ()).map_err(|e| format!("{e:?}"))
}

fn probe_seed(base_seed: u64, idx: usize) -> u64 {
    base_seed.wrapping_add((idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

fn is_subtitle_task(task_id: &str) -> bool {
    task_id == "subtitle" || task_id.starts_with("subtitle_")
}

fn is_speech_or_vision_task(task_id: &str) -> bool {
    wife_infer::w4m::TaskFamily::is_dialogue(task_id)
}

fn extract_messages(prompt_messages: &[Value]) -> Result<Vec<(String, String)>> {
    let mut out = Vec::with_capacity(prompt_messages.len());
    for (i, msg) in prompt_messages.iter().enumerate() {
        let role = msg
            .get("role")
            .and_then(Value::as_str)
            .with_context(|| format!("prompt_messages[{i}] missing string role"))?;
        let content = msg
            .get("content")
            .and_then(Value::as_str)
            .with_context(|| format!("prompt_messages[{i}] missing string content"))?;
        out.push((role.to_string(), content.to_string()));
    }
    Ok(out)
}

fn read_probe_lines(path: &Path) -> Result<Vec<String>> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut lines = Vec::new();
    for line in reader.lines() {
        let line = line.with_context(|| format!("failed reading {}", path.display()))?;
        let clean = line.strip_prefix(wife_core::text::BOM).unwrap_or(&line);
        if !clean.trim().is_empty() {
            lines.push(clean.to_string());
        }
    }
    Ok(lines)
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let lines = read_probe_lines(&args.input)?;
    let total = lines.len();

    if let Some(parent) = args.output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create output dir {}", parent.display()))?;
    }
    let out_file = File::create(&args.output)
        .with_context(|| format!("failed to create {}", args.output.display()))?;
    let mut writer = BufWriter::new(out_file);

    // Must set global languages before loading the kernel so manifest/plan selection matches host behavior.
    wife_i18n::global().set_her_lang(args.her_lang);
    wife_i18n::global().set_his_lang(args.his_lang);

    let load_t0 = Instant::now();
    let manifest = read_manifest(&args.manifest)?;
    let kernel = native::open(
        &args.manifest,
        manifest,
        args.her_lang,
        args.mode == "game",
    )?;
    let load_ms = load_t0.elapsed().as_secs_f64() * 1000.0;
    let mut router_stats_builder: Option<RouterStatsDumpBuilder> = None;
    if args.dump_router_stats.is_some() {
        kernel.set_router_stats_enabled(true);
    }
    let telem_summary = match kernel.vram_telemetry() {
        Ok(Some(t)) => format!(
            "is_game_mode={} nested_game_resident={} vram_resident_experts={} router_bias_bytes={}",
            t.is_game_mode,
            t.nested_game_resident,
            t.vram_resident_experts,
            t.router_bias_bytes,
        ),
        Ok(None) => "telemetry=none".to_string(),
        Err(err) => format!("telemetry_err={err}"),
    };
    eprintln!(
        "[wife-eval] loaded manifest={} her={} his={} mode={} load={:.0}ms probes={} use_schema_for_aux={} use_schema_for_speech={} seed={} dump_router_stats={} {}",
        args.manifest.display(),
        args.her_lang.code(),
        args.his_lang.code(),
        args.mode,
        load_ms,
        total,
        args.use_schema_for_aux,
        args.use_schema_for_speech,
        args.seed,
        args.dump_router_stats.is_some(),
        telem_summary,
    );

    let cancel = AtomicBool::new(false);
    let suite_t0 = Instant::now();
    let mut json_ok_count = 0usize;
    let mut err_count = 0usize;

    for (idx, line) in lines.iter().enumerate() {
        let num = idx + 1;
        let row: ProbeRow = serde_json::from_str(line)
            .with_context(|| format!("invalid JSON on input line {num}"))?;
        let messages = extract_messages(&row.prompt_messages)
            .with_context(|| format!("invalid prompt_messages on line {num} (id={})", row.id))?;
        let task_id = row.task_id.trim().to_string();
        let _ = &row.language;
        let mut sampling = SamplingParams::for_task(&task_id);
        sampling.seed = Some(probe_seed(args.seed, idx));
        if args.dump_router_stats.is_some() {
            kernel.reset_router_stats();
        }

        let t0 = Instant::now();
        let mut raw_output = String::new();
        let is_dialogue = is_speech_or_vision_task(&task_id);
        let result: std::result::Result<(), String> = if is_subtitle_task(&task_id) {
            let req = TurnRequest {
                cloud_scope: None,
                messages,
                schema: if args.use_schema_for_aux {
                    row.host_schema.clone()
                } else {
                    None
                },
                max_tokens: production_max_tokens(&task_id),
                think: false,
                think_budget: None,
                sampling,
                adapter: "subtitle".to_string(),
                control_vectors: Vec::new(),
                task_id: task_id.clone(),
                images: Vec::new(),
                epoch_checkpoint_id: None,
                assistant_prefill: None,
            };
            kernel.subtitle_call(&req, &cancel).map(|s| {
                raw_output = s;
            })
        } else if is_dialogue {
            let req = TurnRequest {
                cloud_scope: None,
                messages,
                schema: if args.use_schema_for_speech {
                    row.speech_fsm_schema.clone().or_else(|| row.host_schema.clone())
                } else {
                    None
                },
                max_tokens: production_max_tokens(&task_id),
                think: args.think,
                think_budget: None,
                sampling,
                adapter: "speech".to_string(),
                control_vectors: Vec::new(),
                task_id: task_id.clone(),
                images: Vec::new(),
                epoch_checkpoint_id: None,
                assistant_prefill: None,
            };
            kernel.stream_turn(&req, &cancel, &mut |piece| raw_output.push_str(piece))
        } else {
            let req = TurnRequest {
                cloud_scope: None,
                messages,
                schema: if args.use_schema_for_aux {
                    row.host_schema.clone()
                } else {
                    None
                },
                max_tokens: production_max_tokens(&task_id),
                think: false,
                think_budget: None,
                sampling,
                adapter: task_id.clone(),
                control_vectors: Vec::new(),
                task_id: task_id.clone(),
                images: Vec::new(),
                epoch_checkpoint_id: None,
                assistant_prefill: None,
            };
            kernel.adapter_call(&req, &cancel).map(|s| {
                raw_output = s;
            })
        };
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if args.dump_router_stats.is_some() {
            if let Some(stats) = kernel.take_router_stats() {
                let label = if !row.label.trim().is_empty() {
                    row.label.trim()
                } else if !row.group.trim().is_empty() {
                    row.group.trim()
                } else {
                    "default"
                };
                let builder = router_stats_builder.get_or_insert_with(|| {
                    RouterStatsDumpBuilder::new(stats.num_layers, stats.num_experts)
                });
                builder.add_probe(&format!("{task_id}::{label}"), &stats);
            }
        }
        let error = result.err();
        let contract_error = if error.is_none() && is_dialogue {
            validate_dialogue_contract(&row, &raw_output).err()
        } else {
            None
        };
        let json_valid = error.is_none()
            && contract_error.is_none()
            && serde_json::from_str::<Value>(&raw_output).is_ok();
        if error.is_some() {
            err_count += 1;
        }
        if json_valid {
            json_ok_count += 1;
        }

        let record = json!({
            "id": row.id,
            "group": row.group,
            "label": row.label,
            "task_id": task_id,
            "her_lang": args.her_lang.code(),
            "his_lang": args.his_lang.code(),
            "mode": args.mode,
            "latency_ms": latency_ms,
            "json_valid": json_valid,
            "contract_error": contract_error,
            "raw_output": raw_output,
            "error": error,
            "prompt_messages": row.prompt_messages,
        });
        writeln!(writer, "{}", serde_json::to_string(&record)?)?;
        writer.flush()?;

        if num % 10 == 0 {
            eprintln!(
                "[{num}/{total}] id={} task={} {:.0}ms ok={json_valid}",
                record["id"].as_str().unwrap_or(""),
                task_id,
                latency_ms,
            );
        }
    }

    if let Some(ref dump_path) = args.dump_router_stats {
        if let Some(parent) = dump_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create router stats dir {}", parent.display())
            })?;
        }
        let dump = router_stats_builder
            .unwrap_or_else(|| RouterStatsDumpBuilder::new(0, 0))
            .finish();
        let bytes = serde_json::to_vec(&dump)?;
        fs::write(dump_path, &bytes)
            .with_context(|| format!("failed to write router stats {}", dump_path.display()))?;
        eprintln!(
            "[wife-eval] wrote router stats groups={} bytes={} path={}",
            dump.groups.len(),
            bytes.len(),
            dump_path.display(),
        );
    }

    let total_ms = suite_t0.elapsed().as_secs_f64() * 1000.0;
    let valid_rate = if total == 0 {
        100.0
    } else {
        (json_ok_count as f64) * 100.0 / (total as f64)
    };
    eprintln!(
        "[wife-eval] done total={total} json_valid={json_ok_count}/{total} ({valid_rate:.1}%) errors={err_count} total_time={:.1}s out={}",
        total_ms / 1000.0,
        args.output.display(),
    );
    Ok(())
}
