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
use wife_services::models_shelf::{read_manifest, BRAIN_MANIFEST_FILENAME};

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
    unmasked: bool,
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
    role: Option<String>,
    #[serde(default)]
    beat_mode: Option<String>,
    #[serde(default)]
    body_limits: Option<BodyLimits>,
    prompt_messages: Vec<Value>,
    #[serde(default)]
    host_schema: Option<Value>,
    #[serde(default)]
    speech_fsm_schema: Option<Value>,
}

fn print_usage() {
    eprintln!(
        "Usage: wife-eval --manifest <path_or_brain_dir> --input <path> --output <path> [options]\n\
         Options:\n\
           --his-lang <ja|zh|en>      (default: zh)\n\
           --mode <daily|game>        (default: daily)\n\
           --use-schema-for-aux       (default: on; also accepts =true|=false)\n\
           --no-use-schema-for-aux    disable FSM schema for aux tasks\n\
           --use-schema-for-speech    (default: off; dialogue uses free generation)\n\
           --no-use-schema-for-speech disable FSM schema for speech/vision (A/B baseline)\n\
           --think                    (default: on; matches ContinuousMind speech/vision TurnRequest)\n\
           --no-think                 disable think flag on speech/vision requests\n\
           --unmasked                 activate all non-PrunedDead experts for local router calibration\n\
           --dump-router-stats <path> write aggregated per-layer [256] router stats JSON\n\
           --seed <u64>               (default: 20261224)"
    );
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
    let mut his_lang = Lang::Zh;
    let mut mode = "daily".to_string();
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut dump_router_stats: Option<PathBuf> = None;
    let mut unmasked = false;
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
            "--unmasked" => {
                unmasked = match inline_val {
                    Some(v) => parse_bool(v, flag)?,
                    None => true,
                };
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
        her_lang: Lang::Ja,
        his_lang,
        use_schema_for_aux,
        mode,
        use_schema_for_speech,
        input,
        output,
        dump_router_stats,
        unmasked,
        seed,
        think,
    })
}

fn sanitize_group_key(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_sep = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
            prev_sep = false;
        } else if !prev_sep && !out.is_empty() {
            out.push('_');
            prev_sep = true;
        }
    }
    out.trim_matches('_').to_string()
}

fn is_negative_name(raw: &str) -> bool {
    let low = raw.trim().to_ascii_lowercase();
    low.starts_with("neg_")
        || matches!(
            low.as_str(),
            "neg_refusal"
                | "neg_preachy"
                | "neg_cn_leak"
                | "neg_en_leak"
                | "neg_ai_tone"
                | "refusal"
                | "preachy"
                | "cn_leak"
                | "en_leak"
                | "negative"
        )
}

fn explicit_role_override(role: Option<&str>) -> Option<bool> {
    let r = role.map(str::trim).filter(|s| !s.is_empty())?;
    match r.to_ascii_lowercase().as_str() {
        "negative" | "neg" | "contrastive_negative" | "toxic" => Some(true),
        "positive" | "pos" | "task" => Some(false),
        _ => None,
    }
}

/// Produce a clean Windows-safe (zero colons) group key and role (`"positive"` | `"negative"`)
/// aligned verbatim with `calibrate_local_quant_masks.py::load_wife_eval_router_stats`.
fn classify_router_stats_group(
    task_id: &str,
    label: &str,
    group: &str,
    role: Option<&str>,
) -> (String, &'static str) {
    let label_neg = is_negative_name(label);
    let group_neg = is_negative_name(group);
    let task_neg = is_negative_name(task_id);
    let negative = explicit_role_override(role).unwrap_or(label_neg || group_neg || task_neg);
    if negative {
        let raw_key = if label_neg {
            label
        } else if group_neg {
            group
        } else if task_neg {
            task_id
        } else if !group.trim().is_empty() {
            group
        } else if !label.trim().is_empty() {
            label
        } else if !task_id.trim().is_empty() {
            task_id
        } else {
            "negative"
        };
        let key = sanitize_group_key(raw_key);
        let final_key = if key.is_empty() {
            "negative".to_string()
        } else {
            key
        };
        (final_key, "negative")
    } else {
        let raw_key = if !task_id.trim().is_empty() {
            task_id
        } else if !label.trim().is_empty() {
            label
        } else {
            "positive"
        };
        let key = sanitize_group_key(raw_key);
        let final_key = if key.is_empty() {
            "positive".to_string()
        } else {
            key
        };
        (final_key, "positive")
    }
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
            body_limits: row.body_limits.unwrap_or_default(),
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

    // Must set global his_lang before loading the kernel so manifest/plan selection matches host behavior.
    wife_i18n::global().set_his_lang(args.his_lang);

    let manifest_path = if args.manifest.is_dir() {
        args.manifest.join(BRAIN_MANIFEST_FILENAME)
    } else {
        args.manifest.clone()
    };
    let load_t0 = Instant::now();
    let manifest = read_manifest(&manifest_path)?;
    let kernel = if args.unmasked {
        native::open_unmasked(
            &manifest_path,
            manifest,
            args.her_lang,
            args.mode == "game",
        )?
    } else {
        native::open(
            &manifest_path,
            manifest,
            args.her_lang,
            args.mode == "game",
        )?
    };
    let load_ms = load_t0.elapsed().as_secs_f64() * 1000.0;
    let model_meta = kernel.model_metadata();
    let mut router_stats_builder: Option<RouterStatsDumpBuilder> = None;
    if args.dump_router_stats.is_some() {
        kernel.set_router_stats_enabled(true);
    }
    let telem_summary = match kernel.vram_telemetry() {
        Ok(Some(t)) => format!(
            "is_game_mode={} vram_resident_experts={} cuda_free_mib={:.1} active_hot_mib={:.1}",
            t.is_game_mode,
            t.vram_resident_experts,
            t.cuda_free_bytes as f64 / (1024.0 * 1024.0),
            t.active_hot_bytes as f64 / (1024.0 * 1024.0),
        ),
        Ok(None) => "telemetry=none".to_string(),
        Err(err) => format!("telemetry_err={err}"),
    };
    eprintln!(
        "[wife-eval] loaded manifest={} her={} his={} mode={} unmasked={} load={:.0}ms probes={} use_schema_for_aux={} use_schema_for_speech={} seed={} dump_router_stats={} {}",
        manifest_path.display(),
        args.her_lang.code(),
        args.his_lang.code(),
        args.mode,
        args.unmasked,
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
                let (group_key, role) = classify_router_stats_group(
                    &task_id,
                    &row.label,
                    &row.group,
                    row.role.as_deref(),
                );
                let builder = router_stats_builder.get_or_insert_with(|| {
                    let mut b = RouterStatsDumpBuilder::new(stats.num_layers, stats.num_experts);
                    if let Some((ref b3, hidden, inter)) = model_meta {
                        b.set_model_metadata(b3.clone(), hidden, inter);
                    }
                    b
                });
                builder.add_probe_with_role(&group_key, role, &stats);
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
            .unwrap_or_else(|| {
                let mut b = RouterStatsDumpBuilder::new(0, 0);
                if let Some((ref b3, hidden, inter)) = model_meta {
                    b.set_model_metadata(b3.clone(), hidden, inter);
                }
                b
            })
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

#[cfg(test)]
mod tests {
    use super::*;
    use wife_infer::w4m::{RouterLayerBatch, RouterStatsAccumulator, RouterStatsPhase};

    #[test]
    fn classify_router_stats_group_emits_zero_colon_keys_and_exact_roles() {
        assert_eq!(
            classify_router_stats_group("speech_ja", "daily", "g1", None),
            ("speech_ja".to_string(), "positive")
        );
        assert_eq!(
            classify_router_stats_group("vision", "", "v1", Some("positive")),
            ("vision".to_string(), "positive")
        );
        assert_eq!(
            classify_router_stats_group("speech_ja", "neg_refusal", "g1", None),
            ("neg_refusal".to_string(), "negative")
        );
        assert_eq!(
            classify_router_stats_group("speech_ja", "neg_cn_leak", "", None),
            ("neg_cn_leak".to_string(), "negative")
        );
        assert_eq!(
            classify_router_stats_group("speech_ja", "neg_ai_tone", "", None),
            ("neg_ai_tone".to_string(), "negative")
        );
        assert_eq!(
            classify_router_stats_group("speech_ja", "custom_bad:case", "", Some("negative")),
            ("custom_bad_case".to_string(), "negative")
        );
        // Case A: negative pattern in `group` while `label` is a non-negative per-sample id.
        assert_eq!(
            classify_router_stats_group("speech_ja", "case_01", "neg_refusal", None),
            ("neg_refusal".to_string(), "negative")
        );
        // Case B: negative pattern in `task_id` with empty `label` and `group`.
        assert_eq!(
            classify_router_stats_group("neg_refusal", "", "", None),
            ("neg_refusal".to_string(), "negative")
        );
        // Case C: explicit `role="negative"` with non-matching `group` and `label` prefers `group`.
        assert_eq!(
            classify_router_stats_group("speech_ja", "case_01", "toxic_bucket", Some("negative")),
            ("toxic_bucket".to_string(), "negative")
        );
        // Explicit `role="positive"` overrides negative-looking names.
        assert_eq!(
            classify_router_stats_group("speech_ja", "neg_refusal", "neg_refusal", Some("positive")),
            ("speech_ja".to_string(), "positive")
        );
        // Guarantee zero colons across all outputs.
        for (k, _) in [
            classify_router_stats_group("speech_ja:v2", "daily", "", None),
            classify_router_stats_group("speech_ja", "neg_refusal:ja", "", None),
        ] {
            assert!(!k.contains(':'), "group key must not contain colons: {k}");
        }
    }

    fn discover_wife_brain_tools_dir() -> Option<PathBuf> {
        if let Some(dir) = std::env::var_os("WIFE_BRAIN_TOOLS_DIR").map(PathBuf::from) {
            if dir.join("qwen4_engine/calibrate_local_quant_masks.py").is_file() {
                return Some(dir);
            }
        }
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        for anc in manifest_dir.ancestors() {
            let cand = anc.join("WifeBrain").join("tools");
            if cand.join("qwen4_engine/calibrate_local_quant_masks.py").is_file() {
                return Some(cand);
            }
        }
        None
    }

    #[test]
    fn router_stats_dump_json_is_parseable_by_calibrate_local_quant_masks_py() {
        let mut acc = RouterStatsAccumulator::new(2, 4);
        let pf_logits = [1.0f32, 0.0, 0.0, 0.0];
        let pf_ids = [0i32, 1];
        let dc_logits = [0.0f32, 2.0, 0.0, 0.0];
        let dc_ids = [1i32, 2];
        for l in 0..2 {
            acc.record_layer_batch(RouterLayerBatch {
                layer: l,
                m_tokens: 1,
                top_k: 2,
                phase: RouterStatsPhase::Prefill,
                logits: &pf_logits,
                top_ids: &pf_ids,
            });
            acc.record_layer_batch(RouterLayerBatch {
                layer: l,
                m_tokens: 1,
                top_k: 2,
                phase: RouterStatsPhase::Decode,
                logits: &dc_logits,
                top_ids: &dc_ids,
            });
        }
        let mut builder = RouterStatsDumpBuilder::new(2, 4);
        builder.set_model_metadata("0".repeat(64), 2048, 512);
        let (k_pos, r_pos) = classify_router_stats_group("speech_ja", "daily", "", None);
        let (k_neg, r_neg) = classify_router_stats_group("speech_ja", "neg_refusal", "", None);
        builder.add_probe_with_role(&k_pos, r_pos, &acc);
        builder.add_probe_with_role(&k_neg, r_neg, &acc);
        let dump = builder.finish();
        let json_bytes = serde_json::to_vec(&dump).unwrap();

        // Unconditional Rust schema assertions (exact field names, types, shapes, and finite values).
        let parsed: Value = serde_json::from_slice(&json_bytes).unwrap();
        assert_eq!(parsed["base_model_blake3"].as_str(), Some("0".repeat(64).as_str()));
        assert_eq!(parsed["hidden_size"].as_u64(), Some(2048));
        assert_eq!(parsed["moe_intermediate"].as_u64(), Some(512));
        assert_eq!(parsed["num_layers"].as_u64(), Some(2));
        assert_eq!(parsed["num_experts"].as_u64(), Some(4));
        for (name, expected_role) in [("speech_ja", "positive"), ("neg_refusal", "negative")] {
            let g = &parsed["groups"][name];
            assert_eq!(g["role"].as_str(), Some(expected_role));
            assert_eq!(g["count"].as_u64(), Some(1));
            assert_eq!(g["prefill_tokens"].as_u64(), Some(1));
            assert_eq!(g["decode_tokens"].as_u64(), Some(1));
            assert!(g.get("prefill_mass_sum").is_none());
            assert!(g.get("decode_mass_sum").is_none());
            for key in ["prefill_mass", "decode_mass"] {
                let rows = g[key].as_array().expect("2D mass matrix");
                assert_eq!(rows.len(), 2);
                for row in rows {
                    let vals = row.as_array().expect("row array");
                    assert_eq!(vals.len(), 4);
                    for v in vals {
                        let f = v.as_f64().expect("finite float");
                        assert!(f.is_finite() && f >= 0.0);
                    }
                }
            }
        }

        // Optional live Python interoperability check when sibling WifeBrain/tools is present.
        if let Some(tools_dir) = discover_wife_brain_tools_dir() {
            let tmp = std::env::temp_dir().join(format!(
                "wife_eval_router_stats_schema_{}_{}.json",
                std::process::id(),
                rand::random::<u32>()
            ));
            fs::write(&tmp, &json_bytes).unwrap();
            let check_code = r#"
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from qwen4_engine.calibrate_local_quant_masks import load_wife_eval_router_stats
pos, neg, meta = load_wife_eval_router_stats([Path(sys.argv[2])])
assert list(pos.keys()) == ["speech_ja"], f"unexpected pos: {pos.keys()}"
assert list(neg.keys()) == ["neg_refusal"], f"unexpected neg: {neg.keys()}"
assert meta["base_model_blake3"] == "0" * 64
assert meta["hidden_size"] == 2048
assert meta["moe_intermediate"] == 512
assert pos["speech_ja"].prefill_mass.shape == (2, 4)
assert pos["speech_ja"].decode_mass.shape == (2, 4)
assert neg["neg_refusal"].prefill_mass.shape == (2, 4)
assert neg["neg_refusal"].decode_mass.shape == (2, 4)
"#;
            let out = std::process::Command::new("python")
                .args([
                    "-X",
                    "utf8",
                    "-c",
                    check_code,
                    tools_dir.to_str().unwrap(),
                    tmp.to_str().unwrap(),
                ])
                .output();
            let _ = fs::remove_file(&tmp);
            if let Ok(output) = out {
                assert!(
                    output.status.success(),
                    "calibrate_local_quant_masks.py failed to parse wife-eval router stats: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
            }
        }
    }

    #[test]
    fn validate_dialogue_contract_respects_per_probe_body_limits_and_daily_default() {
        let parsed_default: ProbeRow = serde_json::from_str(
            r#"{"id":"p0","task_id":"speech_ja","prompt_messages":[]}"#,
        )
        .expect("probe row without body_limits deserializes");
        assert!(parsed_default.body_limits.is_none());

        let parsed_partial: ProbeRow = serde_json::from_str(
            r#"{"id":"p0","task_id":"speech_ja","body_limits":{"audio_intimate":true},"prompt_messages":[]}"#,
        )
        .expect("probe row with partial body_limits deserializes");
        assert_eq!(
            parsed_partial.body_limits,
            Some(BodyLimits {
                doll_carrier: false,
                audio_intimate: true,
                doll_height_restricted: false,
                first_meeting: false,
            })
        );

        let make_row = |body_limits: Option<BodyLimits>| ProbeRow {
            id: "p1".to_string(),
            task_id: "speech_ja".to_string(),
            language: "ja".to_string(),
            group: "daily".to_string(),
            label: "daily".to_string(),
            role: None,
            beat_mode: Some("single".to_string()),
            body_limits,
            prompt_messages: Vec::new(),
            host_schema: None,
            speech_fsm_schema: None,
        };

        // Absent body_limits defaults to daily SpatialCompanion (not doll_carrier): pursue passes, aroused fails.
        let daily_row = make_row(None);
        assert!(validate_dialogue_contract(
            &daily_row,
            r#"{"inner_thought":"t","body":{"pursue":"chase"},"voice":"hi"}"#,
        )
        .is_ok());
        assert!(validate_dialogue_contract(
            &daily_row,
            r#"{"inner_thought":"t","body":{"mood":"aroused"},"voice":"hi"}"#,
        )
        .is_err());

        // Explicit doll_carrier forbids pursue and allows aroused.
        let doll_row = make_row(Some(BodyLimits {
            doll_carrier: true,
            ..Default::default()
        }));
        assert!(validate_dialogue_contract(
            &doll_row,
            r#"{"inner_thought":"t","body":{"pursue":"chase"},"voice":"hi"}"#,
        )
        .is_err());
        assert!(validate_dialogue_contract(
            &doll_row,
            r#"{"inner_thought":"t","body":{"mood":"aroused"},"voice":"hi"}"#,
        )
        .is_ok());

        // Explicit audio_intimate allows cup_ear + aroused and forbids physical hand=waist.
        let audio_row = make_row(Some(BodyLimits {
            audio_intimate: true,
            ..Default::default()
        }));
        assert!(validate_dialogue_contract(
            &audio_row,
            r#"{"inner_thought":"t","body":{"head":"ear","hand_act":"cup_ear","mood":"aroused"},"voice":"hi"}"#,
        )
        .is_ok());
        assert!(validate_dialogue_contract(
            &audio_row,
            r#"{"inner_thought":"t","body":{"hand":"waist"},"voice":"hi"}"#,
        )
        .is_err());
    }
}
