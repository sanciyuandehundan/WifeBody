//! Real RTX 4070 Ti SUPER Dual-Mode Verification with Step 2 Nested Masks
//! (`Daily superset of Game` + `20 KiB FP16 router_bias` + `48e blk.40` MTP).
//!
//! Covers BOTH language packs:
//!   - JA: `masks_ja_daily` (7.197 GiB, avg 114.0e/L, 48e MTP) + `masks_ja_game` (2.998 GiB, avg 47.1e/L)
//!   - ZH: `masks_zh_daily` (7.167 GiB, avg 112.4e/L, 48e MTP) + `masks_zh_game` (2.956 GiB, avg 46.2e/L)

#![cfg(not(cpu_only))]

use std::fs;
use std::path::Path;
use std::time::Instant;

use wife_infer::dma_pipeline::PleMmapSource;
use wife_infer::grammar::JsonSchemaFsm;
use wife_infer::qwen4_runner::{
    Qwen4GpuRunner, daily_vram_budget_bytes, game_min_free_bytes,
};
use wife_infer::sampler::{SamplerRng, SamplingConfig};
use wife_infer::tokenizer::Qwen4Tokenizer;
use wife_infer::vmm::VmmPool;
use wife_infer::w4m::{ActiveUnionPlan, TaskMaskTable, NUM_TRUNK_LAYERS};


#[derive(serde::Deserialize)]
struct Step2Fixtures {
    prompt_ja: String,
    prompt_zh: String,
}

fn step2_fixture() -> &'static Step2Fixtures {
    static FX: std::sync::OnceLock<Step2Fixtures> = std::sync::OnceLock::new();
    FX.get_or_init(|| {
        serde_json::from_str(include_str!("fixtures/real_35b_step2_nested_masks.json"))
            .expect("parse real_35b_step2_nested_masks fixture")
    })
}

struct PackSpec {
    label: &'static str,
    daily_subdir: &'static str,
    game_subdir: &'static str,
    main_task: &'static str,
    listen_task: &'static str,
    subtitle_task: Option<&'static str>,
    prompt: &'static str,
}

fn packs() -> [PackSpec; 2] {
    let fx = step2_fixture();
    [
        PackSpec {
            label: "JA",
            daily_subdir: "masks_ja_daily",
            game_subdir: "masks_ja_game",
            main_task: "think_ja_in_zh",
            listen_task: "listen_his_zh",
            subtitle_task: Some("subtitle_ja_to_zh"),
            prompt: fx.prompt_ja.as_str(),
        },
        PackSpec {
            label: "ZH",
            daily_subdir: "masks_zh_daily",
            game_subdir: "masks_zh_game",
            main_task: "think_zh_in_zh",
            listen_task: "listen_his_zh",
            subtitle_task: None,
            prompt: fx.prompt_zh.as_str(),
        },
    ]
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn top1(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap()
}

fn load_mask_plan_checked(dir: &Path) -> (ActiveUnionPlan, usize, usize) {
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display())) {
        let p = entry.unwrap().path();
        if p.is_file() && p.to_string_lossy().ends_with(".mask.json") {
            paths.push(p);
        }
    }
    paths.sort();
    assert!(!paths.is_empty(), "no .mask.json files in {}", dir.display());
    let mut tables = Vec::with_capacity(paths.len());
    let mut bias_tables = 0usize;
    for p in paths {
        let t = TaskMaskTable::load(&p).unwrap_or_else(|e| panic!("load {}: {e}", p.display()));
        if t.router_bias.is_some() {
            bias_tables += 1;
        }
        tables.push(t);
    }
    assert_eq!(
        bias_tables,
        tables.len(),
        "every Step 2 mask file in {} must embed router_bias",
        dir.display()
    );
    let plan = ActiveUnionPlan::build(&tables, None).expect("ActiveUnionPlan::build failed");
    let trunk_sum: usize = plan.layer_union_experts[..NUM_TRUNK_LAYERS]
        .iter()
        .map(|v| v.len())
        .sum();
    let mtp_cnt: usize = plan.layer_union_experts[NUM_TRUNK_LAYERS..]
        .iter()
        .map(|v| v.len())
        .sum();
    (plan, trunk_sum, mtp_cnt)
}

fn assert_strict_subset(daily: &ActiveUnionPlan, game: &ActiveUnionPlan, label: &str) {
    for l in 0..NUM_TRUNK_LAYERS {
        let d_set: std::collections::HashSet<u16> =
            daily.layer_union_experts[l].iter().copied().collect();
        for &e in &game.layer_union_experts[l] {
            assert!(
                d_set.contains(&e),
                "[{label}] layer {l} game expert {e} missing from daily union!"
            );
        }
    }
}

fn generate_json_reply(
    runner: &mut Qwen4GpuRunner,
    tok: &Qwen4Tokenizer,
    prompt_ids: &[u32],
    task_name: &str,
) -> (String, usize, bool) {
    let zero_cv = [0.0f32; 16];
    let zero_lr = [0.0f32; 4];
    let vocab = runner.vocab_size();
    let vocab_bytes = tok.vocab_token_bytes(vocab);
    let schema: serde_json::Value = serde_json::from_str(
        r#"{"type":"object","properties":{"reply":{"type":"string"}},"required":["reply"],"additionalProperties":false}"#,
    )
    .unwrap();
    let mut fsm = JsonSchemaFsm::compile(&schema);
    runner.reset_state().unwrap();
    let mut last_row = runner
        .prefill_tokens(prompt_ids, task_name, false, &zero_cv, &zero_lr)
        .expect("JSON prefill failed");
    assert!(last_row.iter().all(|v| v.is_finite()), "NaN/Inf in JSON prefill logits");

    let mut gen_ids = Vec::new();
    let budget = wife_infer::generation_budget(
        wife_infer::RUNAWAY_MAX_TOKENS, runner.seq_pos, runner.context_limit(),
    );
    for _ in 0..budget {
        if fsm.is_complete() {
            break;
        }
        let bitmask = fsm.build_token_bitmask(vocab_bytes, Some(tok.special.im_end));
        let mut best_id = None;
        let mut best_val = f32::NEG_INFINITY;
        for (id, &v) in last_row.iter().enumerate() {
            let allowed = (id >> 6) < bitmask.len() && ((bitmask[id >> 6] >> (id & 63)) & 1) != 0;
            if allowed && v > best_val && v.is_finite() {
                best_val = v;
                best_id = Some(id as u32);
            }
        }
        let next_id = best_id.expect("FSM left no valid tokens!");
        if next_id == tok.special.im_end && fsm.is_complete() {
            break;
        }
        if (next_id as usize) < vocab_bytes.len() {
            assert!(
                fsm.advance_bytes(&vocab_bytes[next_id as usize]),
                "FSM advance failed at tok {next_id}"
            );
        }
        gen_ids.push(next_id);
        if fsm.is_complete() {
            break;
        }
        last_row = runner
            .forward_tokens_graphed(&[next_id], task_name, false, &zero_cv, &zero_lr)
            .expect("JSON decode step failed");
        assert!(last_row.iter().all(|v| v.is_finite()), "NaN/Inf in JSON decode logits");
    }
    let text = tok.decode(&gen_ids);
    let parsed: serde_json::Value = serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("FSM output is not valid JSON: {e}\ntext={text:?}"));
    let reply = parsed
        .get("reply")
        .and_then(|v| v.as_str())
        .unwrap_or_else(|| panic!("missing reply string in {parsed}"));
    assert!(!reply.trim().is_empty(), "empty reply in {text:?}");
    (text, gen_ids.len(), fsm.is_complete())
}

// Reuse a real prefix, replay the suffix, and then sample a typed wire value
// using the device sampler and the same grammar bitmask as the host.
fn verify_prefix_and_wire(
    runner: &mut Qwen4GpuRunner,
    tok: &Qwen4Tokenizer,
    ids: &[u32],
    spec: &PackSpec,
    tier: &str,
) {
    let task = spec.listen_task;
    let cv = [0.0; 16];
    let lora = [0.0; 4];
    let (prefix, tail) = ids.split_at(ids.len() - 8);
    runner.reset_state().unwrap();
    runner.prefill_tokens_noread(prefix, task, false, &cv, &lora).unwrap();
    let cached = runner.capture_snapshot().unwrap();
    let reference = runner.prefill_tokens(tail, task, false, &cv, &lora).unwrap();
    runner.restore_snapshot(&cached).unwrap();
    assert_eq!(runner.seq_pos, prefix.len());
    let start = Instant::now();
    let replay = runner.prefill_tokens(tail, task, false, &cv, &lora).unwrap();
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(runner.seq_pos, ids.len());
    assert!(reference.iter().chain(&replay).all(|v| v.is_finite()));
    let max_error = reference.iter().zip(&replay).map(|(a, b)| (a-b).abs()).fold(0.0f32, f32::max);
    assert_eq!(top1(&reference), top1(&replay));
    assert!(max_error <= 1e-4, "prefix replay error: {max_error}");
    println!("[{} {tier} PREFIX] reused={} suffix={} replay_ms={ms:.3} max_error={max_error:.8}",
             spec.label, prefix.len(), tail.len());

    let schema = serde_json::json!({
        "type": "object", "required": ["time"], "additionalProperties": false,
        "properties": {"time": {"type": "string", "x-wire-format": "local-minute", "minLength": 16, "maxLength": 16}}
    });
    let mut fsm = JsonSchemaFsm::compile(&schema);
    let vocab = tok.vocab_token_bytes(runner.vocab_size());
    let mut rng = SamplerRng::new(1);
    let mut output = Vec::new();
    let sampling = SamplingConfig::greedy();
    let budget = wife_infer::generation_budget(
        wife_infer::RUNAWAY_MAX_TOKENS, runner.seq_pos, runner.context_limit(),
    );
    for _ in 0..budget {
        let allowed = fsm.build_token_bitmask(vocab, Some(tok.special.im_end));
        let next = runner.sample_last_logits_gpu(&sampling, &mut rng, &output, Some(&allowed)).unwrap();
        assert!(fsm.advance_bytes(&vocab[next as usize]));
        output.push(next);
        if fsm.is_complete() {
            break;
        }
        runner.forward_tokens_graphed_noread(&[next], task, false, &cv, &lora).unwrap();
    }
    assert!(fsm.is_complete());
    let raw = tok.decode(&output);
    let value: serde_json::Value = serde_json::from_str(&raw).unwrap();
    assert!(wife_infer::grammar::validate_against_schema(&value, &schema));
    println!("[{} {tier} WIRE] x-wire-format=local-minute tokens={} valid=true", spec.label, output.len());
    runner.reset_state().unwrap();
}

fn verify_pack(spec: &PackSpec, baseline_os_used_mib: f64) {
    let _fx = step2_fixture();
    let Ok(w4m_env) = std::env::var("WIFE_W4M_PATH") else {
        eprintln!("[skip] WIFE_W4M_PATH not set");
        return;
    };
    let Ok(ple_env) = std::env::var("WIFE_PLE_PATH") else {
        eprintln!("[skip] WIFE_PLE_PATH not set");
        return;
    };
    let Ok(step2_env) = std::env::var("WIFE_STEP2_DIR") else {
        eprintln!("[skip] WIFE_STEP2_DIR not set");
        return;
    };
    let w4m_path = Path::new(&w4m_env);
    let ple_path = Path::new(&ple_env);
    let daily_dir = Path::new(&step2_env).join(spec.daily_subdir);
    let game_dir = Path::new(&step2_env).join(spec.game_subdir);

    println!("\n========================================================================");
    println!("[{}] Step 2 Nested Mask Verification: {} superset of {}", spec.label, spec.daily_subdir, spec.game_subdir);
    println!("========================================================================");

    let (daily_plan, daily_trunk_e, daily_mtp_e) = load_mask_plan_checked(&daily_dir);
    let (game_plan, game_trunk_e, game_mtp_e) = load_mask_plan_checked(&game_dir);
    assert_strict_subset(&daily_plan, &game_plan, spec.label);
    assert_eq!(daily_mtp_e, 48, "[{}] Daily must keep 48e blk.40 MTP", spec.label);
    assert_eq!(game_mtp_e, 48, "[{}] Game must declare 48e blk.40 MTP", spec.label);
    assert!(daily_plan.task_bitmasks.contains_key(&wife_infer::w4m::TaskId(spec.main_task.to_string())));
    assert!(daily_plan.task_bitmasks.contains_key(&wife_infer::w4m::TaskId(spec.listen_task.to_string())));
    if let Some(sub) = spec.subtitle_task {
        assert!(daily_plan.task_bitmasks.contains_key(&wife_infer::w4m::TaskId(sub.to_string())));
    }
    println!(
        "[{} MASKS] Daily: tasks={} trunk={daily_trunk_e}e ({:.1}e/L) mtp={daily_mtp_e}e | Game: tasks={} trunk={game_trunk_e}e ({:.1}e/L) mtp={game_mtp_e}e | strict_subset=OK | router_bias=ALL",
        spec.label,
        daily_plan.task_bitmasks.len(),
        daily_trunk_e as f64 / NUM_TRUNK_LAYERS as f64,
        game_plan.task_bitmasks.len(),
        game_trunk_e as f64 / NUM_TRUNK_LAYERS as f64,
    );

    let t_load = Instant::now();
    println!("[{} LOADING]", spec.label);
    let mut runner = Qwen4GpuRunner::load_from_w4m_with_game_plan(
        w4m_path,
        Some(ple_path),
        &daily_plan,
        Some(&game_plan),
        None,
        &[],
        131_072,
    )
    .unwrap_or_else(|e| panic!("[{}] load_from_w4m_with_game_plan failed: {e}", spec.label));
    let load_s = t_load.elapsed().as_secs_f64();

    let vt_daily = runner.vram_telemetry().unwrap();
    let d_used_mib = vt_daily.cuda_used_bytes as f64 / 1048576.0;
    let d_free_mib = vt_daily.cuda_free_bytes as f64 / 1048576.0;
    let d_exp_mib = vt_daily.expert_vram_mapped_bytes as f64 / 1048576.0;
    let d_kv_mib = vt_daily.kv_vram_mapped_bytes as f64 / 1048576.0;
    println!(
        "[{} DAILY LOAD] {load_s:.2}s | used={d_used_mib:.1} MiB free={d_free_mib:.1} MiB total={:.1} MiB | experts_vram={d_exp_mib:.1} MiB ({}/{}) | kv_vram={d_kv_mib:.1} MiB | router_bias={} B",
        spec.label,
        vt_daily.cuda_total_bytes as f64 / 1048576.0,
        vt_daily.vram_resident_experts,
        vt_daily.total_union_experts,
        vt_daily.router_bias_bytes,
    );
    let d_budget_mib = daily_vram_budget_bytes(vt_daily.cuda_total_bytes) as f64 / 1048576.0;
    assert!(
        d_used_mib <= d_budget_mib,
        "[{}] Daily VRAM exceeded budget: {d_used_mib:.1} > {d_budget_mib:.1} MiB",
        spec.label
    );
    assert!(d_kv_mib <= 400.0, "[{}] Daily initial KV exceeded 400 MiB: {d_kv_mib:.1}", spec.label);
    assert!(vt_daily.router_bias_bytes >= 20_480 * daily_plan.task_bitmasks.len(), "[{}] Daily router_bias missing or too small: {}", spec.label, vt_daily.router_bias_bytes);
    assert_eq!(
        vt_daily.vram_resident_experts, vt_daily.total_union_experts,
        "[{}] Daily must keep 100% of union experts (incl. 48e MTP) resident in VRAM!",
        spec.label
    );

    println!("[{} COMPUTE]", spec.label);
    let tok = Qwen4Tokenizer::load(runner.tokenizer_config_json()).expect("tokenizer load failed");
    let prompt_ids = tok.encode(spec.prompt);
    let zero_cv = [0.0f32; 16];
    let zero_lr = [0.0f32; 4];

    // 512-token Prefill Tensor Core benchmark (with embedded FP16 router_bias active!)
    let mut pids_512 = Vec::with_capacity(512);
    while pids_512.len() < 512 {
        let take = (512 - pids_512.len()).min(prompt_ids.len());
        pids_512.extend_from_slice(&prompt_ids[..take]);
    }
    runner.reset_state().unwrap();
    runner
        .prefill_tokens_noread(&pids_512, spec.main_task, false, &zero_cv, &zero_lr)
        .expect("prefill 512 warmup failed");
    runner.reset_state().unwrap();
    let t_pf512 = Instant::now();
    runner
        .prefill_tokens_noread(&pids_512, spec.main_task, false, &zero_cv, &zero_lr)
        .expect("prefill 512 bench failed");
    let pf512_ms = t_pf512.elapsed().as_secs_f64() * 1000.0;
    let pf512_tps = 512.0 / (pf512_ms / 1000.0);
    println!("[{} DAILY PREFILL 512] {pf512_ms:.2} ms ({pf512_tps:.1} tok/s)", spec.label);

    // Prefill real effort="off" prompt
    runner.reset_state().unwrap();
    verify_prefix_and_wire(&mut runner, &tok, &pids_512, spec, "DAILY");
    // Exercise real isolated KV growth past the old fixed branch capacity.
    // The main prefix and its graph addresses must survive both exit paths.
    println!("[{} AUX COMPUTE]", spec.label);
    let grow_start = Instant::now();
    let long_prompt: Vec<_> = pids_512.iter().copied().cycle().take(4352).collect();
    let before = runner.seq_pos;
    assert_eq!(runner.branch_kv_mapped_bytes(), 0);
    runner.with_branch(true, |branch| {
        assert!(branch.context_limit() > long_prompt.len() + wife_infer::RUNAWAY_MAX_TOKENS);
        branch.prefill_tokens_noread(&long_prompt[..512], spec.listen_task, false, &zero_cv, &zero_lr)?;
        let initial = branch.branch_kv_mapped_bytes();
        let values = branch.prefill_tokens(&long_prompt[512..], spec.listen_task, false, &zero_cv, &zero_lr)?;
        assert_eq!(branch.seq_pos, long_prompt.len());
        assert!(values.iter().all(|value| value.is_finite()));
        let grown = branch.branch_kv_mapped_bytes();
        assert!(initial > 0 && grown > initial);
        println!("[{} AUX GROWTH] prompt={} initial_bytes={initial} grown_bytes={grown} elapsed_ms={:.1}",
                 spec.label, branch.seq_pos, grow_start.elapsed().as_secs_f64() * 1000.0);
        Ok(())
    }).unwrap();
    assert_eq!(runner.seq_pos, before);
    assert_eq!(runner.branch_kv_mapped_bytes(), 0);
    let aborted: anyhow::Result<()> = runner.with_branch(true, |branch| {
        branch.prefill_tokens_noread(&pids_512, spec.listen_task, false, &zero_cv, &zero_lr)?;
        anyhow::bail!("test branch cancellation")
    });
    assert!(aborted.is_err());
    assert_eq!(runner.branch_kv_mapped_bytes(), 0);
    let pf_logits = runner
        .prefill_tokens(&prompt_ids, spec.main_task, false, &zero_cv, &zero_lr)
        .expect("prompt prefill failed");
    assert!(pf_logits.iter().all(|v| v.is_finite()), "[{}] NaN/Inf in prefill logits", spec.label);
    let first_tok = top1(&pf_logits);
    let snap_pf = runner.capture_snapshot().unwrap();

    // Isolated subtitle_ja_to_zh branch check (verify main logits untouched & 0 recapture on 2nd call!)
    if let Some(sub_task) = spec.subtitle_task {
        let seq_before = runner.seq_pos;
        let ref_main = runner
            .forward_tokens_graphed(&[first_tok], spec.main_task, false, &zero_cv, &zero_lr)
            .unwrap();
        runner.restore_snapshot(&snap_pf).unwrap();

        let cap0 = runner.graph_capture_count;
        let t_sub1 = Instant::now();
        runner
            .with_branch(true, |r| {
                let _ = r.forward_tokens_graphed_noread(&[first_tok], sub_task, false, &zero_cv, &zero_lr)?;
                Ok(())
            })
            .expect("subtitle isolated call 1 failed");
        let sub1_ms = t_sub1.elapsed().as_secs_f64() * 1000.0;
        let cap1 = runner.graph_capture_count;
        let t_sub2 = Instant::now();
        runner
            .with_branch(true, |r| {
                let _ = r.forward_tokens_graphed_noread(&[first_tok], sub_task, false, &zero_cv, &zero_lr)?;
                Ok(())
            })
            .expect("subtitle isolated call 2 failed");
        let sub2_ms = t_sub2.elapsed().as_secs_f64() * 1000.0;
        let cap2 = runner.graph_capture_count;
        assert_eq!(cap1, cap2, "[{}] 2nd subtitle isolated call must not recapture Graph!", spec.label);
        assert_eq!(runner.seq_pos, seq_before, "[{}] subtitle isolated call mutated main seq_pos!", spec.label);

        let after_main = runner
            .forward_tokens_graphed(&[first_tok], spec.main_task, false, &zero_cv, &zero_lr)
            .unwrap();
        let sub_cos = cosine_sim(&ref_main, &after_main);
        let sub_diff = ref_main
            .iter()
            .zip(&after_main)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "[{} SUBTITLE ISO] call1={sub1_ms:.1} ms (cap {cap0}->{cap1}) | call2={sub2_ms:.1} ms (cap {cap1}->{cap2}) | main_logits_cos={sub_cos:.8} max_abs_diff={sub_diff:.6}",
            spec.label
        );
        assert!(sub_cos >= 0.999999 && sub_diff <= 1e-4, "[{}] subtitle isolated branch perturbed main logits!", spec.label);
        runner.restore_snapshot(&snap_pf).unwrap();
    }

    // Daily M=1 Decode (32 tok) + 0-miss check via profile_decode_step
    let greedy_cfg = SamplingConfig::greedy();
    let mut rng = SamplerRng::new(1);
    let _ = runner
        .forward_tokens_graphed_sample(&[first_tok], spec.main_task, false, &zero_cv, &zero_lr, &greedy_cfg, &mut rng, &[], None)
        .unwrap();
    runner.restore_snapshot(&snap_pf).unwrap();

    let mut m1_tokens = Vec::with_capacity(32);
    let mut cur = first_tok;
    let t_m1 = Instant::now();
    for _ in 0..32 {
        m1_tokens.push(cur);
        cur = runner
            .forward_tokens_graphed_sample(&[cur], spec.main_task, false, &zero_cv, &zero_lr, &greedy_cfg, &mut rng, &[], None)
            .unwrap();
    }
    let m1_ms = t_m1.elapsed().as_secs_f64() * 1000.0;
    let m1_tps = 32.0 / (m1_ms / 1000.0);

    let snap_dp = runner.capture_snapshot().unwrap();
    let p_daily = runner.profile_decode_step(cur, spec.main_task).unwrap();
    assert_eq!(runner.branch_kv_mapped_bytes(), 0);
    let p_daily_sum = p_daily.embed_ms + p_daily.ple_ms + p_daily.hc_ms + p_daily.gdn_ms + p_daily.qsa_ms + p_daily.router_ms + p_daily.moe_ms + p_daily.lm_head_ms;
    let p_daily_total = p_daily.moe_vram_hits + p_daily.moe_host_misses;
    println!(
        "[{} DAILY DECODE M=1] 32 tok in {m1_ms:.2} ms ({m1_tps:.2} tok/s wall, {:.2} ms/tok) | gpu_sum={p_daily_sum:.2} ms ({:.2} tok/s) | hits={}/{p_daily_total} (misses={}) | rtr={:.2} moe={:.2} hc={:.2} gdn={:.2} qsa={:.2} lm={:.2}",
        spec.label,
        m1_ms / 32.0,
        1000.0 / p_daily_sum.max(1e-6),
        p_daily.moe_vram_hits,
        p_daily.moe_host_misses,
        p_daily.router_ms,
        p_daily.moe_ms,
        p_daily.hc_ms,
        p_daily.gdn_ms,
        p_daily.qsa_ms,
        p_daily.lm_head_ms,
    );
    assert_eq!(p_daily.moe_host_misses, 0, "[{}] Daily Mode had {} cold misses!", spec.label, p_daily.moe_host_misses);
    runner.restore_snapshot(&snap_dp).unwrap();

    // Daily blk.40 M=2 MTP speculative benchmark on real target-language JSON
    runner.restore_snapshot(&snap_pf).unwrap();
    let warm_draft = runner.mtp_draft_next_token(first_tok, spec.main_task).expect("MTP draft warmup failed");
    let _ = runner.mtp_verify_step_gpu(&[first_tok, warm_draft], spec.main_task, false, &zero_cv, &zero_lr).expect("MTP verify warmup failed");
    runner.restore_snapshot(&snap_pf).unwrap();

    let mut mtp_tokens = Vec::with_capacity(32);
    let mut cm = first_tok;
    let mut drafts = 0usize;
    let mut accepted_n = 0usize;
    let mut rejects = 0usize;
    let mut draft_ms_sum = 0.0f64;
    let mut ver_acc_ms_sum = 0.0f64;
    let mut ver_rej_ms_sum = 0.0f64;
    let t_mtp = Instant::now();
    while mtp_tokens.len() < 32 {
        mtp_tokens.push(cm);
        if mtp_tokens.len() >= 32 {
            break;
        }
        let td = Instant::now();
        let d_tok = runner.mtp_draft_next_token(cm, spec.main_task).unwrap();
        draft_ms_sum += td.elapsed().as_secs_f64() * 1000.0;
        drafts += 1;
        let tv = Instant::now();
        let (acc, nxt, rej) = runner
            .mtp_verify_step_gpu(&[cm, d_tok], spec.main_task, false, &zero_cv, &zero_lr)
            .unwrap();
        let v_ms = tv.elapsed().as_secs_f64() * 1000.0;
        if rej {
            rejects += 1;
            ver_rej_ms_sum += v_ms;
        } else if acc.len() == 2 {
            accepted_n += 1;
            ver_acc_ms_sum += v_ms;
            mtp_tokens.push(d_tok);
        }
        cm = nxt;
    }
    let mtp_ms = t_mtp.elapsed().as_secs_f64() * 1000.0;
    let mtp_tps = mtp_tokens.len() as f64 / (mtp_ms / 1000.0);
    let acc_pct = 100.0 * accepted_n as f64 / drafts.max(1) as f64;
    let avg_draft_ms = draft_ms_sum / drafts.max(1) as f64;
    let avg_vacc_ms = ver_acc_ms_sum / accepted_n.max(1) as f64;
    let avg_vrej_ms = ver_rej_ms_sum / rejects.max(1) as f64;
    let mut exact_prefix = 0usize;
    for (a, b) in mtp_tokens.iter().zip(&m1_tokens) {
        if a == b { exact_prefix += 1; } else { break; }
    }
    println!(
        "[{} DAILY MTP M=2] 32 tok in {mtp_ms:.2} ms ({mtp_tps:.2} tok/s, {:.2} ms/tok) | speedup={:.2}x | drafts={drafts} accepted={accepted_n} ({acc_pct:.1}%) rejects={rejects} avg_draft={avg_draft_ms:.2} ms avg_vacc={avg_vacc_ms:.2} ms avg_vrej={avg_vrej_ms:.2} ms | exact_prefix={exact_prefix}/32",
        spec.label,
        mtp_ms / 32.0,
        mtp_tps / m1_tps,
    );
    // Fixed-work timing can decode beyond a real turn boundary. Compare
    // against the host stop condition without changing the measured loop.
    let live_len = |ids: &[u32]| ids.iter().position(|&t| t == tok.special.im_end || t == tok.special.ple_eos)
        .map_or(ids.len(), |pos| pos + 1);
    println!("[{} MTP BOUNDARY] m1={} mtp={} common={exact_prefix}", spec.label,
             live_len(&m1_tokens), live_len(&mtp_tokens));
    assert_eq!(live_len(&m1_tokens), live_len(&mtp_tokens), "different live stop boundaries");
    assert!(exact_prefix >= live_len(&m1_tokens), "MTP diverged before the first stop");
    if exact_prefix < 32 {
        println!(
            "[{} MTP DIFF] pos={exact_prefix} m1={:?} ({:?}) vs mtp={:?} ({:?})",
            spec.label,
            m1_tokens.get(exact_prefix),
            m1_tokens.get(exact_prefix).map(|&t| tok.decode(&[t])),
            mtp_tokens.get(exact_prefix),
            mtp_tokens.get(exact_prefix).map(|&t| tok.decode(&[t])),
        );
    }

    // Zero-replay post-row-0 forced_reject rollback check vs M=1 reference
    runner.restore_snapshot(&snap_pf).unwrap();
    let _ = runner.forward_tokens_graphed_noread(&[first_tok], spec.main_task, false, &zero_cv, &zero_lr).unwrap();
    let ref_after_rej = runner.forward_tokens_graphed(&[760], spec.main_task, false, &zero_cv, &zero_lr).unwrap();
    runner.restore_snapshot(&snap_pf).unwrap();
    let (_acc, _log_rej, was_rej) = runner
        .mtp_verify_with_pending_replay(&[first_tok, 123], spec.main_task, false, &zero_cv, &zero_lr, Some(1))
        .expect("forced_reject post-row-0 rollback failed");
    assert!(was_rej);
    let pp_after_rej = runner.forward_tokens_graphed(&[760], spec.main_task, false, &zero_cv, &zero_lr).unwrap();
    let pp_cos = cosine_sim(&ref_after_rej, &pp_after_rej);
    let pp_diff = ref_after_rej.iter().zip(&pp_after_rej).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("[{} ZERO-REPLAY ROLLBACK] forced_reject cos={pp_cos:.8} max_abs_diff={pp_diff:.6}", spec.label);
    assert!(pp_cos >= 0.999999 && pp_diff <= 1e-4, "[{}] post-row-0 rollback mismatch: cos={pp_cos} max_abs_diff={pp_diff}", spec.label);

    // Daily Verbatim JSON output under JsonSchemaFsm (effort="off")
    let (daily_json, daily_gen_n, daily_ok) =
        generate_json_reply(&mut runner, &tok, &prompt_ids, spec.main_task);
    println!("[{} DAILY JSON] ({daily_gen_n} tok, complete={daily_ok}): {daily_json}", spec.label);
    assert!(daily_ok);

    // =========================================================================
    // Nested Game Mode (0-miss resident, 0 PCIe DMA, embedded FP16 router_bias)
    // =========================================================================
    let t_sw_game = Instant::now();
    runner.set_game(true).expect("Daily -> Game switch failed");
    let sw_game_ms = t_sw_game.elapsed().as_secs_f64() * 1000.0;
    let vt_game = runner.vram_telemetry().unwrap();
    let g_used_mib = vt_game.cuda_used_bytes as f64 / 1048576.0;
    let g_free_mib = vt_game.cuda_free_bytes as f64 / 1048576.0;
    let g_exp_mib = vt_game.expert_vram_mapped_bytes as f64 / 1048576.0;
    let g_kv_mib = vt_game.kv_vram_mapped_bytes as f64 / 1048576.0;
    let wife_used_mib = (g_used_mib - baseline_os_used_mib).max(0.0);
    let clean_free_mib = (vt_game.cuda_total_bytes as f64 / 1048576.0) - wife_used_mib;
    println!(
        "[{} GAME SWITCH] Daily->Game in {sw_game_ms:.1} ms | nested_resident={} | cuMemGetInfo used={g_used_mib:.1} MiB free={g_free_mib:.1} MiB | wife_only={wife_used_mib:.1} MiB clean_free={clean_free_mib:.1} MiB | experts_vram={g_exp_mib:.1} MiB ({}/{}) | kv_vram={g_kv_mib:.1} MiB | router_bias={} B",
        spec.label,
        vt_game.nested_game_resident,
        vt_game.vram_resident_experts,
        game_trunk_e,
        vt_game.router_bias_bytes,
    );
    assert!(vt_game.nested_game_resident, "[{}] Game Mode must activate zero-miss nested resident path!", spec.label);
    assert!(vt_game.vram_resident_experts >= game_trunk_e, "[{}] Game Mode must keep ALL {game_trunk_e} nested trunk experts resident (got {})!", spec.label, vt_game.vram_resident_experts);
    assert!(g_exp_mib <= 3076.0, "[{}] Game expert pool exceeded 3.0 GiB (+4 MiB align): {g_exp_mib:.1} MiB", spec.label);
    assert!(vt_game.router_bias_bytes >= 20_480 * game_plan.task_bitmasks.len(), "[{}] Game router_bias missing!", spec.label);
    assert!(sw_game_ms <= 100.0, "[{}] Daily->Game switch exceeded 100 ms: {sw_game_ms:.1} ms", spec.label);
    let game_min_free_mib = game_min_free_bytes(vt_game.cuda_total_bytes) as f64 / 1048576.0;
    if g_free_mib < game_min_free_mib {
        println!(
            "[{} GAME VRAM NOTE] system free={g_free_mib:.1} MiB < {game_min_free_mib:.1} MiB (desktop OS/apps baseline={baseline_os_used_mib:.1} MiB; Wife-only={wife_used_mib:.1} MiB -> clean-GPU free={clean_free_mib:.1} MiB)",
            spec.label
        );
    }

    // Game Verbatim JSON + Decode benchmark
    let (game_json, game_gen_n, game_ok) =
        generate_json_reply(&mut runner, &tok, &prompt_ids, spec.main_task);
    println!("[{} GAME JSON] ({game_gen_n} tok, complete={game_ok}): {game_json}", spec.label);
    assert!(game_ok);

    runner.reset_state().unwrap();
    verify_prefix_and_wire(&mut runner, &tok, &pids_512, spec, "GAME");
    let g_pf = runner
        .prefill_tokens(&prompt_ids, spec.main_task, false, &zero_cv, &zero_lr)
        .unwrap();
    let g_first = top1(&g_pf);
    let snap_gpf = runner.capture_snapshot().unwrap();
    let _ = runner
        .forward_tokens_graphed_sample(&[g_first], spec.main_task, false, &zero_cv, &zero_lr, &greedy_cfg, &mut rng, &[], None)
        .unwrap();
    runner.restore_snapshot(&snap_gpf).unwrap();

    let mut g_cur = g_first;
    let t_gdec = Instant::now();
    for _ in 0..32 {
        g_cur = runner
            .forward_tokens_graphed_sample(&[g_cur], spec.main_task, false, &zero_cv, &zero_lr, &greedy_cfg, &mut rng, &[], None)
            .unwrap();
    }
    let g_dec_ms = t_gdec.elapsed().as_secs_f64() * 1000.0;
    let g_dec_tps = 32.0 / (g_dec_ms / 1000.0);
    let (dma_stats, timeouts) = runner.game_dma_stats();
    let p_game = runner.profile_decode_step(g_cur, spec.main_task).unwrap();
    assert_eq!(runner.branch_kv_mapped_bytes(), 0);
    let p_game_sum = p_game.embed_ms + p_game.ple_ms + p_game.hc_ms + p_game.gdn_ms + p_game.qsa_ms + p_game.router_ms + p_game.moe_ms + p_game.lm_head_ms;
    let p_game_total = p_game.moe_vram_hits + p_game.moe_host_misses;
    println!(
        "[{} GAME DECODE M=1] 32 tok in {g_dec_ms:.2} ms ({g_dec_tps:.2} tok/s wall, {:.2} ms/tok) | gpu_sum={p_game_sum:.2} ms ({:.2} tok/s) | hits={}/{p_game_total} (misses={}) | DMA batches={} slabs={} timeouts={timeouts}",
        spec.label,
        g_dec_ms / 32.0,
        1000.0 / p_game_sum.max(1e-6),
        p_game.moe_vram_hits,
        p_game.moe_host_misses,
        dma_stats.promote_batches,
        dma_stats.promote_slabs,
    );
    assert_eq!(p_game.moe_host_misses, 0, "[{}] Game Mode had {} cold misses!", spec.label, p_game.moe_host_misses);
    assert_eq!(dma_stats.promote_batches, 0, "[{}] Game Mode must have 0 PCIe DMA batches!", spec.label);
    assert_eq!(dma_stats.promote_slabs, 0, "[{}] Game Mode must have 0 PCIe DMA slabs!", spec.label);
    assert_eq!(timeouts, 0, "[{}] Game Mode had {timeouts} DMA timeouts!", spec.label);

    // Restore Game -> Daily
    let t_restore = Instant::now();
    runner.set_game(false).expect("Game -> Daily restore failed");
    let restore_ms = t_restore.elapsed().as_secs_f64() * 1000.0;
    let vt_back = runner.vram_telemetry().unwrap();
    let p_back = runner.profile_decode_step(g_first, spec.main_task).unwrap();
    println!(
        "[{} DAILY RESTORE] Game->Daily in {restore_ms:.1} ms | used={:.1} MiB free={:.1} MiB | nested_resident={} | experts={}/{} | router_bias={} B | misses={}",
        spec.label,
        vt_back.cuda_used_bytes as f64 / 1048576.0,
        vt_back.cuda_free_bytes as f64 / 1048576.0,
        vt_back.nested_game_resident,
        vt_back.vram_resident_experts,
        vt_back.total_union_experts,
        vt_back.router_bias_bytes,
        p_back.moe_host_misses,
    );
    assert!(!vt_back.nested_game_resident);
    assert_eq!(vt_back.vram_resident_experts, vt_back.total_union_experts);
    assert_eq!(p_back.moe_host_misses, 0);
    assert!(vt_back.cuda_used_bytes <= daily_vram_budget_bytes(vt_back.cuda_total_bytes));
}

#[test]
#[ignore = "Requires real RTX 4070 Ti SUPER GPU, qwen4-wife-official.w4m, GGUF Q8_0 PLE, and Step 2 nested masks"]
fn real_35b_step2_nested_masks_ja_and_zh() {
    let _g = wife_infer::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(ple_env) = std::env::var("WIFE_PLE_PATH") else {
        eprintln!("[skip] WIFE_PLE_PATH not set");
        return;
    };
    if std::env::var("WIFE_W4M_PATH").is_err() || std::env::var("WIFE_STEP2_DIR").is_err() {
        eprintln!("[skip] WIFE_W4M_PATH or WIFE_STEP2_DIR not set");
        return;
    }
    let ple = PleMmapSource::open_companion(Path::new(&ple_env)).expect("PLE mmap failed");
    println!(
        "[PLE] GGUF mmap OK: offset={} B, len={} B ({:.2} GiB)",
        ple.base_offset(),
        ple.byte_len(),
        ple.byte_len() as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    drop(ple);

    wife_infer::cuda_ffi::init_cuda_device(0).expect("init_cuda_device failed");
    let (free0, total0) = VmmPool::query_vram_info().expect("cuMemGetInfo failed");
    let baseline_os_used_mib = (total0 - free0) as f64 / 1048576.0;
    println!(
        "[GPU BASELINE] total={:.1} MiB | OS/desktop used={baseline_os_used_mib:.1} MiB | free={:.1} MiB",
        total0 as f64 / 1048576.0,
        free0 as f64 / 1048576.0,
    );

    for spec in &packs() {
        verify_pack(spec, baseline_os_used_mib);
    }
}
