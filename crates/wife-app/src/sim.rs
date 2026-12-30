//! `Wife.exe sim` deterministic Sense-layer NDJSON simulator subcommand.
//!
//! Wires CLI flags straight into `wife_services::sim::SenseSimDriver`, reading
//! line-delimited JSON commands from `--script <path>` or `stdin` and streaming
//! line-delimited JSON responses to `stdout`.

use std::fs::File;
use std::io::{self, BufReader, BufWriter};
use std::path::PathBuf;

use anyhow::{anyhow, Context, Result};
use clap::{Args, ValueEnum};
use wife_core::home::AppHome;
use wife_i18n::Lang;
use wife_services::bootstrap::default_manifest_path;
use wife_services::sim::{
    ContrastTokenPair, SenseSimDriver, SimDriverOptions, SimMode, WhiteboxTraceConfig,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliSimMode {
    Daily,
    Game,
}

impl From<CliSimMode> for SimMode {
    fn from(value: CliSimMode) -> Self {
        match value {
            CliSimMode::Daily => SimMode::Daily,
            CliSimMode::Game => SimMode::Game,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliLang {
    Zh,
    En,
    Ja,
}

impl From<CliLang> for Lang {
    fn from(value: CliLang) -> Self {
        match value {
            CliLang::Zh => Lang::Zh,
            CliLang::En => Lang::En,
            CliLang::Ja => Lang::Ja,
        }
    }
}

#[derive(Debug, Clone, Args)]
pub struct SimArgs {
    /// Runtime VRAM/context profile (`daily` or `game`).
    #[arg(long, value_enum, default_value_t = CliSimMode::Daily)]
    pub mode: CliSimMode,

    /// Disable MoE expert masks when running with a live brain kernel.
    #[arg(long)]
    pub unmasked: bool,

    /// Write router-stats JSON dump to this path when simulation ends.
    #[arg(long)]
    pub dump_router_stats: Option<PathBuf>,

    /// Write white-box internal-state NDJSON telemetry to this path (disabled = zero overhead).
    #[arg(long)]
    pub trace_internal: Option<PathBuf>,

    /// Optional JSON concept-direction bank path for white-box cosine projections.
    #[arg(long)]
    pub trace_concepts: Option<PathBuf>,

    /// Optional comma-separated layer indices for Logit Lens & DLA (empty = all layers).
    #[arg(long, value_delimiter = ',')]
    pub trace_layers: Vec<usize>,

    /// Top-k tokens retained per Logit Lens layer when `--trace-internal` is enabled.
    #[arg(long, default_value_t = 5)]
    pub trace_top_k: usize,

    /// Capture every N-th decode step when `--trace-internal` is enabled.
    #[arg(long, default_value_t = 1)]
    pub trace_step_stride: usize,

    /// Optional contrast token pair `label:pos_id:neg_id` for DLA (repeatable).
    #[arg(long = "trace-contrast")]
    pub trace_contrasts: Vec<String>,

    /// Assemble slots and prompts deterministically without loading a GPU brain.
    #[arg(long)]
    pub render_only: bool,

    /// Deterministic PRNG seed used by the simulator.
    #[arg(long, default_value_t = 2026_1224)]
    pub seed: u64,

    /// Optional override directory containing locale TOML files.
    #[arg(long)]
    pub locales_dir: Option<PathBuf>,

    /// Optional NDJSON script file path (reads from stdin when omitted).
    #[arg(long)]
    pub script: Option<PathBuf>,

    /// Optional brain manifest path (resolved from AppHome when omitted and not --render-only).
    #[arg(long)]
    pub manifest: Option<PathBuf>,

    /// User/UI language used for prompt projection and subtitles (`zh`, `en`, `ja`).
    #[arg(long, value_enum, default_value_t = CliLang::Zh)]
    pub his_lang: CliLang,

    /// Disable thinking tokens during brain decode.
    #[arg(long)]
    pub no_think: bool,
}

pub fn run_sim(home: &AppHome, args: SimArgs) -> Result<()> {
    let trace_internal = build_whitebox_trace_config(&args)?;

    let manifest_path = if args.render_only {
        args.manifest
    } else if let Some(path) = args.manifest {
        Some(path)
    } else {
        Some(default_manifest_path(home)?)
    };

    let options = SimDriverOptions {
        mode: args.mode.into(),
        unmasked: args.unmasked,
        dump_router_stats: args.dump_router_stats,
        trace_internal,
        render_only: args.render_only,
        his_lang: args.his_lang.into(),
        seed: args.seed,
        think: !args.no_think,
        manifest_path,
        home_dir: None,
        locales_dir: args.locales_dir,
        ..SimDriverOptions::default()
    };

    let mut driver = SenseSimDriver::new(options)?;
    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());

    match args.script {
        Some(script_path) => {
            let file = File::open(&script_path)
                .with_context(|| format!("failed to open sim script {}", script_path.display()))?;
            let reader = BufReader::new(file);
            let _ = driver.run_ndjson(reader, &mut writer)?;
        }
        None => {
            let stdin = io::stdin();
            let reader = stdin.lock();
            let _ = driver.run_ndjson(reader, &mut writer)?;
        }
    }
    Ok(())
}

fn parse_contrast_pair(raw: &str) -> Result<ContrastTokenPair> {
    let mut parts = raw.split(':');
    let label = parts
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("invalid --trace-contrast '{raw}': expected label:pos_id:neg_id"))?;
    let pos_raw = parts
        .next()
        .ok_or_else(|| anyhow!("invalid --trace-contrast '{raw}': missing positive token id"))?;
    let neg_raw = parts
        .next()
        .ok_or_else(|| anyhow!("invalid --trace-contrast '{raw}': missing negative token id"))?;
    if parts.next().is_some() {
        return Err(anyhow!(
            "invalid --trace-contrast '{raw}': too many ':' separators"
        ));
    }
    let positive_token_id: u32 = pos_raw
        .trim()
        .parse()
        .with_context(|| format!("invalid positive token id in '{raw}'"))?;
    let negative_token_id: u32 = neg_raw
        .trim()
        .parse()
        .with_context(|| format!("invalid negative token id in '{raw}'"))?;
    Ok(ContrastTokenPair {
        label: label.to_string(),
        positive_token_id,
        negative_token_id,
    })
}

fn build_whitebox_trace_config(args: &SimArgs) -> Result<Option<WhiteboxTraceConfig>> {
    let Some(ref path) = args.trace_internal else {
        return Ok(None);
    };
    let mut contrast_pairs = Vec::with_capacity(args.trace_contrasts.len());
    for raw in &args.trace_contrasts {
        contrast_pairs.push(parse_contrast_pair(raw)?);
    }
    let cfg = WhiteboxTraceConfig {
        output_path: path.clone(),
        layers: args.trace_layers.clone(),
        logit_lens_top_k: args.trace_top_k,
        step_stride: args.trace_step_stride,
        contrast_pairs,
        concept_bank_path: args.trace_concepts.clone(),
        concept_directions: Vec::new(),
    };
    cfg.validate()?;
    Ok(Some(cfg))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Debug, Parser)]
    struct TestCli {
        #[command(flatten)]
        sim: SimArgs,
    }

    #[test]
    fn cli_trace_internal_disabled_by_default_zero_overhead() -> Result<()> {
        let parsed = TestCli::try_parse_from(["wife-sim", "--render-only"])?;
        assert!(parsed.sim.trace_internal.is_none());
        let cfg = build_whitebox_trace_config(&parsed.sim)?;
        assert!(cfg.is_none());
        Ok(())
    }

    #[test]
    fn cli_trace_internal_parses_all_whitebox_flags() -> Result<()> {
        let parsed = TestCli::try_parse_from([
            "wife-sim",
            "--trace-internal",
            "trace_out.ndjson",
            "--trace-concepts",
            "concepts.json",
            "--trace-layers",
            "0,24,38,39",
            "--trace-top-k",
            "8",
            "--trace-step-stride",
            "2",
            "--trace-contrast",
            "ja_vs_cn:101:202",
            "--trace-contrast",
            "devotion_vs_refusal:303:404",
        ])?;
        let cfg = build_whitebox_trace_config(&parsed.sim)?.expect("trace config armed");
        assert_eq!(cfg.output_path, PathBuf::from("trace_out.ndjson"));
        assert_eq!(cfg.concept_bank_path, Some(PathBuf::from("concepts.json")));
        assert_eq!(cfg.layers, vec![0, 24, 38, 39]);
        assert_eq!(cfg.logit_lens_top_k, 8);
        assert_eq!(cfg.step_stride, 2);
        assert_eq!(cfg.contrast_pairs.len(), 2);
        assert_eq!(cfg.contrast_pairs[0].label, "ja_vs_cn");
        assert_eq!(cfg.contrast_pairs[0].positive_token_id, 101);
        assert_eq!(cfg.contrast_pairs[0].negative_token_id, 202);
        assert_eq!(cfg.contrast_pairs[1].label, "devotion_vs_refusal");
        Ok(())
    }

    #[test]
    fn cli_trace_contrast_rejects_malformed_spec() {
        assert!(parse_contrast_pair("missing_neg:123").is_err());
        assert!(parse_contrast_pair(":123:456").is_err());
        assert!(parse_contrast_pair("lbl:abc:456").is_err());
        assert!(parse_contrast_pair("lbl:1:2:3").is_err());
    }
}
