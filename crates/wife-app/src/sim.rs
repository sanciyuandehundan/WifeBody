//! `Wife.exe sim` deterministic Sense-layer NDJSON simulator subcommand.
//!
//! Wires CLI flags straight into `wife_services::sim::SenseSimDriver`, reading
//! line-delimited JSON commands from `--script <path>` or `stdin` and streaming
//! line-delimited JSON responses to `stdout`.

use std::fs::File;
use std::io::{self, BufReader, BufWriter};
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Args, ValueEnum};
use wife_core::home::AppHome;
use wife_i18n::Lang;
use wife_services::bootstrap::default_manifest_path;
use wife_services::sim::{SenseSimDriver, SimDriverOptions, SimMode};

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
