//! Deterministic fused Top-K / Top-P / Temperature / DRY sampler.
//!
//! Hard contract (doc 04 section 4):
//!   - `presence_penalty > 0.0` is FORBIDDEN (returns `Err` / hard assert)!
//!   - `repeat_penalty > 1.0` is FORBIDDEN (returns `Err` / hard assert)!

use anyhow::{bail, Result};

/// Lightweight per-turn logit uncertainty / confidence telemetry computed from sampled
/// candidate distributions (zero extra GPU forward passes).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LogitTelemetry {
    /// Mean Shannon entropy `H(p) = -sum(p_i * ln(p_i))` across measured tokens (nats).
    pub mean_entropy: f32,
    /// Mean top-1 minus top-2 probability margin (`p_1 - p_2`, in `[0.0, 1.0]`).
    pub mean_top1_top2_margin: f32,
    /// Minimum top-1 minus top-2 margin observed during the turn (most uncertain step).
    pub min_top1_top2_margin: f32,
    /// Number of decoded steps accumulated into this telemetry summary.
    pub sampled_steps: usize,
}

#[derive(Clone, Debug, Default)]
pub struct LogitTelemetryAccumulator {
    entropy_sum: f64,
    margin_sum: f64,
    min_margin: f32,
    count: usize,
}

impl LogitTelemetryAccumulator {
    pub fn new() -> Self {
        Self {
            entropy_sum: 0.0,
            margin_sum: 0.0,
            min_margin: 1.0,
            count: 0,
        }
    }

    /// Record entropy and top-1 vs top-2 margin from an already-normalized probability table.
    pub fn observe_probs(&mut self, probs: &[(u32, f32)]) {
        if probs.is_empty() {
            return;
        }
        let mut h = 0.0f64;
        let mut top1 = 0.0f32;
        let mut top2 = 0.0f32;
        for &(_, p) in probs {
            if !p.is_finite() || p <= 0.0 {
                continue;
            }
            h -= (p as f64) * (p as f64).ln();
            if p >= top1 {
                top2 = top1;
                top1 = p;
            } else if p > top2 {
                top2 = p;
            }
        }
        let margin = (top1 - top2).clamp(0.0, 1.0);
        self.entropy_sum += h.max(0.0);
        self.margin_sum += margin as f64;
        if self.count == 0 || margin < self.min_margin {
            self.min_margin = margin;
        }
        self.count += 1;
    }

    /// Record exact Shannon entropy and top-1 vs top-2 margin directly from raw logits (e.g.
    /// periodic lightweight sample or host fallback without extra GPU passes).
    pub fn observe_logits(&mut self, logits: &[f32]) {
        if logits.is_empty() {
            return;
        }
        let mut max_v = f32::NEG_INFINITY;
        let mut second_v = f32::NEG_INFINITY;
        for &v in logits {
            if !v.is_finite() {
                continue;
            }
            if v >= max_v {
                second_v = max_v;
                max_v = v;
            } else if v > second_v {
                second_v = v;
            }
        }
        if !max_v.is_finite() {
            return;
        }
        let deltas = logits.iter().copied().filter(|v| v.is_finite())
            .map(|v| v - max_v).filter(|&z| z > -30.0);
        self.observe_centered(second_v - max_v, deltas);
    }

    // GPU support compaction applies the same cutoff in vocabulary order.
    // Use one implementation of the ordered f64 exp and summation on both paths.
    pub(crate) fn observe_centered(&mut self, runner_up: f32, deltas: impl Iterator<Item = f32>) {
        let mut sum_exp = 0.0f64;
        let mut sum_z_exp = 0.0f64;
        for delta in deltas {
            let z = delta as f64;
            let e = z.exp();
            sum_exp += e;
            sum_z_exp += z * e;
        }
        if sum_exp <= 0.0 {
            return;
        }
        let entropy = (sum_exp.ln() - sum_z_exp / sum_exp).max(0.0);
        let p1 = (1.0 / sum_exp) as f32;
        let p2 = if runner_up.is_finite() {
            ((runner_up as f64).exp() / sum_exp) as f32
        } else {
            0.0
        };
        let margin = (p1 - p2).clamp(0.0, 1.0);
        self.entropy_sum += entropy;
        self.margin_sum += margin as f64;
        if self.count == 0 || margin < self.min_margin {
            self.min_margin = margin;
        }
        self.count += 1;
    }

    pub fn finish(&self) -> Option<LogitTelemetry> {
        if self.count == 0 {
            return None;
        }
        Some(LogitTelemetry {
            mean_entropy: (self.entropy_sum / self.count as f64) as f32,
            mean_top1_top2_margin: (self.margin_sum / self.count as f64) as f32,
            min_top1_top2_margin: self.min_margin,
            sampled_steps: self.count,
        })
    }
}

#[derive(Clone, Debug)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: usize,
    pub presence_penalty: f32,
    pub repeat_penalty: f32,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.0,
            seed: 42,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            presence_penalty: 0.0,
            repeat_penalty: 1.0,
        }
    }
}

impl SamplingConfig {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            ..Self::default()
        }
    }

    /// Radix selection is exact for these stochastic configurations. DRY
    /// examines at most 255 continuations, within the 256-entry device table.
    pub fn supports_device_mtp(&self) -> bool {
        self.validate().is_ok() && self.temperature > 0.0 && (2..=256).contains(&self.top_k)
    }

    pub fn validate(&self) -> Result<()> {
        if !self.presence_penalty.is_finite() || self.presence_penalty > 0.0 {
            bail!(
                "FORBIDDEN sampling config: presence_penalty={} > 0.0 (doc 04 section 4)",
                self.presence_penalty
            );
        }
        if !self.dry_multiplier.is_finite() || self.dry_multiplier < 0.0 || !self.dry_base.is_finite() || self.dry_base < 1.0 { bail!("invalid DRY parameters"); }
        if !self.repeat_penalty.is_finite() || self.repeat_penalty > 1.0 {
            bail!(
                "FORBIDDEN sampling config: repeat_penalty={} > 1.0 (doc 04 section 4)",
                self.repeat_penalty
            );
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            bail!("invalid temperature: {}", self.temperature);
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            bail!("invalid top_p: {}", self.top_p);
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            bail!("invalid min_p: {}", self.min_p);
        }
        Ok(())
    }
}

/// Deterministic SplitMix64 PRNG.
#[derive(Clone, Debug)]
pub struct SamplerRng {
    state: u64,
}

impl SamplerRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

#[inline]
fn mask_allows(mask_bits: &[u64], id: usize) -> bool {
    let w = id >> 6;
    let b = id & 63;
    w < mask_bits.len() && ((mask_bits[w] >> b) & 1) != 0
}

/// Generated tokens only. Reconcile an arbitrary branch or rewind using
/// occurrence counts so undoing a duplicate cannot clear its earlier bit.
#[cfg(any(test, not(cpu_only)))]
#[derive(Default)]
pub(crate) struct PenaltyHistory {
    pub tokens: Vec<u32>,
    counts: Vec<usize>,
    pub mask: Vec<u64>,
    pub dirty: Option<std::ops::Range<usize>>,
}

#[cfg(any(test, not(cpu_only)))]
impl PenaltyHistory {
    pub fn reconcile(&mut self, history: &[u32], vocab: usize) {
        if self.counts.len() != vocab {
            self.tokens.clear();
            self.counts = vec![0; vocab];
            self.mask = vec![0; vocab.div_ceil(64)];
            self.dirty = (vocab != 0).then_some(0..self.mask.len());
        }
        let n = history.len().min(self.tokens.len());
        let common = if self.tokens[..n] == history[..n] { n } else {
            self.tokens.iter().zip(history).take_while(|(a, b)| a == b).count()
        };
        self.rewind(common);
        for &id in &history[common..] {
            self.push(id);
        }
    }

    pub fn push(&mut self, id: u32) {
        self.tokens.push(id);
        let i = id as usize;
        if let Some(count) = self.counts.get_mut(i) {
            *count += 1;
            if *count == 1 {
                self.mask[i >> 6] |= 1 << (i & 63);
                Self::mark(&mut self.dirty, i >> 6);
            }
        }
    }

    fn mark(range: &mut Option<std::ops::Range<usize>>, word: usize) {
        let dirty = range.get_or_insert(word..word + 1);
        dirty.start = dirty.start.min(word);
        dirty.end = dirty.end.max(word + 1);
    }

    pub fn rewind(&mut self, len: usize) {
        for id in self.tokens.drain(len..) {
            let i = id as usize;
            if let Some(count) = self.counts.get_mut(i) {
                *count -= 1;
                if *count == 0 {
                    self.mask[i >> 6] &= !(1 << (i & 63));
                    Self::mark(&mut self.dirty, i >> 6);
                }
            }
        }
    }
}

/// Local Entropy-based Dynamic Temperature (EDT) mapping over Top-K candidate logits.
/// Low-entropy structural JSON tokens drop toward `min_temp`; high-entropy natural speech rises toward `max_temp`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdtConfig {
    pub min_temp: f32,
    pub max_temp: f32,
    pub low_entropy: f32,
    pub high_entropy: f32,
}

impl Default for EdtConfig {
    fn default() -> Self {
        Self {
            min_temp: 0.20,
            max_temp: 0.80,
            low_entropy: 0.35,
            high_entropy: 2.20,
        }
    }
}

impl EdtConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.min_temp.is_finite()
            || !self.max_temp.is_finite()
            || self.min_temp <= 0.0
            || self.max_temp < self.min_temp
        {
            bail!("invalid EDT temperature bounds: {}..{}", self.min_temp, self.max_temp);
        }
        if !self.low_entropy.is_finite()
            || !self.high_entropy.is_finite()
            || self.low_entropy < 0.0
            || self.high_entropy <= self.low_entropy
        {
            bail!("invalid EDT entropy bounds: {}..{}", self.low_entropy, self.high_entropy);
        }
        Ok(())
    }

    /// Smoothly map local Shannon entropy `H` (nats) to dynamic temperature in `[min_temp, max_temp]`.
    pub fn effective_temperature(&self, entropy: f32) -> f32 {
        let span = self.high_entropy - self.low_entropy;
        let t = ((entropy - self.low_entropy) / span).clamp(0.0, 1.0);
        let smooth = t * t * (3.0 - 2.0 * t);
        self.min_temp + (self.max_temp - self.min_temp) * smooth
    }
}

/// Adaptive-LATB foreign-script logit suppression bitmap (zero regex, zero NLP).
/// Suppresses foreign-script tokens by `soft_penalty` unless their logit leads the best
/// allowed token by at least `confidence_margin` (preserving high-confidence proper nouns).
#[derive(Clone, Debug, PartialEq)]
pub struct AdaptiveLatbBias {
    pub foreign_token_bits: Vec<u64>,
    pub confidence_margin: f32,
    pub soft_penalty: f32,
}

impl AdaptiveLatbBias {
    pub fn new(foreign_token_bits: Vec<u64>, confidence_margin: f32, soft_penalty: f32) -> Self {
        Self {
            foreign_token_bits,
            confidence_margin,
            soft_penalty,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !self.confidence_margin.is_finite() || self.confidence_margin < 0.0 {
            bail!("invalid Adaptive-LATB confidence_margin: {}", self.confidence_margin);
        }
        if self.soft_penalty.is_nan() || self.soft_penalty > 0.0 {
            bail!("invalid Adaptive-LATB soft_penalty (must be <= 0.0): {}", self.soft_penalty);
        }
        Ok(())
    }

    #[inline]
    pub fn is_foreign(&self, token_id: usize) -> bool {
        let w = token_id >> 6;
        let b = token_id & 63;
        w < self.foreign_token_bits.len() && ((self.foreign_token_bits[w] >> b) & 1) != 0
    }

    /// Apply confidence-gated soft suppression in place over `logits`.
    pub fn apply_to_logits(&self, logits: &mut [f32]) {
        if self.foreign_token_bits.is_empty() || self.soft_penalty == 0.0 {
            return;
        }
        let mut best_allowed = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && !self.is_foreign(i) && v > best_allowed {
                best_allowed = v;
            }
        }
        if !best_allowed.is_finite() {
            return;
        }
        for (i, v) in logits.iter_mut().enumerate() {
            if !v.is_finite() || !self.is_foreign(i) {
                continue;
            }
            if *v - best_allowed < self.confidence_margin {
                *v = if self.soft_penalty.is_infinite() {
                    f32::NEG_INFINITY
                } else {
                    *v + self.soft_penalty
                };
            }
        }
    }
}

/// JSON decode field region used to partition strict vs relaxed `blk.40` MTP verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeFieldRegion {
    /// JSON keys, braces, colons, commas, or outside string values (100% strict verification).
    Structural,
    /// Invisible `"inner_thought"` string body (eligible for support-bounded relaxed MTP).
    InnerThoughtValue,
    /// User-visible `"text"` / `"voice"` / `"voice_kana"` / `"body"` string body (100% strict verification).
    UserVisibleValue,
}

/// Bounded relaxed MTP verification thresholds strictly scoped to `DecodeFieldRegion::InnerThoughtValue`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MtpRelaxedRegionConfig {
    /// Minimum `p(draft) / q(draft)` ratio accepted directly when draft is inside `p`'s support.
    pub accept_ratio_floor: f32,
    /// Minimum target probability `p(draft)` required for relaxed acceptance.
    pub min_target_prob: f32,
    /// Maximum Jensen-Shannon divergence (nats) between `p` and `q` for relaxed acceptance.
    pub max_js_divergence: f32,
}

impl Default for MtpRelaxedRegionConfig {
    fn default() -> Self {
        Self {
            accept_ratio_floor: 0.45,
            min_target_prob: 0.02,
            max_js_divergence: 0.25,
        }
    }
}

impl MtpRelaxedRegionConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.accept_ratio_floor.is_finite() || !(0.0..=1.0).contains(&self.accept_ratio_floor) {
            bail!("invalid MTP accept_ratio_floor: {}", self.accept_ratio_floor);
        }
        if !self.min_target_prob.is_finite() || !(0.0..=1.0).contains(&self.min_target_prob) {
            bail!("invalid MTP min_target_prob: {}", self.min_target_prob);
        }
        if !self.max_js_divergence.is_finite() || self.max_js_divergence < 0.0 {
            bail!("invalid MTP max_js_divergence: {}", self.max_js_divergence);
        }
        Ok(())
    }
}

/// Zero-latency enhanced sampling configuration wrapping `SamplingConfig` without breaking
/// existing workspace struct literals.
#[derive(Clone, Debug)]
pub struct EnhancedSamplingConfig {
    pub base: SamplingConfig,
    /// Min-P relative probability floor (`p >= min_p * p_max`, default `0.05` for companion mode).
    pub min_p: f32,
    /// Token-ID sequence breakers for DRY repetition penalty (JSON punctuation & sentence pauses).
    pub dry_seq_breakers: Vec<u32>,
    /// Optional local Entropy-based Dynamic Temperature (EDT).
    pub edt: Option<EdtConfig>,
    /// Optional Adaptive-LATB foreign-script logit suppression bitmap.
    pub latb: Option<AdaptiveLatbBias>,
    /// Region gate for Adaptive-LATB: must be `false` on JSON keys/structure/`body` enums and
    /// `true` only inside natural-language text values (`JsonFieldRegionTracker::allows_latb_suppression`).
    pub latb_active: bool,
    /// Optional relaxed MTP verification strictly limited to `inner_thought`.
    pub mtp_relaxed_inner_thought: Option<MtpRelaxedRegionConfig>,
}

impl Default for EnhancedSamplingConfig {
    fn default() -> Self {
        Self {
            base: SamplingConfig::default(),
            min_p: 0.0,
            dry_seq_breakers: Vec::new(),
            edt: None,
            latb: None,
            latb_active: true,
            mtp_relaxed_inner_thought: None,
        }
    }
}

impl EnhancedSamplingConfig {
    /// Recommended zero-latency Japanese companion profile:
    /// Min-P (`0.05`), DRY (`0.7 / 1.75 / len 3`), local EDT (`0.20..0.80`), and `inner_thought` relaxed MTP.
    pub fn companion_ja_default(dry_seq_breakers: Vec<u32>, latb: Option<AdaptiveLatbBias>) -> Self {
        Self {
            base: SamplingConfig {
                temperature: 0.75,
                top_k: 40,
                top_p: 0.92,
                min_p: 0.05,
                seed: 42,
                dry_multiplier: 0.7,
                dry_base: 1.75,
                dry_allowed_length: 3,
                presence_penalty: 0.0,
                repeat_penalty: 1.0,
            },
            min_p: 0.05,
            dry_seq_breakers,
            edt: Some(EdtConfig::default()),
            latb,
            latb_active: true,
            mtp_relaxed_inner_thought: Some(MtpRelaxedRegionConfig::default()),
        }
    }

    pub fn from_base(base: SamplingConfig) -> Self {
        let min_p = base.min_p;
        Self {
            base,
            min_p,
            ..Self::default()
        }
    }

    /// Return a copy whose Adaptive-LATB gate matches the current JSON decode cursor.
    pub fn with_latb_active(&self, active: bool) -> Self {
        let mut out = self.clone();
        out.latb_active = active;
        out
    }

    pub fn validate(&self) -> Result<()> {
        self.base.validate()?;
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            bail!("invalid min_p: {}", self.min_p);
        }
        if let Some(ref edt) = self.edt {
            edt.validate()?;
        }
        if let Some(ref latb) = self.latb {
            latb.validate()?;
        }
        if let Some(ref rel) = self.mtp_relaxed_inner_thought {
            rel.validate()?;
        }
        Ok(())
    }
}

/// Compute sparse DRY suffix-match penalties `(token_id, penalty_subtract)` for GPU or CPU sampling.
pub fn compute_dry_penalties(
    history: &[u32],
    multiplier: f32,
    base: f32,
    allowed_length: usize,
) -> Vec<(i32, f32)> {
    compute_dry_penalties_with_breakers(history, multiplier, base, allowed_length, &[])
}

/// Compute sparse DRY suffix-match penalties stopping strictly at token-ID `seq_breakers`
/// (JSON structural punctuation and Japanese sentence pause tokens; zero regex / zero NLP).
pub fn compute_dry_penalties_with_breakers(
    history: &[u32],
    multiplier: f32,
    base: f32,
    allowed_length: usize,
    seq_breakers: &[u32],
) -> Vec<(i32, f32)> {
    if multiplier <= 0.0 || history.len() < 2 {
        return Vec::new();
    }
    let last = *history.last().unwrap();
    if seq_breakers.contains(&last) {
        return Vec::new();
    }
    let max_lookback = history.len().min(256);
    let start = history.len() - max_lookback;
    let mut best_match_for_tok: std::collections::HashMap<u32, usize> =
        std::collections::HashMap::new();

    for pos in start..history.len() - 1 {
        if history[pos] != last {
            continue;
        }
        let next_tok = history[pos + 1];
        if seq_breakers.contains(&next_tok) {
            continue;
        }
        let mut match_len = 1usize;
        while match_len < 16
            && pos >= match_len
            && history.len() - 1 >= match_len
            && history[pos - match_len] == history[history.len() - 1 - match_len]
        {
            if seq_breakers.contains(&history[pos - match_len]) {
                break;
            }
            match_len += 1;
        }
        if match_len >= allowed_length {
            let entry = best_match_for_tok.entry(next_tok).or_insert(0);
            if match_len > *entry {
                *entry = match_len;
            }
        }
    }

    best_match_for_tok
        .into_iter()
        .map(|(tok, mlen)| {
            (
                tok as i32,
                multiplier * base.powi((mlen - allowed_length) as i32),
            )
        })
        .collect()
}

/// Apply DRY (Don't Repeat Yourself) suffix-match penalty in place over candidate logits.
fn apply_dry_penalty(
    logits: &mut [f32],
    history: &[u32],
    ext: &EnhancedSamplingConfig,
) {
    for (tok, pen) in compute_dry_penalties_with_breakers(
        history,
        ext.base.dry_multiplier,
        ext.base.dry_base,
        ext.base.dry_allowed_length,
        &ext.dry_seq_breakers,
    ) {
        let idx = tok as usize;
        if idx < logits.len() && logits[idx].is_finite() {
            logits[idx] -= pen;
        }
    }
}

/// Compute local Shannon entropy (nats) over Top-K candidate logits at `T = 1.0`.
pub fn compute_local_entropy(cands: &[(usize, f32)]) -> f32 {
    if cands.len() <= 1 {
        return 0.0;
    }
    let max_l = cands[0].1;
    let mut sum_e = 0.0f64;
    let mut sum_ze = 0.0f64;
    for &(_, l) in cands {
        let z = (l - max_l) as f64;
        if z > -30.0 {
            let e = z.exp();
            sum_e += e;
            sum_ze += z * e;
        }
    }
    if sum_e <= 0.0 {
        return 0.0;
    }
    (sum_e.ln() - sum_ze / sum_e).max(0.0) as f32
}

/// Apply Min-P relative cutoff (`p >= min_p * p_max`, always preserving top-1) and renormalize.
pub fn apply_min_p(probs: &mut Vec<(u32, f32)>, min_p: f32) {
    if min_p <= 0.0 || probs.len() <= 1 {
        return;
    }
    let cutoff = probs[0].1 * min_p;
    let keep = probs
        .iter()
        .take_while(|&&(_, p)| p >= cutoff)
        .count()
        .max(1);
    if keep < probs.len() {
        probs.truncate(keep);
        let renorm: f32 = probs.iter().map(|x| x.1).sum();
        if renorm > 0.0 && renorm.is_finite() {
            for (_, p) in probs.iter_mut() {
                *p /= renorm;
            }
        }
    }
}

/// Compute the exact normalized sampling distribution `(token_id, probability)` from `raw_logits`,
/// honoring mask bits, repeat/presence penalty rules, DRY, temperature, Top-K, and Top-P.
pub fn distribution_from_logits(
    raw_logits: &[f32],
    cfg: &SamplingConfig,
    history: &[u32],
    allowed_mask_bits: Option<&[u64]>,
) -> Result<Vec<(u32, f32)>> {
    let ext = EnhancedSamplingConfig::from_base(cfg.clone());
    distribution_from_logits_enhanced(raw_logits, &ext, history, allowed_mask_bits)
}

/// Zero-latency enhanced sampling distribution supporting Adaptive-LATB foreign-script suppression,
/// token-ID DRY sequence breakers, local Entropy Dynamic Temperature (EDT), Min-P, and Top-P.
pub fn distribution_from_logits_enhanced(
    raw_logits: &[f32],
    ext: &EnhancedSamplingConfig,
    history: &[u32],
    allowed_mask_bits: Option<&[u64]>,
) -> Result<Vec<(u32, f32)>> {
    ext.validate()?;
    let cfg = &ext.base;
    if raw_logits.is_empty() {
        bail!("cannot sample from empty logits");
    }

    let mut logits = raw_logits.to_vec();
    if let Some(mask) = allowed_mask_bits {
        for (i, l) in logits.iter_mut().enumerate() {
            if !mask_allows(mask, i) {
                *l = f32::NEG_INFINITY;
            }
        }
    }
    if ext.latb_active {
        if let Some(ref latb) = ext.latb {
            latb.apply_to_logits(&mut logits);
        }
    }
    if cfg.repeat_penalty != 1.0 || cfg.presence_penalty != 0.0 {
        let mut seen = vec![false; logits.len()];
        for &tok in history {
            let idx = tok as usize;
            if idx < seen.len() && !seen[idx] {
                seen[idx] = true;
                let v = &mut logits[idx];
                if v.is_finite() {
                    if cfg.repeat_penalty != 1.0 {
                        *v = if *v > 0.0 {
                            *v / cfg.repeat_penalty
                        } else {
                            *v * cfg.repeat_penalty
                        };
                    }
                    if cfg.presence_penalty != 0.0 {
                        *v -= cfg.presence_penalty;
                    }
                }
            }
        }
    }
    if cfg.dry_multiplier > 0.0 {
        apply_dry_penalty(&mut logits, history, ext);
    }

    let mut cands: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, &v)| v.is_finite())
        .map(|(i, &v)| (i, v))
        .collect();
    if cands.is_empty() {
        bail!("no valid tokens allowed by sampling mask");
    }

    let order = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));

    if cfg.temperature == 0.0 || cfg.top_k == 1 || cands.len() == 1 {
        let best = cands.iter().min_by(|a, b| order(a, b)).unwrap().0 as u32;
        return Ok(vec![(best, 1.0)]);
    }

    if cfg.top_k > 0 && cands.len() > cfg.top_k {
        cands.select_nth_unstable_by(cfg.top_k, order);
        cands.truncate(cfg.top_k);
    }

    cands.sort_unstable_by(order);
    let eff_temp = match ext.edt {
        Some(ref edt) => {
            let h = compute_local_entropy(&cands);
            edt.effective_temperature(h)
        }
        None => cfg.temperature,
    };

    let max_l = cands[0].1;
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(cands.len());
    let mut sum_e = 0.0f32;
    for &(id, l) in &cands {
        let e = ((l - max_l) / eff_temp).exp();
        sum_e += e;
        probs.push((id as u32, e));
    }
    if sum_e <= 0.0 || !sum_e.is_finite() {
        return Ok(vec![(cands[0].0 as u32, 1.0)]);
    }
    for (_, p) in &mut probs {
        *p /= sum_e;
    }

    let eff_min_p = if ext.min_p > 0.0 { ext.min_p } else { cfg.min_p };
    if eff_min_p > 0.0 {
        apply_min_p(&mut probs, eff_min_p);
    }

    if cfg.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (_, p) in &probs {
            cum += *p;
            keep += 1;
            if cum >= cfg.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let renorm: f32 = probs.iter().map(|x| x.1).sum();
        if renorm > 0.0 && renorm.is_finite() {
            for (_, p) in &mut probs {
                *p /= renorm;
            }
        }
    }

    Ok(probs)
}

/// Sample one token ID from a normalized sparse probability distribution.
pub fn sample_from_probs(probs: &[(u32, f32)], rng: &mut SamplerRng) -> Result<u32> {
    if probs.is_empty() {
        bail!("cannot sample from empty distribution");
    }
    let u = rng.next_f32();
    let mut acc = 0.0f32;
    for &(id, p) in probs {
        acc += p;
        if u <= acc {
            return Ok(id);
        }
    }
    Ok(probs.last().unwrap().0)
}

/// Lossless speculative rejection sampling (Leviathan et al., 2023):
/// - Accepts `draft_tok` with probability `min(1, p(draft_tok) / q(draft_tok))`.
/// - On reject, resamples from the normalized residual distribution `max(0, p(x) - q(x))`.
/// The output marginal distribution equals `p` exactly.
pub fn speculative_accept_or_resample(
    draft_tok: u32,
    target_probs: &[(u32, f32)],
    draft_probs: &[(u32, f32)],
    rng: &mut SamplerRng,
) -> Result<(bool, u32)> {
    if target_probs.is_empty() {
        bail!("empty target distribution");
    }
    let p_x = target_probs
        .iter()
        .find(|&&(id, _)| id == draft_tok)
        .map(|&(_, p)| p)
        .unwrap_or(0.0);
    let q_x = draft_probs
        .iter()
        .find(|&&(id, _)| id == draft_tok)
        .map(|&(_, q)| q)
        .unwrap_or(0.0);

    let accept_prob = if q_x <= 0.0 {
        0.0
    } else {
        (p_x / q_x).min(1.0)
    };
    if rng.next_f32() < accept_prob {
        return Ok((true, draft_tok));
    }

    let mut residual: Vec<(u32, f32)> = Vec::with_capacity(target_probs.len());
    let mut sum = 0.0f32;
    for &(id, p) in target_probs {
        let q = draft_probs
            .iter()
            .find(|&&(qid, _)| qid == id)
            .map(|&(_, qv)| qv)
            .unwrap_or(0.0);
        let diff = (p - q).max(0.0);
        if diff > 0.0 {
            sum += diff;
            residual.push((id, diff));
        }
    }
    if sum <= 0.0 || !sum.is_finite() {
        return sample_from_probs(target_probs, rng).map(|tok| (false, tok));
    }
    for (_, r) in &mut residual {
        *r /= sum;
    }
    sample_from_probs(&residual, rng).map(|tok| (false, tok))
}

/// Exact Jensen-Shannon divergence (nats) between two sparse normalized distributions.
pub fn jensen_shannon_divergence(p: &[(u32, f32)], q: &[(u32, f32)]) -> f32 {
    let mut kl_pm = 0.0f64;
    let mut kl_qm = 0.0f64;
    for &(id, pv) in p {
        if pv <= 0.0 {
            continue;
        }
        let qv = q.iter().find(|&&(qid, _)| qid == id).map(|&(_, v)| v).unwrap_or(0.0);
        let m = 0.5 * (pv as f64 + qv as f64);
        if m > 0.0 {
            kl_pm += (pv as f64) * ((pv as f64) / m).ln();
        }
    }
    for &(id, qv) in q {
        if qv <= 0.0 {
            continue;
        }
        let pv = p.iter().find(|&&(pid, _)| pid == id).map(|&(_, v)| v).unwrap_or(0.0);
        let m = 0.5 * (pv as f64 + qv as f64);
        if m > 0.0 {
            kl_qm += (qv as f64) * ((qv as f64) / m).ln();
        }
    }
    (0.5 * (kl_pm + kl_qm)).max(0.0) as f32
}

/// Typed input bundle for regional MTP verification (keeps parameter count <= 5).
pub struct RegionalSpeculativeInput<'a> {
    pub draft_tok: u32,
    pub target_probs: &'a [(u32, f32)],
    pub draft_probs: &'a [(u32, f32)],
    pub region: DecodeFieldRegion,
    pub relaxed: Option<MtpRelaxedRegionConfig>,
    /// Optional raw UTF-8 bytes of `draft_tok`. If present and containing an unescaped `"`,
    /// relaxed `inner_thought` verification is forcibly disabled to protect JSON boundaries.
    pub draft_token_bytes: Option<&'a [u8]>,
}

fn bytes_contain_unescaped_quote(bytes: &[u8]) -> bool {
    let mut esc = false;
    for &b in bytes {
        if esc {
            esc = false;
            continue;
        }
        if b == b'\\' {
            esc = true;
        } else if b == b'"' {
            return true;
        }
    }
    false
}

/// Regional `blk.40` MTP verification:
/// - In `UserVisibleValue` (`text`/`voice`/`voice_kana`/`body`) and `Structural` JSON regions:
///   100% strict lossless Leviathan rejection sampling (zero quality drift).
/// - In `InnerThoughtValue` (invisible internal reasoning): allows support-safe relaxed
///   acceptance ONLY when `draft_tok` does NOT close the JSON string (`draft_token_bytes` has
///   no unescaped `"`), is inside `p`'s support (`p(x) >= min_target_prob`), and either
///   `p(x)/q(x) >= accept_ratio_floor` or `JSD(p, q) <= max_js_divergence`.
pub fn speculative_accept_or_resample_regional(
    input: RegionalSpeculativeInput<'_>,
    rng: &mut SamplerRng,
) -> Result<(bool, u32)> {
    let crosses_quote = input
        .draft_token_bytes
        .is_some_and(bytes_contain_unescaped_quote);
    if input.region == DecodeFieldRegion::InnerThoughtValue && !crosses_quote {
        if let Some(cfg) = input.relaxed {
            cfg.validate()?;
            let p_x = input
                .target_probs
                .iter()
                .find(|&&(id, _)| id == input.draft_tok)
                .map(|&(_, p)| p)
                .unwrap_or(0.0);
            let q_x = input
                .draft_probs
                .iter()
                .find(|&&(id, _)| id == input.draft_tok)
                .map(|&(_, q)| q)
                .unwrap_or(0.0);
            if p_x >= cfg.min_target_prob && q_x > 0.0 {
                let ratio_ok = (p_x / q_x) >= cfg.accept_ratio_floor;
                let js_ok = jensen_shannon_divergence(input.target_probs, input.draft_probs)
                    <= cfg.max_js_divergence;
                if ratio_ok || js_ok {
                    return Ok((true, input.draft_tok));
                }
            }
        }
    }
    speculative_accept_or_resample(input.draft_tok, input.target_probs, input.draft_probs, rng)
}

/// Sample one token ID from `raw_logits`, respecting optional packed bitmask (`1 bit/token`).
pub fn sample_token(
    raw_logits: &[f32],
    cfg: &SamplingConfig,
    rng: &mut SamplerRng,
    history: &[u32],
    allowed_mask_bits: Option<&[u64]>,
) -> Result<u32> {
    let probs = distribution_from_logits(raw_logits, cfg, history, allowed_mask_bits)?;
    sample_from_probs(&probs, rng)
}

/// Sample one token ID using `EnhancedSamplingConfig` (Min-P, DRY breakers, EDT, Adaptive-LATB).
pub fn sample_token_enhanced(
    raw_logits: &[f32],
    ext: &EnhancedSamplingConfig,
    rng: &mut SamplerRng,
    history: &[u32],
    allowed_mask_bits: Option<&[u64]>,
) -> Result<u32> {
    let probs = distribution_from_logits_enhanced(raw_logits, ext, history, allowed_mask_bits)?;
    sample_from_probs(&probs, rng)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_support_and_history_undo_are_exact() {
        let mut cfg = SamplingConfig { top_k: 20, ..Default::default() };
        assert!(cfg.supports_device_mtp());
        for k in [0, 1, 257] {
            cfg.top_k = k;
            assert!(!cfg.supports_device_mtp());
        }
        let mut h = PenaltyHistory::default();
        h.reconcile(&[0, 63, 64, 64, 130], 130);
        assert_eq!(h.mask, [1 | (1 << 63), 1, 0]);
        assert_eq!(h.dirty.take(), Some(0..3));
        h.push(0);
        assert!(h.dirty.is_none());
        h.push(129);
        assert_eq!(h.dirty.take(), Some(2..3));
        h.rewind(5);
        assert_eq!(h.dirty.take(), Some(2..3));
        assert_eq!(h.mask, [1 | (1 << 63), 1, 0]);
        h.reconcile(&[0, 129], 130);
        assert_eq!(h.mask, [1, 0, 2]);
        h.reconcile(&[], 130);
        assert_eq!(h.mask, [0; 3]);
    }

    #[test]
    fn forbids_presence_and_repeat_penalties() {
        let mut rng = SamplerRng::new(1);
        assert!(sample_token(&[1.0], &SamplingConfig::default(), &mut rng, &[], Some(&[0])).is_err());
        assert!(SamplingConfig{repeat_penalty:f32::NAN,..Default::default()}.validate().is_err());
        assert_eq!(sample_token(&[2.,1.], &SamplingConfig{temperature:f32::from_bits(1),..Default::default()}, &mut rng,&[],None).unwrap(),0);
        let bad_p = SamplingConfig {
            presence_penalty: 0.2,
            ..Default::default()
        };
        assert!(sample_token(&[1.0, 2.0], &bad_p, &mut rng, &[], None).is_err());
        let bad_r = SamplingConfig {
            repeat_penalty: 1.05,
            ..Default::default()
        };
        assert!(sample_token(&[1.0, 2.0], &bad_r, &mut rng, &[], None).is_err());
    }

    #[test]
    fn mask_and_dry_and_determinism_work() {
        let logits = [10.0f32, 1.0, 5.0, 2.0];
        let mask = [0b1100u64]; // only tokens 2 and 3 allowed
        let cfg = SamplingConfig::greedy();
        let mut rng = SamplerRng::new(7);
        assert_eq!(sample_token(&logits, &cfg, &mut rng, &[], Some(&mask)).unwrap(), 2);

        let mut dry_cfg = SamplingConfig::greedy();
        dry_cfg.dry_multiplier = 20.0;
        dry_cfg.dry_allowed_length = 2;
        let hist = [1u32, 2, 1, 2]; // repeating 1,2 -> penalizes token 1 strongly!
        assert_eq!(sample_token(&[5.0, 5.1, 4.9, 1.0], &dry_cfg, &mut rng, &hist, None).unwrap(), 0);
    }

    #[test]
    fn dry_penalizes_repeating_arithmetic_symbols_under_greedy() {
        // Simulates repeating "+12h+12h+12h" token cycle: [10='+', 11='12', 12='h']
        let hist = [10u32, 11, 12, 10, 11, 12, 10, 11, 12];
        let penalties = compute_dry_penalties(&hist, 0.8, 1.75, 3);
        let plus_pen = penalties
            .iter()
            .find(|&&(tok, _)| tok == 10)
            .map(|&(_, p)| p)
            .expect("DRY must penalize repeating '+' token after '+12h' cycles");
        assert!(plus_pen > 2.0, "expected strong DRY penalty, got {plus_pen}");

        let mut logits = vec![0.0f32; 16];
        logits[10] = 5.0; // repeating '+'
        logits[13] = 4.2; // closing quote or different token
        let cfg = SamplingConfig {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            dry_multiplier: 0.8,
            dry_base: 1.75,
            dry_allowed_length: 3,
            ..SamplingConfig::default()
        };
        let mut rng = SamplerRng::new(1);
        assert_eq!(sample_token(&logits, &cfg, &mut rng, &hist, None).unwrap(), 13);
    }

    #[test]
    fn dry_ignores_prompt_json_prefix_but_penalizes_generated_repetition() {
        // Token IDs:
        //   1 = `{"`, 2 = `action`, 3 = `":`, 4 = `"`, 5 = `calculate`, 6 = `null`
        //   10 = `+`, 11 = `12`, 12 = `h`
        let prompt = [1u32, 2, 3, 4, 5]; // system prompt / few-shot containing `{"action":"calculate"`
        let generated_json_prefix = [1u32, 2, 3]; // FSM fast-forwarded `{"action":` in current turn

        let cfg = SamplingConfig {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            dry_multiplier: 0.8,
            dry_base: 1.75,
            dry_allowed_length: 3,
            ..SamplingConfig::default()
        };
        let mut logits = vec![0.0f32; 16];
        logits[4] = 5.0; // `"`
        logits[6] = 4.6; // `null`

        // Sanity check: scanning prompt + generated WOULD falsely penalize `"` and flip to `null`.
        let mut contaminated = prompt.to_vec();
        contaminated.extend_from_slice(&generated_json_prefix);
        let bad_pens = compute_dry_penalties(&contaminated, cfg.dry_multiplier, cfg.dry_base, cfg.dry_allowed_length);
        assert!(bad_pens.iter().any(|&(t, p)| t == 4 && p > 0.0));
        assert_eq!(
            sample_token(&logits, &cfg, &mut SamplerRng::new(1), &contaminated, None).unwrap(),
            6
        );

        // Correct contract: passing ONLY the current turn's generated slice produces zero penalty on `"`.
        assert!(compute_dry_penalties(&generated_json_prefix, cfg.dry_multiplier, cfg.dry_base, cfg.dry_allowed_length).is_empty());
        assert_eq!(
            sample_token(&logits, &cfg, &mut SamplerRng::new(1), &generated_json_prefix, None).unwrap(),
            4
        );

        // Repetition WITHIN the current turn's generated slice (`+12h+12h+12h`) is still heavily penalized.
        let generated_repeat = [10u32, 11, 12, 10, 11, 12, 10, 11, 12];
        let repeat_pens = compute_dry_penalties(&generated_repeat, cfg.dry_multiplier, cfg.dry_base, cfg.dry_allowed_length);
        let plus_pen = repeat_pens
            .iter()
            .find(|&&(t, _)| t == 10)
            .map(|&(_, p)| p)
            .expect("DRY must still penalize repeating '+' inside generated_history");
        assert!(plus_pen > 2.0, "expected strong DRY penalty, got {plus_pen}");
        let mut repeat_logits = vec![0.0f32; 16];
        repeat_logits[10] = 5.0; // repeating `+`
        repeat_logits[4] = 4.2;  // closing `"`
        assert_eq!(
            sample_token(&repeat_logits, &cfg, &mut SamplerRng::new(1), &generated_repeat, None).unwrap(),
            4
        );
    }

    #[test]
    fn speculative_rejection_sampling_matches_target_distribution_unbiasedly() {
        let target = vec![(0u32, 0.50f32), (1, 0.30), (2, 0.15), (3, 0.05)];
        let draft = vec![(0u32, 0.10f32), (1, 0.60), (2, 0.10), (3, 0.20)];
        let mut rng = SamplerRng::new(2026_12_25);
        let mut counts = [0usize; 4];
        let n = 200_000usize;
        for _ in 0..n {
            let d = sample_from_probs(&draft, &mut rng).unwrap();
            let (_accepted, out) = speculative_accept_or_resample(d, &target, &draft, &mut rng).unwrap();
            counts[out as usize] += 1;
        }
        for &(tok, expected) in &target {
            let empirical = counts[tok as usize] as f64 / n as f64;
            assert!(
                (empirical - expected as f64).abs() < 0.008,
                "token {tok}: expected {expected:.4}, got {empirical:.4}"
            );
        }
        // Draft token outside target support must never be accepted.
        let mut rng2 = SamplerRng::new(99);
        for _ in 0..1000 {
            let (acc, out) = speculative_accept_or_resample(99, &target, &[(99, 1.0)], &mut rng2).unwrap();
            assert!(!acc);
            assert!(out < 4);
        }
    }

    #[test]
    fn min_p_dry_seq_breakers_edt_and_adaptive_latb_work() {
        // 1. Min-P (p_min=0.05) cuts weak tail tokens while preserving top-1.
        let mut ext = EnhancedSamplingConfig::from_base(SamplingConfig {
            temperature: 1.0,
            top_k: 8,
            top_p: 1.0,
            ..Default::default()
        });
        ext.min_p = 0.05;
        let logits = [5.0f32, 4.5, 0.0, -2.0]; // exp(0-5)=0.0067 < 0.05 -> truncated!
        let probs = distribution_from_logits_enhanced(&logits, &ext, &[], None).unwrap();
        assert_eq!(probs.len(), 2);
        assert_eq!(probs[0].0, 0);
        assert_eq!(probs[1].0, 1);
        let sum: f32 = probs.iter().map(|x| x.1).sum();
        assert!((sum - 1.0).abs() < 1e-5);

        // 2. DRY token-ID seq_breakers stop repetition penalty across JSON/Japanese pause boundaries.
        let breaker_quote = 99u32;
        let hist_broken = [10u32, 11, breaker_quote, 12, 10, 11, breaker_quote, 12];
        // Without breakers, [10, 11, 99, 12] repeats -> match_len >= 3 penalizes next token.
        let un_broken = compute_dry_penalties_with_breakers(&hist_broken, 1.0, 1.75, 3, &[]);
        assert!(!un_broken.is_empty());
        // With breaker=99, backward scan stops at 99 -> match_len = 1 < 3 -> zero false penalty!
        let with_breaker =
            compute_dry_penalties_with_breakers(&hist_broken, 1.0, 1.75, 3, &[breaker_quote]);
        assert!(with_breaker.is_empty());

        // 3. Local EDT lowers temperature for peaked (low-entropy) logits and raises for flat logits.
        let edt = EdtConfig::default();
        let h_low = compute_local_entropy(&[(0, 12.0), (1, 0.0), (2, -1.0)]);
        let h_high = compute_local_entropy(&[(0, 1.0), (1, 0.95), (2, 0.9), (3, 0.85), (4, 0.8), (5, 0.75), (6, 0.7), (7, 0.65)]);
        assert!(h_low < 0.1 && h_high > 1.8);
        let t_low = edt.effective_temperature(h_low);
        let t_high = edt.effective_temperature(h_high);
        assert!(t_low < 0.25 && t_high > 0.65 && t_low < t_high);

        // 4. Adaptive-LATB suppresses foreign-script token below confidence_margin,
        //    but passes high-confidence proper noun exceeding margin.
        let latb = AdaptiveLatbBias::new(vec![1u64 << 2], 5.0, -6.0);
        let mut soft_logits = [4.0f32, 3.0, 4.8]; // foreign token 2 only leads by +0.8 < 5.0 -> penalized!
        latb.apply_to_logits(&mut soft_logits);
        assert!(soft_logits[2] < 0.0 && soft_logits[0] > soft_logits[2]);

        let mut proper_noun_logits = [2.0f32, 1.0, 9.5]; // foreign token 2 leads by +7.5 >= 5.0 -> allowed!
        latb.apply_to_logits(&mut proper_noun_logits);
        assert_eq!(proper_noun_logits[2], 9.5);
    }

    #[test]
    fn regional_mtp_relaxes_only_inner_thought_and_keeps_visible_fields_strict() {
        let target = vec![(0u32, 0.45f32), (1, 0.55)];
        let draft = vec![(0u32, 0.90f32), (1, 0.10)];
        // ratio p(0)/q(0) = 0.50 >= 0.45 -> relaxed inner_thought accepts deterministically!
        let relaxed = Some(MtpRelaxedRegionConfig::default());
        let mut rng_a = SamplerRng::new(12345);
        for _ in 0..32 {
            let (acc, tok) = speculative_accept_or_resample_regional(
                RegionalSpeculativeInput {
                    draft_tok: 0,
                    target_probs: &target,
                    draft_probs: &draft,
                    region: DecodeFieldRegion::InnerThoughtValue,
                    relaxed,
                    draft_token_bytes: Some(b"thinking"),
                },
                &mut rng_a,
            )
            .unwrap();
            assert!(acc && tok == 0);
        }

        // Cross-quote BPE token `","voice":"` MUST force strict Leviathan even in InnerThoughtValue!
        let mut rng_q = SamplerRng::new(777);
        let mut cross_quote_rejects = 0usize;
        for _ in 0..200 {
            let (acc, _) = speculative_accept_or_resample_regional(
                RegionalSpeculativeInput {
                    draft_tok: 0,
                    target_probs: &target,
                    draft_probs: &draft,
                    region: DecodeFieldRegion::InnerThoughtValue,
                    relaxed,
                    draft_token_bytes: Some(br#"","voice":""#),
                },
                &mut rng_q,
            )
            .unwrap();
            if !acc {
                cross_quote_rejects += 1;
            }
        }
        assert!(
            cross_quote_rejects > 60 && cross_quote_rejects < 140,
            "cross-quote BPE token must force ~50% strict Leviathan reject, got {cross_quote_rejects}"
        );

        // Out-of-support draft token MUST NEVER be accepted even in inner_thought!
        let (acc_oos, tok_oos) = speculative_accept_or_resample_regional(
            RegionalSpeculativeInput {
                draft_tok: 77,
                target_probs: &target,
                draft_probs: &[(77, 1.0)],
                region: DecodeFieldRegion::InnerThoughtValue,
                relaxed,
                draft_token_bytes: Some(b"ok"),
            },
            &mut rng_a,
        )
        .unwrap();
        assert!(!acc_oos && tok_oos < 2);

        // User-visible fields MUST stay 100% strictly lossless Leviathan (rejects ~50% when p/q = 0.5).
        let mut rng_b = SamplerRng::new(98765);
        let mut rejected_count = 0usize;
        for _ in 0..200 {
            let (acc, _) = speculative_accept_or_resample_regional(
                RegionalSpeculativeInput {
                    draft_tok: 0,
                    target_probs: &target,
                    draft_probs: &draft,
                    region: DecodeFieldRegion::UserVisibleValue,
                    relaxed,
                    draft_token_bytes: Some(b"reply"),
                },
                &mut rng_b,
            )
            .unwrap();
            if !acc {
                rejected_count += 1;
            }
        }
        assert!(rejected_count > 60 && rejected_count < 140, "expected ~50% strict reject, got {rejected_count}");
    }

    #[test]
    fn adaptive_latb_is_disabled_on_json_keys_and_body_enum_when_region_gated() {
        let latb = AdaptiveLatbBias::new(vec![1u64 << 2], 5.0, -6.0);
        let mut ext = EnhancedSamplingConfig::from_base(SamplingConfig::greedy());
        ext.latb = Some(latb);
        let logits = [4.0f32, 3.0, 4.8];

        // Inside natural-language text value -> LATB active -> foreign token 2 penalized -> chooses 0.
        let p_text = distribution_from_logits_enhanced(&logits, &ext.with_latb_active(true), &[], None).unwrap();
        assert_eq!(p_text[0].0, 0);

        // On JSON key or `"body"` ASCII enum -> LATB inactive -> token 2 preserved untouched!
        let p_key = distribution_from_logits_enhanced(&logits, &ext.with_latb_active(false), &[], None).unwrap();
        assert_eq!(p_key[0].0, 2);
    }
}
