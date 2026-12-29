//! Shared construction of speaker and conditioning rows. The speculative
//! pass ends before any text token, sampling, LACI decision or audio output.

use super::*;

pub(super) struct VoiceInput<'a> {
    pub req: &'a Zonos3SynthRequest,
    pub ref_codes: Option<(Vec<i32>, usize)>,
    pub spk_emb: &'a Option<Vec<f32>>,
    pub steer_ref0: Option<&'a HashMap<usize, Vec<f32>>>,
}

pub(super) struct VoiceStart {
    pub rows: Vec<i32>,
    pub lead_rows: usize,
    pub spk_row: Option<usize>,
    pub cond_rows: Vec<(usize, usize)>,
    pub ctx_frames: usize,
    pub ctx_codes_tail: Option<Vec<i32>>,
    pub primed_codec: Option<Arc<ReferenceContext>>,
    pub cache: LmCache,
    pub prefix_hit: bool,
    pub bridge_overlap_pcm: Option<Vec<f32>>,
}

impl Zonos3Runtime {
    /// Prepare a validated reference while waiting for the spoken text.
    /// Predictions with text spans must wait for the real text alignment.
    /// The actual request rechecks all controls and the file revision.
    pub fn prepare_reference(
        &self, req: &Zonos3SynthRequest, cancel: &AtomicBool,
    ) -> Result<()> {
        let Some((codes, frames)) = req.voice.reference_codes.as_ref() else { return Ok(()) };
        if req.voice_revision.is_none() || req.voice.voice_name.is_some()
            || req.voice.speaker_mode.as_deref() == Some("embedding")
            || !req.control_spans.is_empty()
        {
            return Ok(());
        }
        self.ensure_loaded_cancellable(cancel)?;
        let eng = self.get_loaded_arc()?;
        let c = &eng.lm.cfg;
        let reference = Self::validate_reference_codes(
            codes, *frames, c.n_codebooks, c.codebook_size, c.reference_max_frames, "voice",
        )?;
        // A warm clause with updated body controls should keep its existing
        // snapshot until the actual request determines which controls apply.
        if eng.prefix.lock().as_ref().is_some_and(|p| {
            req.voice_revision.as_ref().is_some_and(|r| Arc::ptr_eq(r, &p.revision))
                && p.codes.as_ref() == Some(&reference)
        }) {
            return Ok(());
        }
        Self::validate_steering(c, req)?;
        let deltas = eng.steering.resolve_frame_deltas(req, 0);
        self.start_voice(
            &eng, VoiceInput {
                req, ref_codes: Some(reference), spk_emb: &None,
                steer_ref0: (!deltas.is_empty()).then_some(&deltas),
            }, &mut FfnScratch::default(), cancel,
        )?;
        Ok(())
    }

    pub(super) fn start_voice(
        &self, eng: &LoadedEngine, input: VoiceInput<'_>,
        scratch: &mut FfnScratch, cancel: &AtomicBool,
    ) -> Result<VoiceStart> {
        let VoiceInput { req, ref_codes, spk_emb, steer_ref0 } = input;
        let c = &eng.lm.cfg;
        let n = c.n_codebooks;
        let width = n + 1;
        let pad = c.audio_pad_id;
        let text_pad = c.text_vocab;
        let cond_ids = Self::resolve_condition_ids(eng, req);

        // Extract left-context for codec stream call 0 when decode_context is enabled.
        // Adjacent clauses in the same turn prefer the trailing 12..=20 frames from the previous
        // clause (explicit `bridge_context_codes` or session-matched `eng.bridge_tail`) while
        // keeping the LM prefix anchored to the static speaker reference.
        let mut used_clause_bridge = false;
        let mut bridge_overlap_pcm: Option<Vec<f32>> = None;
        let (ctx_frames, ctx_codes_tail): (usize, Option<Vec<i32>>) = if req.decode_context {
            if let Some((ref b_codes, b_frames)) = req.bridge_context_codes {
                if b_frames > 0 && b_codes.len() == b_frames * n {
                    let cap = req
                        .decode_context_frames
                        .filter(|&v| v > 0)
                        .unwrap_or(ZONOS3_BRIDGE_DEFAULT_FRAMES)
                        .clamp(ZONOS3_BRIDGE_MIN_FRAMES, ZONOS3_BRIDGE_MAX_FRAMES);
                    let take_f = b_frames.min(cap);
                    let start_f = b_frames - take_f;
                    used_clause_bridge = true;
                    (take_f, Some(b_codes[start_f * n..b_frames * n].to_vec()))
                } else {
                    (0, None)
                }
            } else if let Some((b_codes, b_frames, tail_pcm)) = eng.resolve_session_bridge(req) {
                let cap = req
                    .decode_context_frames
                    .filter(|&v| v > 0)
                    .unwrap_or(ZONOS3_BRIDGE_DEFAULT_FRAMES)
                    .clamp(ZONOS3_BRIDGE_MIN_FRAMES, ZONOS3_BRIDGE_MAX_FRAMES);
                let take_f = b_frames.min(cap);
                let start_f = b_frames - take_f;
                used_clause_bridge = true;
                if !tail_pcm.is_empty() {
                    bridge_overlap_pcm = Some(tail_pcm);
                }
                (take_f, Some(b_codes[start_f * n..b_frames * n].to_vec()))
            } else {
                let req_ctx = req
                    .decode_context_frames
                    .filter(|&v| v > 0)
                    .unwrap_or(eng.decode_context_frames);
                let f_cnt = ref_codes.as_ref().map(|(_, f)| (*f).min(req_ctx)).unwrap_or(0);
                let tail = if f_cnt > 0 {
                    ref_codes.as_ref().map(|(codes, f)| {
                        let start_f = f - f_cnt;
                        codes[start_f * n..(*f) * n].to_vec()
                    })
                } else {
                    None
                };
                (f_cnt, tail)
            }
        } else {
            (0, None)
        };

        // Text and generated silence rows always remain in the suffix.
        let prefix = eng.prefix.lock().clone()
            .filter(|p| p.matches(req, &ref_codes, spk_emb, &cond_ids));
        let mut rows: Vec<i32> = Vec::new();
        let mut spk_row: Option<usize> = None;
        if let Some(hit) = prefix.as_ref() {
            rows.extend_from_slice(&hit.rows);
        } else {
            if spk_emb.is_some() {
                spk_row = Some(0);
                let mut blank = vec![pad; width];
                blank[n] = text_pad;
                rows.extend_from_slice(&blank);
            }
            if let Some((ref codes, frames)) = ref_codes {
                let prefix_len = frames + n - 1;
                let sheared = shear_rows(codes, frames, n, pad, prefix_len);
                for r in 0..prefix_len {
                    rows.extend_from_slice(&sheared[r * n..(r + 1) * n]);
                    rows.push(text_pad);
                }
            }
        }
        let lead_rows = rows.len() / width;
        let cond_start = lead_rows;
        let cond_rows: Vec<(usize, usize)> = cond_ids
            .iter()
            .enumerate()
            .map(|(i, &b)| (cond_start + i, b))
            .collect();
        for _ in 0..cond_ids.len() {
            let mut blank = vec![pad; width];
            blank[n] = text_pad;
            rows.extend_from_slice(&blank);
        }
        let mut cache = prefix.as_ref().map_or_else(|| LmCache::new(c), |p| p.cache.clone());
        // A multiple of four preserves the shared GEMM kernel's row grouping
        // for every suffix. Leave partial groups with the text-dependent rows.
        let aligned = (lead_rows + cond_ids.len()) / 4 * 4;
        let primed_codec = if used_clause_bridge {
            ctx_codes_tail
                .as_deref()
                .map(|codes| eng.transient_bridge_context(codes, &self.pool, cancel))
                .transpose()?
        } else if req.voice_revision.is_some() && aligned > 0 {
            ctx_codes_tail
                .as_deref()
                .map(|codes| eng.reference_context(codes, &self.pool, cancel))
                .transpose()?
        } else {
            None
        };
        if let Some(revision) = req.voice_revision.as_ref().filter(|_| prefix.is_none()) {
            if aligned > 0 {
                eng.lm.forward(
                    &rows[..aligned * width], aligned, &mut cache,
                    spk_row.and_then(|r| spk_emb.as_deref().map(|v| (r, v))),
                    &cond_rows, steer_ref0, 0, Some(&self.pool), scratch, cancel, None, true, None,
                )?;
                *eng.prefix.lock() = Some(Arc::new(PrefixSnapshot {
                    revision: Arc::clone(revision),
                    codes: ref_codes.clone(),
                    embedding: spk_emb.clone(),
                    conditions: cond_ids,
                    controls: req.controls.clone(),
                    control_spans: req.control_spans.clone(),
                    control_span_rate: req.control_span_rate,
                    control_span_follow_reading: req.control_span_follow_reading,
                    control_span_lead: req.control_span_lead,
                    control_span_lag: req.control_span_lag,
                    extra: req.extra_steering.clone(),
                    language: req.language.clone(),
                    whisper: req.whisper_ja_dose,
                    hold: req.steer_hold,
                    speaker_cfg_scale: req.speaker_cfg_scale,
                    controls_cfg_scale: req.controls_cfg_scale,
                    laci: req.laci.clone(),
                    decode_context: req.decode_context,
                    decode_context_frames: req.decode_context_frames,
                    short_text: req.short_text,
                    start_immediately: req.start_immediately,
                    rows: rows[..lead_rows * width].to_vec(),
                    cache: cache.clone(),
                }));
            }
        }
        Ok(VoiceStart {
            rows, lead_rows, spk_row, cond_rows, ctx_frames, ctx_codes_tail,
            primed_codec, cache, prefix_hit: prefix.is_some(), bridge_overlap_pcm,
        })
    }
}
