use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Single source of truth fallback L1 sum cap from `wife-infer` / `protocol_contract.json`
/// (real-GPU measured: `L1 >= 10.5` risks repetition and third-person leaks, `L1 >= 18.9` collapses).
pub const DEFAULT_TOTAL_L1_CAP: f64 = wife_infer::w4m::DEFAULT_TOTAL_L1_CAP as f64;

/// Resolve the runtime default total L1 cap from embedded `protocol_contract.json`.
pub fn default_total_l1_cap() -> f64 {
    static CAP: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        serde_json::from_str::<serde_json::Value>(wife_core::embedded_assets::PROTOCOL_CONTRACT_JSON)
            .ok()
            .and_then(|v| v["default_total_l1_cap"].as_f64())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(DEFAULT_TOTAL_L1_CAP)
    })
}

/// Maps canonical ASCII emotion keys (strictly lowercase) for `.w4cv` tensor names.
pub fn canonical_vector_key(raw: &str) -> &str {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("love") {
        return "love";
    }
    if let Some(id) = crate::core_types::emotion_constants::FeelingId::from_card_or_ascii(trimmed) {
        return id.as_str();
    }
    trimmed
}

/// Shared semantic dimensions after loading any physical W4CV layout.
pub use wife_infer::qwen4_runner::W4CV_ORDER as CANONICAL_EMOTIONS_16;

/// Maps a localized or ASCII emotion label to its canonical dimension.
pub fn emotion_dim_index(raw: &str) -> Option<usize> {
    let key = canonical_vector_key(raw);
    CANONICAL_EMOTIONS_16.iter().position(|&k| k == key)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlVectorEntry {
    pub emotion: String,
    /// Optional manifest index. File layout is defined by the W4CV names.
    #[serde(default)]
    pub index: Option<usize>,
    pub per_unit: f64,
    pub max: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlVectorScale {
    pub id: usize,
    pub scale: f32,
}

pub fn vectors(
    feelings: &HashMap<String, f64>,
    table: &[ControlVectorEntry],
) -> Vec<ControlVectorScale> {
    vectors_with_cap(feelings, table, Some(default_total_l1_cap()))
}

pub fn vectors_with_cap(
    feelings: &HashMap<String, f64>,
    table: &[ControlVectorEntry],
    total_l1_cap: Option<f64>,
) -> Vec<ControlVectorScale> {
    let mut wanted: Vec<(usize, f64)> = Vec::new();
    for (i, row) in table.iter().enumerate() {
        let key = canonical_vector_key(&row.emotion);
        let val = feelings
            .get(key)
            .copied()
            .unwrap_or(0.0);
        if val > 0.0 && row.per_unit.is_finite() && row.max.is_finite() {
            let raw = val * row.per_unit;
            if raw.abs() > 0.0 {
                wanted.push((i, raw));
            }
        }
    }
    if wanted.is_empty() {
        return Vec::new();
    }
    let mut factor = 1.0f64;
    for &(i, scale) in &wanted {
        let abs_s = scale.abs();
        if abs_s > 0.0 && table[i].max > 0.0 {
            factor = factor.min(table[i].max / abs_s);
        }
    }
    if let Some(cap) = total_l1_cap {
        if cap.is_finite() && cap >= 0.0 {
            let l1: f64 = wanted.iter().map(|&(_, s)| (s * factor).abs()).sum();
            if l1 > cap && l1 > 0.0 {
                factor *= cap / l1;
            }
        }
    }
    // Matches training: convert to f32 only after the second L1 capping pass completes.
    for (_, scale) in &mut wanted {
        *scale = ((*scale * factor) * 1000.0).round() / 1000.0;
    }
    if let Some(cap) = total_l1_cap.filter(|v| v.is_finite() && *v >= 0.0) {
        let l1: f64 = wanted.iter().map(|(_, s)| s.abs()).sum();
        if l1 > cap {
            for (_, s) in &mut wanted {
                *s = (*s * (cap / l1) * 1000.0).floor() / 1000.0;
            }
        }
    }
    wanted
        .into_iter()
        .filter(|(_, s)| *s != 0.0)
        .map(|(id, scale)| ControlVectorScale {
            id,
            scale: scale as f32,
        })
        .collect()
}

/// Strictly validates the 16-dim control-vector scale table for single-file `.w4cv`: rejects empty names, duplicates, out-of-range/duplicate indices, or non-positive scales.
pub fn validate_table(table: &[ControlVectorEntry]) -> Result<(), String> {
    let his = wife_i18n::his();
    let mut seen = std::collections::HashSet::with_capacity(table.len());
    let mut seen_idx = std::collections::HashSet::with_capacity(table.len());
    for (idx, row) in table.iter().enumerate() {
        let idx_s = idx.to_string();
        let Some(canonical) = emotion_dim_index(&row.emotion) else {
            return Err(his.fmt_error_mind_cv_missing_emotion(&idx_s).into_string());
        };
        if !seen.insert(canonical) {
            return Err(his
                .fmt_error_mind_cv_dup_emotion(&idx_s, &row.emotion)
                .into_string());
        }
        {
            // Keep manifest index validation independent of semantic binding.
            let dim = row.index.unwrap_or(canonical);
            let dim_s = dim.to_string();
            if dim >= CANONICAL_EMOTIONS_16.len() {
                return Err(his
                    .fmt_error_mind_cv_bad_index(&idx_s, &row.emotion, &dim_s)
                    .into_string());
            }
            if !seen_idx.insert(dim) {
                return Err(his
                    .fmt_error_mind_cv_dup_index(&idx_s, &row.emotion, &dim_s)
                    .into_string());
            }
        }
        if !row.per_unit.is_finite() || row.per_unit <= 0.0 {
            let val = row.per_unit.to_string();
            return Err(his
                .fmt_error_mind_cv_bad_per_unit(&idx_s, &row.emotion, &val)
                .into_string());
        }
        if !row.max.is_finite() || row.max <= 0.0 {
            let val = row.max.to_string();
            return Err(his
                .fmt_error_mind_cv_bad_max(&idx_s, &row.emotion, &val)
                .into_string());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(emotion: &str, per_unit: f64, max: f64) -> ControlVectorEntry {
        ControlVectorEntry {
            emotion: emotion.into(),
            index: emotion_dim_index(emotion),
            per_unit,
            max,
        }
    }

    #[test]
    fn test_validate_single_file_w4cv_all_16_dims_including_puzzled_and_angry() {
        let table: Vec<ControlVectorEntry> = CANONICAL_EMOTIONS_16
            .iter()
            .enumerate()
            .map(|(i, name)| ControlVectorEntry {
                emotion: (*name).to_string(),
                index: Some(i),
                per_unit: 2.0,
                max: 4.0,
            })
            .collect();
        assert_eq!(table.len(), 16);
        assert!(validate_table(&table).is_ok());
        assert_eq!(emotion_dim_index("puzzled"), Some(14));
        assert_eq!(emotion_dim_index("angry"), Some(15));

        let mut unknown = table.clone();
        unknown[0].emotion = "unknown".into();
        assert!(validate_table(&unknown).is_err());

        let mut bad_idx = table.clone();
        bad_idx[0].index = Some(16);
        assert!(validate_table(&bad_idx).is_err());

        let mut dup_idx = table.clone();
        dup_idx[0].index=None;
        dup_idx[1].index = Some(0);
        assert!(validate_table(&dup_idx).is_err());
    }

    #[test]
    fn test_vectors_default_l1_cap_enforced_under_multi_emotion_overlap() {
        let table: Vec<ControlVectorEntry> = [
            ("happy", 5.0, 4.5),
            ("shy", 5.0, 4.5),
            ("aroused", 6.0, 5.0),
            ("longing", 4.5, 4.0),
        ]
        .into_iter()
        .map(|(emotion, per_unit, max)| entry(emotion, per_unit, max))
        .collect();
        let mut feelings = HashMap::new();
        feelings.insert("happy".into(), 0.9);
        feelings.insert("shy".into(), 0.85);
        feelings.insert("aroused".into(), 0.85);
        feelings.insert("longing".into(), 0.8);

        // Uncapped would exceed 15.0 L1
        let uncapped = vectors_with_cap(&feelings, &table, None);
        let l1_uncapped: f64 = uncapped.iter().map(|v| (v.scale as f64).abs()).sum();
        assert!(
            l1_uncapped > 10.5,
            "uncapped L1 should exceed 10.5, got {l1_uncapped}"
        );

        // Default vectors() must strictly cap sum(|s_i|) <= 7.5
        let capped = vectors(&feelings, &table);
        let l1_capped: f64 = capped.iter().map(|v| (v.scale as f64).abs()).sum();
        assert_eq!(capped.len(), 4);
        assert!(
            l1_capped <= DEFAULT_TOTAL_L1_CAP + 1e-6,
            "default L1 cap violated: {l1_capped} > {DEFAULT_TOTAL_L1_CAP}"
        );
        assert!(
            l1_capped >= 7.0,
            "cap should preserve full budget near 7.5, got {l1_capped}"
        );

        // Custom model cap (e.g. 4.0)
        let custom = vectors_with_cap(&feelings, &table, Some(4.0));
        let l1_custom: f64 = custom.iter().map(|v| (v.scale as f64).abs()).sum();
        assert!(
            l1_custom <= 4.0 + 1e-6,
            "custom L1 cap violated: {l1_custom}"
        );
    }

    #[test]
    fn test_canonical_vector_key_maps_all_16_canonical_ascii_emotions() {
        for (idx, &ascii) in CANONICAL_EMOTIONS_16.iter().enumerate() {
            assert_eq!(canonical_vector_key(ascii), ascii);
            assert_eq!(emotion_dim_index(ascii), Some(idx));
        }
        assert_eq!(canonical_vector_key("LOVE"), "love");
    }

    #[test]
    fn test_canonical_emotions_16_matches_w4cv_order_identically() {
        assert_eq!(CANONICAL_EMOTIONS_16, wife_infer::qwen4_runner::W4CV_ORDER);
        assert_eq!(CANONICAL_EMOTIONS_16.len(), 16);
        assert_eq!(emotion_dim_index("love"), Some(0));
        assert_eq!(emotion_dim_index("shy"), Some(3));
        assert_eq!(emotion_dim_index("aroused"), Some(6));
        assert_eq!(emotion_dim_index("anxious"), Some(9));
        assert_eq!(emotion_dim_index("angry"), Some(15));
    }

    #[test]
    fn test_protocol_contract_parity() {
        let c: serde_json::Value =
            serde_json::from_str(wife_core::embedded_assets::PROTOCOL_CONTRACT_JSON)
                .expect("valid protocol_contract.json");
        assert_eq!(c["default_total_l1_cap"].as_f64(), Some(DEFAULT_TOTAL_L1_CAP));
        let emotions: Vec<&str> = c["canonical_emotions_16"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(emotions, CANONICAL_EMOTIONS_16);
    }
}
