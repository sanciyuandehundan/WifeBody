//! Integration contract tests against the 6 official B6000 Qwen4-35B-A3B BF16 Golden Reference
//! safetensors suites configured via `WIFE_GOLDEN_DIR`.
//!
//! Uses only the Rust standard library to parse safetensors (8-byte LE header length + JSON +
//! raw payload) - zero extra Cargo dependencies.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use wife_infer::codec::f16_to_f32;
use wife_infer::state::{GDN_CONV_HIST_STEPS, PLE_CONV_HIST_STEPS};
use wife_infer::vision::{
    compute_grid_hw, preprocess_rgb24_patches_cpu, Qwen4VitConfig, RgbFrameView,
};
use wife_infer::w4m::{
    compute_ple_ngram_rows, DEFAULT_HIDDEN_SIZE, DEFAULT_IMAGE_TOKEN_ID,
    DEFAULT_PLE_EOS_TOKEN_ID, DEFAULT_PLE_HEADS, DEFAULT_PLE_HEADS_PER_NGRAM,
    DEFAULT_PLE_NGRAM_SIZE, DEFAULT_VOCAB_SIZE,
};


// ---------------------------------------------------------------------------
// Minimal std-only JSON parser (sufficient for safetensors headers)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool,
    Int(i64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_str(&self) -> &str {
        match self {
            Self::Str(s) => s.as_str(),
            other => panic!("expected JSON string, got {other:?}"),
        }
    }

    fn as_i64(&self) -> i64 {
        match self {
            Self::Int(v) => *v,
            other => panic!("expected JSON integer, got {other:?}"),
        }
    }

    fn as_usize(&self) -> usize {
        usize::try_from(self.as_i64()).expect("JSON integer out of usize range")
    }

    fn as_arr(&self) -> &[JsonVal] {
        match self {
            Self::Arr(a) => a.as_slice(),
            other => panic!("expected JSON array, got {other:?}"),
        }
    }

    fn as_obj(&self) -> &BTreeMap<String, JsonVal> {
        match self {
            Self::Obj(o) => o,
            other => panic!("expected JSON object, got {other:?}"),
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> u8 {
        self.skip_ws();
        self.bytes[self.pos]
    }

    fn expect_byte(&mut self, expected: u8) {
        self.skip_ws();
        let got = self.bytes[self.pos];
        assert_eq!(
            got, expected,
            "JSON syntax error at byte {}: expected '{}', got '{}'",
            self.pos, expected as char, got as char
        );
        self.pos += 1;
    }

    fn parse_str(&mut self) -> String {
        self.expect_byte(b'"');
        let mut out = Vec::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return String::from_utf8(out).expect("invalid UTF-8 in JSON string"),
                b'\\' => {
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0C),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .expect("invalid unicode escape");
                            self.pos += 4;
                            let code = u16::from_str_radix(hex, 16).expect("invalid hex escape");
                            let ch = char::from_u32(code as u32).expect("invalid codepoint");
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        other => panic!("unsupported JSON escape '\\{}'", other as char),
                    }
                }
                _ => out.push(b),
            }
        }
        panic!("unterminated JSON string");
    }

    fn parse_int(&mut self) -> i64 {
        self.skip_ws();
        let start = self.pos;
        if self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap();
        s.parse::<i64>()
            .unwrap_or_else(|e| panic!("invalid JSON int '{s}': {e}"))
    }

    fn parse_value(&mut self) -> JsonVal {
        match self.peek() {
            b'{' => {
                self.pos += 1;
                let mut map = BTreeMap::new();
                if self.peek() == b'}' {
                    self.pos += 1;
                    return JsonVal::Obj(map);
                }
                loop {
                    let k = self.parse_str();
                    self.expect_byte(b':');
                    let v = self.parse_value();
                    map.insert(k, v);
                    match self.peek() {
                        b',' => self.pos += 1,
                        b'}' => {
                            self.pos += 1;
                            break;
                        }
                        other => panic!("expected ',' or '}}' in JSON object, got '{}'", other as char),
                    }
                }
                JsonVal::Obj(map)
            }
            b'[' => {
                self.pos += 1;
                let mut arr = Vec::new();
                if self.peek() == b']' {
                    self.pos += 1;
                    return JsonVal::Arr(arr);
                }
                loop {
                    arr.push(self.parse_value());
                    match self.peek() {
                        b',' => self.pos += 1,
                        b']' => {
                            self.pos += 1;
                            break;
                        }
                        other => panic!("expected ',' or ']' in JSON array, got '{}'", other as char),
                    }
                }
                JsonVal::Arr(arr)
            }
            b'"' => JsonVal::Str(self.parse_str()),
            b't' => {
                assert_eq!(&self.bytes[self.pos..self.pos + 4], b"true");
                self.pos += 4;
                JsonVal::Bool
            }
            b'f' => {
                assert_eq!(&self.bytes[self.pos..self.pos + 5], b"false");
                self.pos += 5;
                JsonVal::Bool
            }
            b'n' => {
                assert_eq!(&self.bytes[self.pos..self.pos + 4], b"null");
                self.pos += 4;
                JsonVal::Null
            }
            b'-' | b'0'..=b'9' => JsonVal::Int(self.parse_int()),
            other => panic!("unexpected JSON byte '{}' at {}", other as char, self.pos),
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal std-only safetensors reader
// ---------------------------------------------------------------------------

struct TensorMeta {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

struct SafeTensorsFile {
    file_name: String,
    tensors: BTreeMap<String, TensorMeta>,
    payload: Vec<u8>,
}

impl SafeTensorsFile {
    fn open(path: &Path) -> Self {
        let raw = fs::read(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        assert!(raw.len() >= 8, "safetensors file too short: {}", path.display());
        let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .expect("safetensors header length overflow");
        assert!(
            data_start <= raw.len(),
            "safetensors header out of bounds: {data_start} > {}",
            raw.len()
        );
        let header_str = std::str::from_utf8(&raw[8..data_start])
            .expect("safetensors header is not valid UTF-8");
        let mut parser = JsonParser::new(header_str);
        let root = parser.parse_value();
        parser.skip_ws();
        assert_eq!(parser.pos, header_str.len(), "trailing bytes in safetensors JSON header");

        let payload = raw[data_start..].to_vec();
        let mut tensors = BTreeMap::new();
        for (name, val) in root.as_obj() {
            if name == "__metadata__" {
                continue;
            }
            let obj = val.as_obj();
            let dtype = obj["dtype"].as_str().to_string();
            let shape: Vec<usize> = obj["shape"].as_arr().iter().map(|v| v.as_usize()).collect();
            let offsets = obj["data_offsets"].as_arr();
            assert_eq!(offsets.len(), 2, "tensor {name} data_offsets len != 2");
            let start = offsets[0].as_usize();
            let end = offsets[1].as_usize();
            assert!(
                start <= end && end <= payload.len(),
                "tensor {name} offsets [{start}, {end}] out of payload bounds {}",
                payload.len()
            );
            let elem_bytes = match dtype.as_str() {
                "U8" | "I8" | "BOOL" => 1usize,
                "F16" | "BF16" | "I16" | "U16" => 2usize,
                "F32" | "I32" | "U32" => 4usize,
                "F64" | "I64" | "U64" => 8usize,
                other => panic!("unsupported safetensors dtype '{other}' on {name}"),
            };
            let numel: usize = shape.iter().copied().product();
            assert_eq!(
                end - start,
                numel * elem_bytes,
                "tensor {name} byte size mismatch: {} vs {} * {}",
                end - start,
                numel,
                elem_bytes
            );
            tensors.insert(
                name.clone(),
                TensorMeta {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        Self {
            file_name: path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("<unknown>")
                .to_string(),
            tensors,
            payload,
        }
    }

    fn meta(&self, name: &str) -> &TensorMeta {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("missing tensor '{name}' in {}", self.file_name))
    }

    fn assert_shape(&self, name: &str, expected_dtype: &str, expected_shape: &[usize]) {
        let m = self.meta(name);
        assert_eq!(
            m.dtype, expected_dtype,
            "{}:{name} dtype mismatch: got {}, expected {expected_dtype}",
            self.file_name, m.dtype
        );
        assert_eq!(
            m.shape.as_slice(),
            expected_shape,
            "{}:{name} shape mismatch: got {:?}, expected {expected_shape:?}",
            self.file_name,
            m.shape
        );
    }

    fn raw_bytes(&self, name: &str) -> &[u8] {
        let m = self.meta(name);
        &self.payload[m.start..m.end]
    }

    fn read_i64_vec(&self, name: &str) -> Vec<i64> {
        let m = self.meta(name);
        assert_eq!(m.dtype, "I64", "{}:{name} expected I64", self.file_name);
        self.raw_bytes(name)
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn read_u64_vec_from_i64(&self, name: &str) -> Vec<u64> {
        let m = self.meta(name);
        assert!(
            m.dtype == "I64" || m.dtype == "U64",
            "{}:{name} expected I64/U64",
            self.file_name
        );
        self.raw_bytes(name)
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn read_i32_vec(&self, name: &str) -> Vec<i32> {
        let m = self.meta(name);
        assert_eq!(m.dtype, "I32", "{}:{name} expected I32", self.file_name);
        self.raw_bytes(name)
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn read_u8_vec(&self, name: &str) -> Vec<u8> {
        let m = self.meta(name);
        assert_eq!(m.dtype, "U8", "{}:{name} expected U8", self.file_name);
        self.raw_bytes(name).to_vec()
    }

    fn read_f16_bits_vec(&self, name: &str) -> Vec<u16> {
        let m = self.meta(name);
        assert_eq!(m.dtype, "F16", "{}:{name} expected F16", self.file_name);
        self.raw_bytes(name)
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn assert_all_floats_finite(&self) -> (usize, usize) {
        let mut float_tensors = 0usize;
        let mut total_elems = 0usize;
        for (name, m) in &self.tensors {
            let bytes = &self.payload[m.start..m.end];
            match m.dtype.as_str() {
                "F32" => {
                    float_tensors += 1;
                    for (idx, chunk) in bytes.chunks_exact(4).enumerate() {
                        let v = f32::from_le_bytes(chunk.try_into().unwrap());
                        assert!(
                            v.is_finite(),
                            "non-finite F32 in {}:{name}[{idx}] = {v}",
                            self.file_name
                        );
                        total_elems += 1;
                    }
                }
                "F16" => {
                    float_tensors += 1;
                    for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
                        let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                        let v = f16_to_f32(bits);
                        assert!(
                            v.is_finite(),
                            "non-finite F16 in {}:{name}[{idx}] bits=0x{bits:04x} ({v})",
                            self.file_name
                        );
                        total_elems += 1;
                    }
                }
                "BF16" => {
                    float_tensors += 1;
                    for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
                        let bits = u16::from_le_bytes(chunk.try_into().unwrap());
                        let v = f32::from_bits((bits as u32) << 16);
                        assert!(
                            v.is_finite(),
                            "non-finite BF16 in {}:{name}[{idx}] bits=0x{bits:04x} ({v})",
                            self.file_name
                        );
                        total_elems += 1;
                    }
                }
                _ => {}
            }
        }
        (float_tensors, total_elems)
    }
}

#[test]
#[ignore = "requires local model weights (run with --release -- --ignored)"]
fn official_b6000_golden_contract_and_ple_hash_bit_exact() {
    let Ok(golden_dir) = std::env::var("WIFE_GOLDEN_DIR") else {
        eprintln!("[skip] WIFE_GOLDEN_DIR not set");
        return;
    };
    let dir = Path::new(&golden_dir);
    if !dir.is_dir() {
        eprintln!("[skip] official golden dir not present: {}", dir.display());
        return;
    }

    // 1. Load all 6 official golden suites and verify zero NaN/Inf across every float tensor.
    let f_l0 = SafeTensorsFile::open(&dir.join("golden_l0_gdn.safetensors"));
    let f_l1 = SafeTensorsFile::open(&dir.join("golden_l1_ple.safetensors"));
    let f_l3 = SafeTensorsFile::open(&dir.join("golden_l3_qsa.safetensors"));
    let f_mtp = SafeTensorsFile::open(&dir.join("golden_blk40_mtp.safetensors"));
    let f_vit = SafeTensorsFile::open(&dir.join("golden_vit_27l.safetensors"));
    let f_e2e = SafeTensorsFile::open(&dir.join("golden_e2e_16tok.safetensors"));

    let mut total_float_tensors = 0usize;
    let mut total_float_elems = 0usize;
    for st in [&f_l0, &f_l1, &f_l3, &f_mtp, &f_vit, &f_e2e] {
        let (nt, ne) = st.assert_all_floats_finite();
        println!(
            "[golden] {} verified: {} tensors, {} float tensors ({} finite elems)",
            st.file_name,
            st.tensors.len(),
            nt,
            ne
        );
        total_float_tensors += nt;
        total_float_elems += ne;
    }

    // 2. Verify core dimensions align with wife_infer constants & architecture contracts.
    let gdn_d = 128usize;
    let gdn_nv = 32usize;
    let gdn_conv_dim = 8192usize;
    let hc_count = 4usize;

    // l0_gdn
    f_l0.assert_shape("state_init", "F32", &[gdn_nv, gdn_d, gdn_d]);
    f_l0.assert_shape("state_after_prefill", "F32", &[gdn_nv, gdn_d, gdn_d]);
    f_l0.assert_shape("state_after_decode", "F32", &[gdn_nv, gdn_d, gdn_d]);
    f_l0.assert_shape("conv_init", "F32", &[gdn_conv_dim, GDN_CONV_HIST_STEPS]);
    f_l0.assert_shape("conv_after_prefill", "F32", &[gdn_conv_dim, GDN_CONV_HIST_STEPS]);
    f_l0.assert_shape("conv_after_decode", "F32", &[gdn_conv_dim, GDN_CONV_HIST_STEPS]);
    f_l0.assert_shape("x_prefill", "F32", &[64, DEFAULT_HIDDEN_SIZE]);
    f_l0.assert_shape("y_prefill", "F32", &[64, DEFAULT_HIDDEN_SIZE]);
    f_l0.assert_shape("x_decode", "F32", &[1, DEFAULT_HIDDEN_SIZE]);
    f_l0.assert_shape("y_decode", "F32", &[1, DEFAULT_HIDDEN_SIZE]);

    // l1_ple
    f_l1.assert_shape("ple_multipliers", "I64", &[DEFAULT_PLE_NGRAM_SIZE]);
    f_l1.assert_shape("ple_head_offsets", "I64", &[DEFAULT_PLE_HEADS]);
    f_l1.assert_shape("ple_head_vocab_sizes", "I64", &[DEFAULT_PLE_HEADS]);
    f_l1.assert_shape("tokens", "I64", &[12]);
    f_l1.assert_shape("is_image", "U8", &[12]);
    f_l1.assert_shape("ple_row_ids", "I64", &[12, DEFAULT_PLE_HEADS]);
    f_l1.assert_shape("conv_hist_init", "F32", &[gdn_conv_dim, PLE_CONV_HIST_STEPS]);
    f_l1.assert_shape("conv_hist_output", "F32", &[gdn_conv_dim, PLE_CONV_HIST_STEPS]);
    f_l1.assert_shape("ple_emb_input", "F32", &[12, DEFAULT_HIDDEN_SIZE]);
    f_l1.assert_shape("ple_gate", "F32", &[12, hc_count]);
    f_l1.assert_shape("res_hc_input", "F32", &[12, hc_count, DEFAULT_HIDDEN_SIZE]);
    f_l1.assert_shape("res_hc_output", "F32", &[12, hc_count, DEFAULT_HIDDEN_SIZE]);

    // l3_qsa
    f_l3.assert_shape("pos_short", "I64", &[3, 130]);
    f_l3.assert_shape("pos_long", "I64", &[3, 2055]);
    f_l3.assert_shape("idx_scores_long_last", "F32", &[513]);
    f_l3.assert_shape("idx_scores_short_last", "F32", &[32]);
    f_l3.assert_shape("pooled_k_long_head", "F32", &[16, 128]);
    f_l3.assert_shape("pooled_k_short", "F32", &[32, 128]);
    f_l3.assert_shape("x_short", "F16", &[130, DEFAULT_HIDDEN_SIZE]);
    f_l3.assert_shape("y_short", "F32", &[130, DEFAULT_HIDDEN_SIZE]);
    f_l3.assert_shape("x_long", "F16", &[2055, DEFAULT_HIDDEN_SIZE]);
    f_l3.assert_shape("x_long_tail", "F32", &[16, DEFAULT_HIDDEN_SIZE]);
    f_l3.assert_shape("y_long_tail", "F32", &[16, DEFAULT_HIDDEN_SIZE]);

    // blk40_mtp
    f_mtp.assert_shape("token_ids", "I64", &[4]);
    f_mtp.assert_shape("res_hc_input", "F32", &[4, hc_count, DEFAULT_HIDDEN_SIZE]);
    f_mtp.assert_shape("res_hc_output", "F32", &[4, hc_count, DEFAULT_HIDDEN_SIZE]);
    f_mtp.assert_shape("result_norm", "F32", &[4, DEFAULT_HIDDEN_SIZE]);
    f_mtp.assert_shape("top10_ids", "I64", &[4, 10]);
    f_mtp.assert_shape("top10_probs", "F32", &[4, 10]);
    for &id in &f_mtp.read_i64_vec("top10_ids") {
        assert!(
            id >= 0 && (id as usize) < DEFAULT_VOCAB_SIZE,
            "blk40_mtp top10_id out of vocab range: {id}"
        );
    }

    // vit_27l
    let vit_cfg = Qwen4VitConfig::qwen4_35b_default();
    f_vit.assert_shape("rgb_input", "F16", &[3, 512, 768]);
    f_vit.assert_shape("grid_hw", "I32", &[2]);
    f_vit.assert_shape("vit_pre_merger", "F16", &[1536, vit_cfg.hidden_size]);
    f_vit.assert_shape("vit_merged_output", "F32", &[384, vit_cfg.out_hidden_size]);

    // e2e_16tok
    f_e2e.assert_shape("prompt_tokens", "I64", &[16]);
    f_e2e.assert_shape("final_res_hc", "F32", &[16, hc_count, DEFAULT_HIDDEN_SIZE]);
    f_e2e.assert_shape("result_norm", "F32", &[16, DEFAULT_HIDDEN_SIZE]);
    f_e2e.assert_shape("logits_fp16", "F16", &[16, DEFAULT_VOCAB_SIZE]);
    f_e2e.assert_shape("top10_ids", "I64", &[16, 10]);
    f_e2e.assert_shape("top10_probs", "F32", &[16, 10]);
    for &id in &f_e2e.read_i64_vec("top10_ids") {
        assert!(
            id >= 0 && (id as usize) < DEFAULT_VOCAB_SIZE,
            "e2e_16tok top10_id out of vocab range: {id}"
        );
    }

    // 3. Bit-exact 12 x 16 = 192 PLE 64-bit row ID contract against official B6000 export.
    let ple_multipliers = f_l1.read_u64_vec_from_i64("ple_multipliers");
    let ple_head_offsets = f_l1.read_u64_vec_from_i64("ple_head_offsets");
    let ple_head_vocab_sizes = f_l1.read_u64_vec_from_i64("ple_head_vocab_sizes");
    let tokens = f_l1.read_i64_vec("tokens");
    let is_image: Vec<bool> = f_l1.read_u8_vec("is_image").into_iter().map(|b| b != 0).collect();
    let expected_rows_flat = f_l1.read_u64_vec_from_i64("ple_row_ids");
    assert_eq!(expected_rows_flat.len(), 12 * DEFAULT_PLE_HEADS);

    let got_rows = compute_ple_ngram_rows(
        &tokens,
        Some(&is_image),
        &ple_multipliers,
        &ple_head_offsets,
        &ple_head_vocab_sizes,
        DEFAULT_PLE_EOS_TOKEN_ID,
        DEFAULT_IMAGE_TOKEN_ID,
        DEFAULT_PLE_NGRAM_SIZE,
        DEFAULT_PLE_HEADS_PER_NGRAM,
    )
    .expect("compute_ple_ngram_rows failed on official golden inputs");

    assert_eq!(got_rows.len(), 12);
    let mut matched = 0usize;
    for (t_idx, row) in got_rows.iter().enumerate() {
        assert_eq!(row.len(), DEFAULT_PLE_HEADS);
        for (h_idx, &got_id) in row.iter().enumerate() {
            let exp_id = expected_rows_flat[t_idx * DEFAULT_PLE_HEADS + h_idx];
            assert_eq!(
                got_id, exp_id,
                "PLE row_id mismatch at token={t_idx} head={h_idx}: got={got_id}, official={exp_id}"
            );
            matched += 1;
        }
    }
    assert_eq!(matched, 192);
    println!(
        "[golden] PLE 16-head hash bit-exact match: {matched}/192 64-bit row IDs (100%)"
    );

    // 4. Feed official vit_27l rgb_input [3, 512, 768] into wife_infer::vision grid & preprocess.
    let official_grid_hw = f_vit.read_i32_vec("grid_hw");
    assert_eq!(official_grid_hw, vec![32, 48]);

    let height = 512usize;
    let width = 768usize;
    let rgb_chw_f16 = f_vit.read_f16_bits_vec("rgb_input");
    let plane = height * width;
    assert_eq!(rgb_chw_f16.len(), 3 * plane);

    // Convert normalized CHW F16 [-1, 1] -> packed RGB24 HWC [height, width, 3].
    let mut rgb24 = vec![0u8; plane * 3];
    for c in 0..3 {
        for y in 0..height {
            for x in 0..width {
                let norm = f16_to_f32(rgb_chw_f16[c * plane + y * width + x]);
                let px = ((norm * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                rgb24[(y * width + x) * 3 + c] = px;
            }
        }
    }

    let frame = RgbFrameView::new(width as u32, height as u32, &rgb24)
        .expect("RgbFrameView::new failed on vit_27l frame");
    let (grid_h, grid_w) = compute_grid_hw(&vit_cfg, frame.width, frame.height)
        .expect("compute_grid_hw failed");
    assert_eq!([grid_h, grid_w], [32, 48]);
    assert_eq!(
        [grid_h as i32, grid_w as i32],
        [official_grid_hw[0], official_grid_hw[1]]
    );

    let ((prep_h, prep_w), patches) = preprocess_rgb24_patches_cpu(&vit_cfg, frame)
        .expect("preprocess_rgb24_patches_cpu failed");
    assert_eq!([prep_h, prep_w], [32, 48]);
    let num_patches = prep_h * prep_w;
    let merged_tokens = (prep_h / vit_cfg.spatial_merge_size) * (prep_w / vit_cfg.spatial_merge_size);
    let patch_dim = 3 * vit_cfg.temporal_patch_size * vit_cfg.patch_size * vit_cfg.patch_size;
    assert_eq!(num_patches, 1536);
    assert_eq!(merged_tokens, 384);
    assert_eq!(patches.len(), num_patches * patch_dim);

    // Verify preprocessed patches are finite, preserve temporal duplication, and roundtrip rgb_input.
    let p = vit_cfg.patch_size;
    let tp = vit_cfg.temporal_patch_size;
    let m = vit_cfg.spatial_merge_size;
    let gm_w = prep_w / m;
    let mut max_abs_err = 0.0f32;
    for n in 0..num_patches {
        let mut tmp = n;
        let mw = tmp % m;
        tmp /= m;
        let mh = tmp % m;
        tmp /= m;
        let gwm = tmp % gm_w;
        let ghm = tmp / gm_w;
        for ch in 0..3 {
            for py in 0..p {
                for px in 0..p {
                    let y = (ghm * m + mh) * p + py;
                    let x = (gwm * m + mw) * p + px;
                    let orig = f16_to_f32(rgb_chw_f16[ch * plane + y * width + x]);
                    let d0 = ((ch * tp) * p + py) * p + px;
                    let d1 = ((ch * tp + 1) * p + py) * p + px;
                    let v0 = patches[n * patch_dim + d0];
                    let v1 = patches[n * patch_dim + d1];
                    assert!(v0.is_finite());
                    assert_eq!(v0.to_bits(), v1.to_bits(), "temporal patch duplication mismatch");
                    let err = (v0 - orig).abs();
                    if err > max_abs_err {
                        max_abs_err = err;
                    }
                }
            }
        }
    }
    assert!(
        max_abs_err <= (1.0 / 127.5) + 1e-3,
        "ViT preprocess roundtrip error too large: {max_abs_err}"
    );
    println!(
        "[golden] vit_27l grid_hw=[{prep_h},{prep_w}] num_patches={num_patches} merged_tokens={merged_tokens} max_u8_roundtrip_err={max_abs_err:.6}"
    );
    println!(
        "[golden] ALL 6 official suites passed ({total_float_tensors} float tensors, {total_float_elems} finite elems)"
    );
}
