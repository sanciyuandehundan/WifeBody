//! Qwen4 effort-off wire formatting, incremental foreground/auxiliary BPE prompt
//! caches, multimodal image prompt splicing, and delivered-speech rollback parsing.

use std::sync::Arc;

use serde_json::json;
use wife_infer::engine::LivingBrain;
use wife_mind::brain::TurnRequest;

pub(super) const ASSISTANT_START: &str = "<|im_start|>assistant\n<think></think>";

/// Resolve optional `I1_prefill4` assistant prefix strictly for unconstrained dialogue channels.
/// Never applies to JSON Schema FSM auxiliary tasks or `subtitle`.
pub(super) fn effective_assistant_prefill<'a>(req: &'a TurnRequest, logical_task: &str) -> Option<&'a str> {
    if req.schema.is_some() || !wife_infer::w4m::TaskFamily::is_dialogue(logical_task) {
        return None;
    }
    req.assistant_prefill.as_deref().filter(|s| !s.is_empty())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Part<'a> {
    Message(&'a str, &'a str),
    Generation,
}

impl Part<'_> {
    pub(super) fn render(self) -> String {
        match self {
            Self::Message("assistant", body) => format!("{ASSISTANT_START}{body}<|im_end|>\n"),
            Self::Message(role, body) => format!("<|im_start|>{role}\n{body}<|im_end|>\n"),
            Self::Generation => ASSISTANT_START.to_owned(),
        }
    }
}

fn prompt_parts(messages: &[(String, String)]) -> impl Iterator<Item = Part<'_>> {
    let explicit = messages.first().is_some_and(|(role, content)| {
        matches!(role.as_str(), "system" | "developer")
            && content.starts_with("Reasoning effort is set to ")
    });
    (!explicit).then_some(Part::Message("system", "Reasoning effort is set to off."))
        .into_iter().chain(messages.iter().map(|(role, body)| match role.as_str() {
            "developer" => Part::Message("system", body),
            "assistant" => Part::Message("assistant", body.trim()),
            role => Part::Message(role, body),
        })).chain(std::iter::once(Part::Generation))
}

pub fn flatten_messages(messages: &[(String, String)]) -> String {
    prompt_parts(messages).map(Part::render).collect()
}

struct RenderedBlock {
    role: Option<String>,
    rendered: String,
    pub(super) ids: Vec<u32>,
}

impl RenderedBlock {
    fn matches(&self, part: Part<'_>) -> bool {
        match (self.role.as_deref(), part) {
            (None, Part::Generation) => true,
            (Some(role), Part::Message(next, body)) if role == next => {
                let header = if role == "assistant" { ASSISTANT_START.len() }
                    else { "<|im_start|>".len() + role.len() + 1 };
                &self.rendered[header..self.rendered.len() - "<|im_end|>\n".len()] == body
            }
            _ => false,
        }
    }
}

#[derive(Default)]
pub(super) struct PromptCache {
    blocks: Vec<Arc<RenderedBlock>>,
    tokenizer: std::sync::Weak<wife_infer::Qwen4Tokenizer>,
    pub(super) cross_message: bool,
}

#[derive(Default)]
pub(super) struct PromptTokens {
    pub(super) ids: Vec<u32>,
    pub(super) header: usize,
    pub(super) system: usize,
    pub(super) history: usize,
    pub(super) hits: usize,
}

impl PromptCache {
    // Every block ends in a newline and the next starts with an atomic im_start.
    // Only an added token spanning that exact seam can defeat this boundary.
    pub(super) fn has_cross_message_token(config: &serde_json::Value) -> bool {
        let files = &config["tokenizer_files"];
        let embedded = |key: &str| files[key].as_str()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok());
        let model = embedded("tokenizer.json");
        let model = model.as_ref().unwrap_or(&config["tokenizer"]);
        let added = embedded("tokenizer_config.json").unwrap_or_default();
        model["added_tokens"].as_array().into_iter().flatten()
            .chain(added["added_tokens_decoder"].as_object().into_iter().flat_map(|m| m.values()))
            .any(|v| v["content"].as_str().is_some_and(|s| s.contains("\n<")))
    }

    pub(super) fn encode(&mut self, living: &LivingBrain, messages: &[(String, String)]) -> PromptTokens {
        let Some(tokenizer) = living.tokenizer.as_ref() else {
            return PromptTokens::default();
        };
        if !self.tokenizer.ptr_eq(&Arc::downgrade(tokenizer)) {
            self.blocks.clear();
            self.tokenizer = Arc::downgrade(tokenizer);
            self.cross_message = living.gpu_runner.as_ref()
                .is_some_and(|r| Self::has_cross_message_token(r.tokenizer_config_json()));
        }
        self.encode_blocks(tokenizer, messages)
    }

    pub(super) fn encode_blocks(&mut self, tokenizer: &wife_infer::Qwen4Tokenizer, messages: &[(String, String)]) -> PromptTokens {
        if self.cross_message {
            let ids = tokenizer.encode(&flatten_messages(messages));
            let sys_parts: String = prompt_parts(messages)
                .take_while(|p| matches!(p, Part::Message("system", _)))
                .map(Part::render)
                .collect();
            let sys_ids = if sys_parts.is_empty() {
                Vec::new()
            } else {
                tokenizer.encode(&sys_parts)
            };
            let system = if ids.starts_with(&sys_ids) { sys_ids.len() } else { 0 };
            return PromptTokens {
                ids,
                system,
                history: system,
                ..Default::default()
            };
        }
        let mut out = PromptTokens::default();
        let mut blocks = Vec::with_capacity(messages.len() + 2);
        let mut parts = prompt_parts(messages).peekable();
        let mut system = true;
        while let Some(part) = parts.next() {
            let prior = self.blocks.get(blocks.len()).filter(|b| b.matches(part))
                .or_else(|| self.blocks.last().filter(|b| b.matches(part)));
            let block = if let Some(hit) = prior {
                out.hits += hit.ids.len();
                Arc::clone(hit)
            } else {
                let rendered = part.render();
                let role = match part { Part::Message(r, _) => Some(r.to_owned()), Part::Generation => None };
                Arc::new(RenderedBlock { role, ids: tokenizer.encode(&rendered), rendered })
            };
            if matches!(parts.peek(), Some(Part::Generation)) {
                out.history = out.ids.len();
            }
            out.ids.extend_from_slice(&block.ids);
            system &= matches!(part, Part::Message("system", _));
            if system {
                if blocks.is_empty() { out.header = out.ids.len(); }
                out.system = out.ids.len();
            }
            blocks.push(block);
        }
        self.blocks = blocks;
        out.history = out.history.max(out.system);
        out
    }
}

/// Dedicated bounded token cache for immutable auxiliary system/task prompt blocks so alternating
/// aux tasks (`subtitle`, `listen`, `reflect`, `act`) reuse BPE-encoded prefixes without thrashing
/// the foreground conversation `PromptCache`.
#[derive(Default)]
pub(super) struct AuxPromptCache {
    blocks: std::collections::HashMap<String, Arc<Vec<u32>>>,
    order: std::collections::VecDeque<String>,
    tokenizer: std::sync::Weak<wife_infer::Qwen4Tokenizer>,
    cross_message: bool,
    #[cfg(test)]
    pub(super) block_hits: usize,
}

const AUX_PROMPT_CACHE_MAX_BLOCKS: usize = 32;

impl AuxPromptCache {
    pub(super) fn encode(&mut self, living: &LivingBrain, messages: &[(String, String)]) -> Vec<u32> {
        let Some(tokenizer) = living.tokenizer.as_ref() else {
            return Vec::new();
        };
        if !self.tokenizer.ptr_eq(&Arc::downgrade(tokenizer)) {
            self.blocks.clear();
            self.order.clear();
            self.tokenizer = Arc::downgrade(tokenizer);
            self.cross_message = living
                .gpu_runner
                .as_ref()
                .is_some_and(|r| PromptCache::has_cross_message_token(r.tokenizer_config_json()));
        }
        self.encode_with_tokenizer(tokenizer, messages)
    }

    pub(super) fn encode_with_tokenizer(
        &mut self,
        tokenizer: &wife_infer::Qwen4Tokenizer,
        messages: &[(String, String)],
    ) -> Vec<u32> {
        if self.cross_message {
            return tokenizer.encode(&flatten_messages(messages));
        }
        let mut ids = Vec::new();
        for part in prompt_parts(messages) {
            let rendered = part.render();
            // Cache immutable system/generation prefix blocks; dynamic user turns encode directly.
            let cacheable = matches!(part, Part::Message("system", _) | Part::Generation);
            if cacheable {
                if let Some(hit) = self.blocks.get(&rendered) {
                    #[cfg(test)]
                    {
                        self.block_hits += 1;
                    }
                    ids.extend_from_slice(hit);
                    continue;
                }
                let encoded = Arc::new(tokenizer.encode(&rendered));
                ids.extend_from_slice(&encoded);
                while self.blocks.len() >= AUX_PROMPT_CACHE_MAX_BLOCKS {
                    if let Some(oldest) = self.order.pop_front() {
                        self.blocks.remove(&oldest);
                    } else {
                        break;
                    }
                }
                self.order.push_back(rendered.clone());
                self.blocks.insert(rendered, encoded);
            } else {
                ids.extend(tokenizer.encode(&rendered));
            }
        }
        ids
    }
}

/// Use the same system, role and assistant boundaries as a text turn.
/// Before and after the image are separate BPE runs because the device
/// supplies atomic vision delimiters. Never search untrusted text for them.
pub(super) fn image_prompt(
    tokenizer: &wife_infer::Qwen4Tokenizer, messages: &[(String, String)],
) -> Result<(PromptTokens, usize), String> {
    let parts: Vec<_> = prompt_parts(messages).collect();
    let target = parts.iter().rposition(|p| matches!(p, Part::Message("user", _)))
        .ok_or_else(|| "image requires a user message".to_owned())?;
    let mut wire = PromptTokens::default();
    let mut front = true;
    let mut position = None;
    for (index, &part) in parts.iter().enumerate() {
        if index + 2 == parts.len() { wire.history = wire.ids.len(); }
        let formatted = part.render();
        if index == target {
            let header = "<|im_start|>user\n";
            let tail = formatted.strip_prefix(header).ok_or("missing image role")?;
            wire.ids.extend(tokenizer.encode(header));
            position = Some(wire.ids.len());
            wire.ids.extend(tokenizer.encode(tail));
        } else {
            wire.ids.extend(tokenizer.encode(&formatted));
        }
        front &= matches!(part, Part::Message("system", _));
        if front {
            if index == 0 { wire.header = wire.ids.len(); }
            wire.system = wire.ids.len();
        }
    }
    wire.history = wire.history.max(wire.system);
    Ok((wire, position.ok_or("missing image position")?))
}

pub(super) fn task_boundary(ids: &[u32], im_start: u32) -> usize {
    ids.iter().enumerate().rev().filter(|(_, id)| **id == im_start)
        .nth(1).map_or(0, |(i, _)| i)
}

/// Map playback bytes to the wire fields that actually produced them. Only
/// committed speech is serialized. The next host render remains authoritative.
pub(super) fn delivered_body(raw: &str, full: &str, heard: &str, _bilingual: bool) -> Option<String> {
    if !full.starts_with(heard) { return None; }
    if raw == full && raw.trim() == heard.trim() {
        return Some(heard.trim().to_owned());
    }
    let field = "voice";
    let value = serde_json::from_str::<serde_json::Value>(raw);
    let mut partial;
    let (primary, follow) = match &value {
        Ok(v) => {
            if v.get("reply").is_some() { return None; }
            (v[field].as_str()?, v.get("follow_beat"))
        }
        Err(err) if err.is_eof() => {
            // Use the same incremental wire decoder as speech when a barge-in
            // precedes the closing quote or a trailing control object.
            partial = wife_mind::protocol::Decoder::new(
                Default::default(),
                wife_mind::protocol::DecoderConfig {
                    quiet: false,
                    mobile: false,
                    allow_trailing_body: true,
                    allow_follow: true,
                },
            );
            partial.feed_bytes(raw.as_bytes()).ok()?;
            (partial.voice.as_str(), partial.follow_beat.as_ref())
        }
        Err(_) => return (raw == full).then(|| heard.trim().to_owned()),
    };
    let second = match follow { Some(v) => v[field].as_str()?, None => "" };
    if full != primary && full != format!("{primary}{second}") && full != format!("{primary}\n{second}") {
        return None;
    }
    if heard.is_empty() { return Some(String::new()); }
    if primary.starts_with(heard) { return Some(json!({(field): heard}).to_string()); }
    let tail = heard.strip_prefix(primary)?;
    let tail = tail.strip_prefix('\n').unwrap_or(tail);
    if !second.starts_with(tail) { return None; }
    if tail.is_empty() { return Some(json!({(field): primary}).to_string()); }
    let pause = follow?["pause_ms"].as_u64()?;
    let first = serde_json::to_string(primary).ok()?;
    let next = serde_json::to_string(tail).ok()?;
    Some(format!(r#"{{"{field}":{first},"follow_beat":{{"pause_ms":{pause},"{field}":{next}}}}}"#))
}
