use anyhow::Result;
use reqwest::Client;
use serde_json::{json, Value};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CloudCompletionOptions {
    /// Explicit reasoning/thinking request from the caller (never forced off unconditionally).
    pub think: bool,
    /// Optional explicit reasoning token budget (`Some(0)` explicitly disables thinking when supported).
    pub think_budget: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct CloudEndpoint {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
}

fn is_loopback_base_url(raw: &str) -> bool {
    let rest = raw
        .trim()
        .split_once("://")
        .map(|(_, r)| r)
        .unwrap_or(raw.trim());
    let host_port = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = if host_port.starts_with('[') {
        host_port.split(']').next().unwrap_or("").trim_start_matches('[')
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    matches!(host.to_ascii_lowercase().as_str(), "127.0.0.1" | "localhost" | "::1")
}

impl CloudEndpoint {
    pub fn chat_completions_url(&self) -> String {
        let trimmed = self.base_url.trim().trim_end_matches('/');
        if trimmed.ends_with("/chat/completions"){trimmed.to_string()}else if trimmed.ends_with("/v1") || trimmed.ends_with("/openai") {
            format!("{trimmed}/chat/completions")
        } else {
            format!("{trimmed}/v1/chat/completions")
        }
    }

    pub fn http_client(&self) -> Result<Client> {
        let mut builder = Client::builder();
        if is_loopback_base_url(&self.base_url) {
            builder = builder.no_proxy();
        }
        Ok(builder.build()?)
    }

    pub async fn complete(
        &self,
        client: &Client,
        messages: &[(String, String)],
        max_tokens: usize,
        temperature: f32,
        streaming: bool,
        emit: impl FnMut(String) -> Result<()>,
    ) -> Result<()> {
        self.complete_with_options(
            client,
            messages,
            max_tokens,
            temperature,
            streaming,
            CloudCompletionOptions::default(),
            emit,
        )
        .await
    }

    pub fn build_request_body(
        &self,
        messages: &[(String, String)],
        max_tokens: usize,
        temperature: f32,
        streaming: bool,
        options: CloudCompletionOptions,
    ) -> Value {
        let msg_json: Vec<Value> = messages
            .iter()
            .map(|(r, c)| json!({"role": r, "content": c}))
            .collect();
        // Messages are fully constructed at task entry. As with the local backend, structure is verified after output.

        let mut body = json!({"model": self.model, "messages": msg_json, "stream": streaming});
        if self.model.starts_with("gpt-5") {
            body["max_completion_tokens"] = json!(max_tokens.min(crate::RUNAWAY_MAX_TOKENS));
            if options.think || options.think_budget.is_some_and(|b| b > 0) {
                let effort = match options.think_budget {
                    Some(b) if b >= 4096 => "high",
                    Some(b) if b >= 1024 => "medium",
                    _ => "low",
                };
                body["reasoning_effort"] = json!(effort);
            } else if options.think_budget == Some(0) {
                body["reasoning_effort"] = json!("none");
            }
        } else {
            body["max_tokens"] = json!(max_tokens.min(crate::RUNAWAY_MAX_TOKENS));
            body["temperature"] = json!(temperature);
        }
        // Gate thinking parameters strictly by explicit caller request / budget instead of unconditional provider URL injection.
        if let Some(budget) = options.think_budget {
            if budget == 0 {
                body["thinking"] = json!({"type": "disabled"});
            } else {
                body["thinking"] = json!({"type": "enabled", "budget_tokens": budget});
            }
        } else if options.think {
            body["thinking"] = json!({"type": "enabled"});
        }
        body
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn complete_with_options(
        &self,
        client: &Client,
        messages: &[(String, String)],
        max_tokens: usize,
        temperature: f32,
        streaming: bool,
        options: CloudCompletionOptions,
        mut emit: impl FnMut(String) -> Result<()>,
    ) -> Result<()> {
        let body = self.build_request_body(messages, max_tokens, temperature, streaming, options);
        let mut req = client
            .post(self.chat_completions_url())
            .json(&body);
        if !self.api_key.is_empty() {
            req = req.bearer_auth(&self.api_key);
        }
        let mut response = req.send().await?.error_for_status()?;
        let event_stream = response.headers().get(reqwest::header::CONTENT_TYPE)
            .and_then(|t| t.to_str().ok())
            .is_some_and(|t| t.split(';').next().is_some_and(|v| v.trim().eq_ignore_ascii_case("text/event-stream")));
        if !event_stream {
            let value: Value = response.json().await?;
            let text = value.pointer("/choices/0/message/content")
                .and_then(Value::as_str).ok_or_else(|| anyhow::anyhow!("missing chat content"))?;
            return emit(text.to_owned());
        }
        let mut events = CompletionEvents::default();
        while let Some(chunk) = response.chunk().await? {
            if events.push(&chunk, &mut emit)? { return Ok(()); }
        }
        anyhow::ensure!(events.push(b"\n\n", &mut emit)? || events.finished, "incomplete completion stream");
        Ok(())
    }
}

// Accumulate bytes until an SSE field is complete. UTF-8 code units, JSON
// escapes and CRLF pairs may all cross HTTP chunk boundaries.
#[derive(Default)]
struct CompletionEvents {
    line: Vec<u8>,
    data: Vec<u8>,
    last_cr: bool,
    finished: bool,
}

impl CompletionEvents {
    fn push(&mut self, bytes: &[u8], emit: &mut impl FnMut(String) -> Result<()>) -> Result<bool> {
        for &byte in bytes {
            let skip = self.last_cr && byte == b'\n';
            self.last_cr = byte == b'\r';
            if skip { continue; }
            if !matches!(byte, b'\r' | b'\n') {
                self.line.push(byte);
                continue;
            }
            if !self.line.is_empty() {
                if let Some(field) = self.line.strip_prefix(b"data:") {
                    if !self.data.is_empty() { self.data.push(b'\n'); }
                    self.data.extend_from_slice(field.strip_prefix(b" ").unwrap_or(field));
                }
                self.line.clear();
                continue;
            }
            if self.data.is_empty() { continue; }
            if self.data == b"[DONE]" { return Ok(true); }
            let event: Value = serde_json::from_slice(&self.data)?;
            self.data.clear();
            anyhow::ensure!(event["error"].is_null(), "completion stream error");
            let choice = &event["choices"][0];
            if let Some(content) = choice.pointer("/delta/content").and_then(Value::as_str) {
                if !content.is_empty() { emit(content.to_owned())?; }
            }
            self.finished |= !choice["finish_reason"].is_null();
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragmented_events_preserve_multibyte_content_and_completion() {
        let text = char::from_u32(0x1f30a).unwrap().to_string();
        let event = json!({"choices":[{"delta":{"content":text}}]});
        let wire = format!(": x\r\n\r\ndata: {event}\r\n\r\ndata: {{\"choices\":\n\
            data: [{{\"delta\":{{\"content\":\"z\"}},\"finish_reason\":\"stop\"}}]}}\n\ndata: [DONE]\n\n");
        for size in 1..=wire.len() {
            let mut seen = Vec::new();
            let mut parser = CompletionEvents::default();
            let mut done = false;
            for bytes in wire.as_bytes().chunks(size) {
                done |= parser.push(bytes, &mut |s| { seen.push(s); Ok(()) }).unwrap();
            }
            assert!(done && parser.finished);
            assert_eq!(seen, [text.as_str(), "z"]);
        }
        let mut parser = CompletionEvents::default();
        assert!(parser.push(b"data: {\"error\":{}}\n\n", &mut |_| Ok(())).is_err());
        assert!(parser.push(b"data: {\n\n", &mut |_| Ok(())).is_err());
    }

    fn ep(url: &str) -> CloudEndpoint {
        CloudEndpoint {
            base_url: url.to_string(),
            api_key: String::new(),
            model: "test-model".to_string(),
        }
    }

    #[test]
    fn test_chat_completions_url_dedup_v1() {
        assert_eq!(
            ep("https://api.openai.com").chat_completions_url(),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            ep("https://api.openai.com/").chat_completions_url(),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            ep("https://api.openai.com/v1").chat_completions_url(),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            ep("https://api.openai.com/v1/").chat_completions_url(),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            ep("http://127.0.0.1:8080/proxy/v1/").chat_completions_url(),
            "http://127.0.0.1:8080/proxy/v1/chat/completions"
        );
        assert_eq!(
            ep("http://127.0.0.1:8080/v1beta").chat_completions_url(),
            "http://127.0.0.1:8080/v1beta/v1/chat/completions"
        );
    }

    #[test]
    fn cloud_options_gate_thinking_without_unconditional_provider_override() {
        let endpoint = CloudEndpoint {
            base_url: "https://api.deepseek.com/v1".into(),
            api_key: String::new(),
            model: "deepseek-chat".into(),
        };
        let msgs = vec![("user".into(), "hi".into())];
        // Default options: MUST NOT inject `"thinking": {"type": "disabled"}`.
        let b_default = endpoint.build_request_body(&msgs, 64, 0.7, false, CloudCompletionOptions::default());
        assert!(b_default.get("thinking").is_none(), "default must not force thinking=disabled");

        // Explicit think=true + budget=2048: injects enabled + budget_tokens.
        let b_think = endpoint.build_request_body(
            &msgs,
            64,
            0.7,
            false,
            CloudCompletionOptions { think: true, think_budget: Some(2048) },
        );
        assert_eq!(b_think["thinking"], json!({"type": "enabled", "budget_tokens": 2048}));

        // Explicit think_budget=Some(0): disables thinking explicitly.
        let b_off = endpoint.build_request_body(
            &msgs,
            64,
            0.7,
            false,
            CloudCompletionOptions { think: false, think_budget: Some(0) },
        );
        assert_eq!(b_off["thinking"], json!({"type": "disabled"}));
    }
}
