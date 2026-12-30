//! Minimal IMAP-over-TLS beacon client (`\Drafts` only, NO SMTP) + `WME1:` & `wife://here` codec.

use crate::crypto::{b64, now_ms, open_sealed, seal_json, seal_json_with_nonce, unb64};
use crate::store::Device;
use anyhow::{anyhow, bail, Result};
use rustls::pki_types::ServerName;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;

pub const IMAP_TIMEOUT: Duration = Duration::from_secs(12);

pub const MAIL_PRESETS: &[(&str, &str)] = &[
    ("Gmail", "imap.gmail.com"),
    ("iCloud Mail", "imap.mail.me.com"),
    ("Outlook", "outlook.office365.com"),
    ("Yahoo Mail", "imap.mail.yahoo.com"),
    ("Fastmail", "imap.fastmail.com"),
    ("Zoho Mail", "imap.zoho.com"),
    ("Custom IMAP", ""),
];

pub fn infer_imap_from_known_domain(domain: &str) -> Option<(&'static str, u16)> {
    match domain.trim().to_ascii_lowercase().as_str() {
        "gmail.com" | "googlemail.com" => Some(("imap.gmail.com", 993)),
        "icloud.com" | "me.com" | "mac.com" => Some(("imap.mail.me.com", 993)),
        "outlook.com" | "hotmail.com" | "live.com" | "msn.com" => {
            Some(("outlook.office365.com", 993))
        }
        "yahoo.com" | "yahoo.co.jp" | "ymail.com" => Some(("imap.mail.yahoo.com", 993)),
        "fastmail.com" | "fastmail.fm" => Some(("imap.fastmail.com", 993)),
        "zoho.com" | "zohomail.com" => Some(("imap.zoho.com", 993)),
        "gmx.com" | "gmx.net" | "gmx.de" => Some(("imap.gmx.com", 993)),
        "aol.com" => Some(("imap.aol.com", 993)),
        "mail.com" => Some(("imap.mail.com", 993)),
        _ => None,
    }
}

fn is_public_domain(domain: &str) -> bool {
    let low = domain.trim().to_ascii_lowercase();
    if low.is_empty()
        || !low.contains('.')
        || matches!(low.as_str(), "example.com" | "example.org" | "example.net")
    {
        return false;
    }
    const NON_PUBLIC: &[&str] = &[
        ".internal",
        ".local",
        ".localhost",
        ".invalid",
        ".example",
        ".test",
    ];
    !NON_PUBLIC.iter().any(|sfx| low.ends_with(sfx))
}

/// Discovers IMAPS server and port via RFC 6186 DNS SRV (`_imaps._tcp.<domain>`) on Windows.
#[cfg(windows)]
pub fn discover_imap_srv(domain: &str) -> Option<(String, u16)> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::NetworkManagement::Dns::{
        DnsFree, DnsQuery_W, DnsFreeRecordList, DNS_QUERY_STANDARD, DNS_RECORDA, DNS_RECORDW,
        DNS_TYPE_SRV,
    };

    if !is_public_domain(domain) {
        return None;
    }
    let qname: Vec<u16> = OsStr::new(&format!("_imaps._tcp.{}", domain.trim()))
        .encode_wide()
        .chain(Some(0))
        .collect();
    let mut list: *mut DNS_RECORDW = std::ptr::null_mut();
    let status = unsafe {
        DnsQuery_W(
            qname.as_ptr(),
            DNS_TYPE_SRV as u16,
            DNS_QUERY_STANDARD,
            std::ptr::null_mut(),
            (&mut list as *mut *mut DNS_RECORDW).cast::<*mut DNS_RECORDA>(),
            std::ptr::null_mut(),
        )
    };
    if status != 0 || list.is_null() {
        return None;
    }
    let mut best: Option<(u16, String, u16)> = None;
    unsafe {
        let mut cur = list;
        while !cur.is_null() {
            let rec = &*cur;
            if rec.wType == DNS_TYPE_SRV as u16 {
                let srv = &rec.Data.SRV;
                if !srv.pNameTarget.is_null() && srv.wPort > 0 {
                    let mut len = 0usize;
                    while *srv.pNameTarget.add(len) != 0 {
                        len += 1;
                    }
                    let target = String::from_utf16_lossy(std::slice::from_raw_parts(
                        srv.pNameTarget,
                        len,
                    ))
                    .trim_end_matches('.')
                    .to_owned();
                    if !target.is_empty() && target != "." {
                        let prio = srv.wPriority;
                        if best.as_ref().is_none_or(|b| prio < b.0) {
                            best = Some((prio, target, srv.wPort));
                        }
                    }
                }
            }
            cur = rec.pNext;
        }
        DnsFree(list as _, DnsFreeRecordList);
    }
    best.map(|(_, host, port)| (host, port))
}

#[cfg(not(windows))]
pub fn discover_imap_srv(_domain: &str) -> Option<(String, u16)> {
    None
}

pub fn infer_imap_host(email: &str, allow_srv: bool) -> Option<(String, u16)> {
    let trimmed = email.trim();
    let (local, domain) = trimmed.rsplit_once('@')?;
    if local.trim().is_empty() || domain.trim().is_empty() {
        return None;
    }
    if let Some((host, port)) = infer_imap_from_known_domain(domain) {
        return Some((host.to_owned(), port));
    }
    if allow_srv {
        return discover_imap_srv(domain);
    }
    None
}

/// Canonical field order matching `vectors.json` (`name`, `find`, `lan`, `away`, `t`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BeaconHere {
    pub name: String,
    pub find: String,
    pub lan: Vec<String>,
    pub away: Vec<String>,
    pub t: i64,
}

impl BeaconHere {
    pub fn from_here_value(here: &Value) -> Result<Self> {
        let name = here
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("missing name in here"))?
            .to_owned();
        let find = here
            .get("find")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("missing find in here"))?
            .to_owned();
        let lan = string_list(here.get("lan"))?;
        let away = string_list(here.get("away"))?;
        let t = here.get("t").and_then(Value::as_i64).unwrap_or_else(now_ms);
        Ok(Self {
            name,
            find,
            lan,
            away,
            t,
        })
    }
}

fn string_list(val: Option<&Value>) -> Result<Vec<String>> {
    let arr = val
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("expected string array"))?;
    Ok(arr
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect())
}

fn encode_payload(
    key: &[u8; 32],
    dev: &[u8; 8],
    here: &BeaconHere,
    context: &[u8],
    nonce: Option<[u8; 12]>,
) -> Result<String> {
    let mut aad = Vec::with_capacity(context.len() + 8);
    aad.extend_from_slice(context);
    aad.extend_from_slice(dev);
    let sealed = match nonce {
        Some(n) => seal_json_with_nonce(key, here, &aad, n)?,
        None => seal_json(key, here, &aad)?,
    };
    Ok(b64(&sealed))
}

fn decode_payload(
    key: &[u8; 32],
    dev: &[u8; 8],
    text: &str,
    prefix: &str,
    context: &[u8],
) -> Result<Value> {
    let trimmed = text.trim();
    let Some(payload) = trimmed.strip_prefix(prefix) else {
        bail!("beacon prefix mismatch");
    };
    let data = unb64(payload)?;
    if data.len() < 28 || b64(&data) != payload {
        bail!("malformed beacon base64 payload");
    }
    let mut aad = Vec::with_capacity(context.len() + 8);
    aad.extend_from_slice(context);
    aad.extend_from_slice(dev);
    open_sealed(key, &data, &aad)
}

pub fn encode_mail_beacon(key: &[u8; 32], dev: &[u8; 8], here: &BeaconHere) -> Result<String> {
    encode_mail_beacon_with_nonce(key, dev, here, None)
}

pub fn encode_mail_beacon_with_nonce(
    key: &[u8; 32],
    dev: &[u8; 8],
    here: &BeaconHere,
    nonce: Option<[u8; 12]>,
) -> Result<String> {
    let payload = encode_payload(key, dev, here, b"wife-mail/1", nonce)?;
    Ok(format!("WME1:{}:{payload}", b64(dev)))
}

pub fn decode_mail_beacon(key: &[u8; 32], dev: &[u8; 8], text: &str) -> Result<Value> {
    let prefix = format!("WME1:{}:", b64(dev));
    decode_payload(key, dev, text, &prefix, b"wife-mail/1")
}

pub fn encode_here_uri(key: &[u8; 32], dev: &[u8; 8], here: &BeaconHere) -> Result<String> {
    encode_here_uri_with_nonce(key, dev, here, None)
}

pub fn encode_here_uri_with_nonce(
    key: &[u8; 32],
    dev: &[u8; 8],
    here: &BeaconHere,
    nonce: Option<[u8; 12]>,
) -> Result<String> {
    let payload = encode_payload(key, dev, here, b"wife-here/1", nonce)?;
    Ok(format!("wife://here?v=1&d={}&p={payload}", b64(dev)))
}

pub fn decode_here_uri(key: &[u8; 32], dev: &[u8; 8], uri: &str) -> Result<Value> {
    let prefix = format!("wife://here?v=1&d={}&p=", b64(dev));
    decode_payload(key, dev, uri, &prefix, b"wife-here/1")
}

pub fn imap_quoted(value: &str) -> Result<String> {
    if value.bytes().any(|b| matches!(b, b'\r' | b'\n' | 0)) {
        bail!("imap parameter contains control character");
    }
    let escaped = value.replace('\\', "\\\\").replace('"', "\\\"");
    Ok(format!("\"{escaped}\""))
}

pub fn parse_imap_list_row(row: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let rest = row.strip_prefix(b"(")?;
    let end_flags = rest.windows(2).position(|w| w == b") ")?;
    let flags = rest[..end_flags].to_vec();
    let after = &rest[end_flags + 2..];
    let name = if let Some(n) = after.strip_prefix(b"NIL ") {
        n
    } else if after.starts_with(b"\"") {
        let mut i = 1usize;
        while i < after.len() {
            if after[i] == b'\\' && i + 1 < after.len() {
                i += 2;
                continue;
            }
            if after[i] == b'"' {
                break;
            }
            i += 1;
        }
        if i + 2 > after.len() || after[i + 1] != b' ' {
            return None;
        }
        &after[i + 2..]
    } else {
        return None;
    };
    if name.is_empty() {
        return None;
    }
    Some((flags, name.to_vec()))
}

/// Finds the `\Drafts` mailbox (or `Drafts`/`[Gmail]/Drafts`). Fails closed without INBOX fallback.
pub fn find_drafts_mailbox(rows: &[Vec<u8>]) -> Result<String> {
    let mut named_drafts: Option<String> = None;
    for row in rows {
        let Some((flags, raw_name)) = parse_imap_list_row(row) else {
            continue;
        };
        let flags_str = String::from_utf8_lossy(&flags).to_ascii_lowercase();
        let flag_words: Vec<&str> = flags_str.split_whitespace().collect();
        if flag_words.contains(&"\\noselect") {
            continue;
        }
        let name = String::from_utf8_lossy(&raw_name)
            .trim()
            .trim_matches('"')
            .replace("\\\"", "\"")
            .replace("\\\\", "\\");
        if flag_words.contains(&"\\drafts") {
            return Ok(name);
        }
        let low = name.to_ascii_lowercase();
        if low == "drafts" || low == "[gmail]/drafts" {
            named_drafts = Some(name);
        }
    }
    named_drafts.ok_or_else(|| anyhow!("no drafts mailbox found"))
}

// --- Minimal Async IMAP-over-TLS Client (Port 993, \Drafts only, NO SMTP) ---

pub struct MailBeaconClient {
    pub host: String,
    pub port: u16,
    pub user: String,
    pub password: String,
}

impl MailBeaconClient {
    pub fn new(host: String, port: u16, user: String, password: String) -> Self {
        Self {
            host,
            port,
            user,
            password,
        }
    }

    pub async fn publish(&self, devices: &[Device], here: &BeaconHere) -> Result<String> {
        tokio::time::timeout(IMAP_TIMEOUT, self.publish_inner(devices, here))
            .await
            .map_err(|_| anyhow!("imap publish timed out"))?
    }

    async fn publish_inner(&self, devices: &[Device], here: &BeaconHere) -> Result<String> {
        let q_user = imap_quoted(&self.user)?;
        let q_pass = imap_quoted(&self.password)?;

        let mut root_store = rustls::RootCertStore::empty();
        root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        let tls_cfg = rustls::ClientConfig::builder()
            .with_root_certificates(root_store)
            .with_no_client_auth();
        let connector = TlsConnector::from(Arc::new(tls_cfg));
        let tcp = TcpStream::connect((self.host.as_str(), self.port)).await?;
        let server_name = ServerName::try_from(self.host.clone())
            .map_err(|_| anyhow!("invalid imap server name"))?;
        let tls = connector.connect(server_name, tcp).await?;
        let mut imap = ImapConn::new(tls);

        // Read server greeting.
        let greeting = imap.read_line_crlf().await?;
        if !greeting.starts_with(b"* ") {
            bail!("unexpected imap greeting");
        }

        imap.command(&format!("LOGIN {q_user} {q_pass}")).await?;
        let cap_lines = imap.command("CAPABILITY").await?;
        let has_uidplus = cap_lines.iter().any(|l| {
            String::from_utf8_lossy(l)
                .to_ascii_uppercase()
                .contains("UIDPLUS")
        });

        let list_lines = imap.command("LIST \"\" \"*\"").await?;
        let list_rows: Vec<Vec<u8>> = list_lines
            .into_iter()
            .filter_map(|line| {
                let upper = String::from_utf8_lossy(&line);
                if upper.len() >= 7 && upper[..7].eq_ignore_ascii_case("* LIST ") {
                    Some(line[7..].to_vec())
                } else {
                    None
                }
            })
            .collect();
        let folder = find_drafts_mailbox(&list_rows)?;
        let q_folder = imap_quoted(&folder)?;
        imap.command(&format!("SELECT {q_folder}")).await?;

        for device in devices {
            let subject = format!("[WifeLink] {}", device.dev_b64());
            let q_subj = imap_quoted(&subject)?;
            let search_lines = imap
                .command(&format!("UID SEARCH UNDELETED SUBJECT {q_subj}"))
                .await?;
            let old_uids = parse_search_uids(&search_lines);

            let body = encode_mail_beacon(&device.key, &device.dev, here)?;
            let rfc822 = format!(
                "Subject: {subject}\r\n\
                 MIME-Version: 1.0\r\n\
                 Content-Type: text/plain; charset=\"us-ascii\"\r\n\
                 Content-Transfer-Encoding: 7bit\r\n\
                 \r\n\
                 {body}\r\n"
            );
            imap.append(&q_folder, "(\\Draft \\Seen)", rfc822.as_bytes())
                .await?;

            for uid in old_uids {
                let fetch_lines = imap
                    .command(&format!("UID FETCH {uid} (BODY.PEEK[]<0.8192>)"))
                    .await?;
                let Some(raw) = extract_fetched_body(&fetch_lines) else {
                    continue;
                };
                if !old_beacon_matches(&raw, &subject, device) {
                    continue;
                }
                imap.command(&format!("UID STORE {uid} +FLAGS.SILENT (\\Deleted)"))
                    .await?;
                if has_uidplus {
                    let _ = imap.command(&format!("UID EXPUNGE {uid}")).await;
                }
            }
        }

        let _ = imap.command("LOGOUT").await;
        Ok(folder)
    }
}

fn parse_search_uids(lines: &[Vec<u8>]) -> Vec<u32> {
    let mut uids = Vec::new();
    for line in lines {
        let s = String::from_utf8_lossy(line);
        if s.len() >= 9 && s[..9].eq_ignore_ascii_case("* SEARCH ") {
            for tok in s[9..].split_whitespace() {
                if let Ok(uid) = tok.parse::<u32>() {
                    uids.push(uid);
                }
            }
        }
    }
    uids
}

fn extract_fetched_body(lines: &[Vec<u8>]) -> Option<Vec<u8>> {
    // ImapConn collects literal bodies as separate chunks preceded by `{N}` header lines.
    for line in lines {
        if line.windows(2).any(|w| w == b"\r\n") {
            return Some(line.clone());
        }
    }
    None
}

fn old_beacon_matches(raw: &[u8], expected_subject: &str, device: &Device) -> bool {
    let text = String::from_utf8_lossy(raw);
    let Some((headers, body)) = text
        .split_once("\r\n\r\n")
        .or_else(|| text.split_once("\n\n"))
    else {
        return false;
    };
    let mut subj_ok = false;
    let mut ct_ok = true;
    for line in headers.lines() {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("subject") {
                subj_ok = v.trim() == expected_subject;
            } else if k.trim().eq_ignore_ascii_case("content-type") {
                let main_type = v.split(';').next().unwrap_or("").trim();
                ct_ok = main_type.eq_ignore_ascii_case("text/plain");
            }
        }
    }
    if !subj_ok || !ct_ok {
        return false;
    }
    decode_mail_beacon(&device.key, &device.dev, body.trim()).is_ok()
}

struct ImapConn<S> {
    stream: BufReader<S>,
    tag_seq: u32,
}

impl<S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin> ImapConn<S> {
    fn new(stream: S) -> Self {
        Self {
            stream: BufReader::new(stream),
            tag_seq: 0,
        }
    }

    fn next_tag(&mut self) -> String {
        self.tag_seq += 1;
        format!("A{:04}", self.tag_seq)
    }

    async fn read_line_crlf(&mut self) -> Result<Vec<u8>> {
        let mut line = Vec::new();
        let n = self.stream.read_until(b'\n', &mut line).await?;
        if n == 0 {
            bail!("imap connection closed unexpectedly");
        }
        while matches!(line.last(), Some(b'\n' | b'\r')) {
            line.pop();
        }
        Ok(line)
    }

    fn trailing_literal_len(line: &[u8]) -> Option<usize> {
        if !line.ends_with(b"}") {
            return None;
        }
        let open = line.iter().rposition(|&b| b == b'{')?;
        let digits = std::str::from_utf8(&line[open + 1..line.len() - 1]).ok()?;
        let digits = digits.strip_suffix('+').unwrap_or(digits);
        digits.parse::<usize>().ok()
    }

    async fn read_until_tagged(&mut self, tag: &str) -> Result<Vec<Vec<u8>>> {
        let ok_prefix = format!("{tag} OK");
        let no_prefix = format!("{tag} NO");
        let bad_prefix = format!("{tag} BAD");
        let mut collected = Vec::new();
        loop {
            let line = self.read_line_crlf().await?;
            let line_str = String::from_utf8_lossy(&line);
            if line_str.starts_with(&ok_prefix) {
                return Ok(collected);
            }
            if line_str.starts_with(&no_prefix) || line_str.starts_with(&bad_prefix) {
                bail!("imap error: {line_str}");
            }
            if let Some(lit_len) = Self::trailing_literal_len(&line) {
                if lit_len > 1024 * 1024 {
                    bail!("imap literal too large");
                }
                let mut lit = vec![0u8; lit_len];
                self.stream.read_exact(&mut lit).await?;
                collected.push(line);
                collected.push(lit);
                // Consume trailing line after literal.
                let tail = self.read_line_crlf().await?;
                if !tail.is_empty() {
                    collected.push(tail);
                }
            } else {
                collected.push(line);
            }
        }
    }

    async fn command(&mut self, cmd: &str) -> Result<Vec<Vec<u8>>> {
        let tag = self.next_tag();
        let wire = format!("{tag} {cmd}\r\n");
        self.stream.get_mut().write_all(wire.as_bytes()).await?;
        self.stream.get_mut().flush().await?;
        self.read_until_tagged(&tag).await
    }

    async fn append(&mut self, q_mailbox: &str, flags: &str, data: &[u8]) -> Result<()> {
        let tag = self.next_tag();
        let cmd = format!("{tag} APPEND {q_mailbox} {flags} {{{}}}\r\n", data.len());
        self.stream.get_mut().write_all(cmd.as_bytes()).await?;
        self.stream.get_mut().flush().await?;
        let cont = self.read_line_crlf().await?;
        if !cont.starts_with(b"+") {
            bail!(
                "imap append rejected: {}",
                String::from_utf8_lossy(&cont)
            );
        }
        self.stream.get_mut().write_all(data).await?;
        self.stream.get_mut().write_all(b"\r\n").await?;
        self.stream.get_mut().flush().await?;
        let _ = self.read_until_tagged(&tag).await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::{hex_decode, X25519Key};

    #[test]
    fn golden_vector_beacon_mail_and_uri() {
        let pc = X25519Key::from_secret([1u8; 32]);
        let phone = X25519Key::from_secret([2u8; 32]);
        let mut secret = [0u8; 32];
        for (i, b) in secret.iter_mut().enumerate() {
            *b = i as u8;
        }
        let link = pc.link_key_pc(&phone.public_bytes(), &secret).unwrap();
        let dev = [0, 1, 2, 3, 4, 5, 6, 7];
        // Fixture `place_name` UTF-8 bytes from `crates/wife-mobile/tests/fixtures/vectors_inputs.json`.
        let place_name = String::from_utf8(hex_decode("e5aeb6")).unwrap();
        let here = BeaconHere {
            name: place_name,
            find: "mail".to_owned(),
            lan: Vec::new(),
            away: vec!["[2001:db8::1]:18766".to_owned()],
            t: 1_700_000_000_000,
        };

        let mail = encode_mail_beacon_with_nonce(&link, &dev, &here, Some([5u8; 12])).unwrap();
        assert_eq!(
            mail,
            "WME1:AAECAwQFBgc:BQUFBQUFBQUFBQUF0SU-CjcqzD8ISm57H5v-0LPi466nvEzujE9vRtj1fWHgGgnAIGWEYSunAXkFkc_zmTIjpkO3KHox5k1yXepnvtcvUabjZ1OXQFV3T552-CyUYHi8HTBnkVLuRWsMSUqfY1JKUiWH"
        );
        let dec_mail = decode_mail_beacon(&link, &dev, &mail).unwrap();
        assert_eq!(dec_mail["find"], "mail");
        assert_eq!(dec_mail["away"][0], "[2001:db8::1]:18766");

        let uri = encode_here_uri_with_nonce(&link, &dev, &here, Some([6u8; 12])).unwrap();
        assert_eq!(
            uri,
            "wife://here?v=1&d=AAECAwQFBgc&p=BgYGBgYGBgYGBgYG2jqyEScQscVForwCkAWxa7aKkze5OtGPRbyfDzCWxSg_cT4t-hWVOrcao_0YL3mV4s96h3xwaarsBCKhStXDs2VQ-pMfwnJcXuU9Q95Cv9hWVfJ4UZO0Xru4xiALnW0aC-3YZfE7"
        );
        let dec_uri = decode_here_uri(&link, &dev, &uri).unwrap();
        assert_eq!(dec_uri["t"], 1_700_000_000_000i64);
    }

    #[test]
    fn drafts_parser_prefers_flag_and_rejects_inbox_only() {
        let rows = vec![
            b"(\\HasNoChildren) \"/\" \"INBOX\"".to_vec(),
            b"(\\HasNoChildren \\Drafts) \"/\" \"[Gmail]/Drafts\"".to_vec(),
        ];
        assert_eq!(find_drafts_mailbox(&rows).unwrap(), "[Gmail]/Drafts");

        let no_drafts = vec![b"(\\HasNoChildren) \"/\" \"INBOX\"".to_vec()];
        assert!(find_drafts_mailbox(&no_drafts).is_err());

        assert_eq!(
            infer_imap_host("user@icloud.com", false),
            Some(("imap.mail.me.com".to_owned(), 993))
        );
    }
}
