//! Pure-Rust Apple Mobile Device Service (`usbmuxd`) TCP client (`127.0.0.1:27015` -> phone `24680`).

use anyhow::{anyhow, bail, Result};
use socket2::SockRef;
use std::collections::HashMap;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const USBMUX_HEADER_LEN: usize = 16;
const USBMUX_VERSION: u32 = 1;
const USBMUX_KIND_PLIST: u32 = 8;
const USBMUX_TAG: u32 = 1;
const MAX_PLIST_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlistValue {
    String(String),
    Integer(i64),
    Bool(bool),
    Array(Vec<PlistValue>),
    Dict(HashMap<String, PlistValue>),
}

impl PlistValue {
    pub fn as_dict(&self) -> Option<&HashMap<String, PlistValue>> {
        match self {
            Self::Dict(d) => Some(d),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[PlistValue]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Integer(v) => Some(*v),
            _ => None,
        }
    }
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

pub fn encode_usbmux_plist(command: &str, extra: &[(&str, PlistValue)]) -> Vec<u8> {
    let mut out = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\">\n<dict>\n",
    );
    write_kv(&mut out, "MessageType", &PlistValue::String(command.to_owned()));
    write_kv(
        &mut out,
        "ClientVersionString",
        &PlistValue::String("WifeLink".to_owned()),
    );
    write_kv(
        &mut out,
        "ProgName",
        &PlistValue::String("WifeLink".to_owned()),
    );
    write_kv(&mut out, "kLibUSBMuxVersion", &PlistValue::Integer(3));
    for (k, v) in extra {
        write_kv(&mut out, k, v);
    }
    out.push_str("</dict>\n</plist>\n");
    out.into_bytes()
}

fn write_kv(out: &mut String, key: &str, val: &PlistValue) {
    out.push_str("<key>");
    out.push_str(&xml_escape(key));
    out.push_str("</key>");
    write_val(out, val);
    out.push('\n');
}

fn write_val(out: &mut String, val: &PlistValue) {
    match val {
        PlistValue::String(s) => {
            out.push_str("<string>");
            out.push_str(&xml_escape(s));
            out.push_str("</string>");
        }
        PlistValue::Integer(i) => {
            out.push_str(&format!("<integer>{i}</integer>"));
        }
        PlistValue::Bool(b) => {
            out.push_str(if *b { "<true/>" } else { "<false/>" });
        }
        PlistValue::Array(items) => {
            out.push_str("<array>");
            for item in items {
                write_val(out, item);
            }
            out.push_str("</array>");
        }
        PlistValue::Dict(map) => {
            out.push_str("<dict>");
            for (k, v) in map {
                write_kv(out, k, v);
            }
            out.push_str("</dict>");
        }
    }
}

/// Minimal strict XML plist parser covering Apple `usbmuxd` replies.
pub fn parse_xml_plist(xml: &str) -> Result<PlistValue> {
    let start = xml
        .find("<plist")
        .ok_or_else(|| anyhow!("missing <plist> root"))?;
    let body_start = xml[start..]
        .find('>')
        .map(|i| start + i + 1)
        .ok_or_else(|| anyhow!("unclosed <plist> tag"))?;
    let mut cursor = XmlCursor {
        src: xml,
        pos: body_start,
    };
    cursor.parse_value(0)
}

struct XmlCursor<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> XmlCursor<'a> {
    fn skip_ws(&mut self) {
        while let Some(ch) = self.src[self.pos..].chars().next() {
            if ch.is_ascii_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn next_tag(&mut self) -> Result<(&'a str, bool)> {
        self.skip_ws();
        let rest = &self.src[self.pos..];
        if !rest.starts_with('<') {
            bail!("expected xml tag at byte {}", self.pos);
        }
        let end = rest
            .find('>')
            .ok_or_else(|| anyhow!("unclosed xml tag"))?;
        let raw = &rest[1..end];
        self.pos += end + 1;
        let self_closing = raw.ends_with('/');
        let name = raw
            .trim_end_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or("");
        Ok((name, self_closing))
    }

    fn read_text_until(&mut self, close_tag: &str) -> Result<String> {
        let rest = &self.src[self.pos..];
        let end = rest
            .find(close_tag)
            .ok_or_else(|| anyhow!("missing closing tag {close_tag}"))?;
        let raw = &rest[..end];
        self.pos += end + close_tag.len();
        Ok(raw
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&"))
    }

    fn parse_value(&mut self, depth: usize) -> Result<PlistValue> {
        if depth > 32 {
            bail!("plist nesting too deep");
        }
        let (tag, self_closing) = self.next_tag()?;
        match tag {
            "dict" => {
                let mut map = HashMap::new();
                if self_closing {
                    return Ok(PlistValue::Dict(map));
                }
                loop {
                    self.skip_ws();
                    if self.src[self.pos..].starts_with("</dict>") {
                        self.pos += "</dict>".len();
                        break;
                    }
                    let (ktag, _) = self.next_tag()?;
                    if ktag != "key" {
                        bail!("expected <key> in plist dict, got <{ktag}>");
                    }
                    let key = self.read_text_until("</key>")?;
                    let val = self.parse_value(depth + 1)?;
                    map.insert(key, val);
                }
                Ok(PlistValue::Dict(map))
            }
            "array" => {
                let mut items = Vec::new();
                if self_closing {
                    return Ok(PlistValue::Array(items));
                }
                loop {
                    self.skip_ws();
                    if self.src[self.pos..].starts_with("</array>") {
                        self.pos += "</array>".len();
                        break;
                    }
                    items.push(self.parse_value(depth + 1)?);
                }
                Ok(PlistValue::Array(items))
            }
            "string" => {
                if self_closing {
                    Ok(PlistValue::String(String::new()))
                } else {
                    Ok(PlistValue::String(self.read_text_until("</string>")?))
                }
            }
            "integer" => {
                let text = self.read_text_until("</integer>")?;
                Ok(PlistValue::Integer(text.trim().parse::<i64>()?))
            }
            "true" => Ok(PlistValue::Bool(true)),
            "false" => Ok(PlistValue::Bool(false)),
            "data" | "real" | "date" => {
                let close = format!("</{tag}>");
                let text = if self_closing {
                    String::new()
                } else {
                    self.read_text_until(&close)?
                };
                Ok(PlistValue::String(text))
            }
            other => bail!("unsupported plist tag <{other}>"),
        }
    }
}

async fn exchange(
    stream: &mut TcpStream,
    command: &str,
    extra: &[(&str, PlistValue)],
) -> Result<PlistValue> {
    let body = encode_usbmux_plist(command, extra);
    let total = (USBMUX_HEADER_LEN + body.len()) as u32;
    let mut pkt = Vec::with_capacity(USBMUX_HEADER_LEN + body.len());
    pkt.extend_from_slice(&total.to_le_bytes());
    pkt.extend_from_slice(&USBMUX_VERSION.to_le_bytes());
    pkt.extend_from_slice(&USBMUX_KIND_PLIST.to_le_bytes());
    pkt.extend_from_slice(&USBMUX_TAG.to_le_bytes());
    pkt.extend_from_slice(&body);
    stream.write_all(&pkt).await?;
    stream.flush().await?;

    let mut hdr = [0u8; USBMUX_HEADER_LEN];
    stream.read_exact(&mut hdr).await?;
    let size = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
    let version = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
    let kind = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    let tag = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
    if size <= USBMUX_HEADER_LEN
        || size > MAX_PLIST_BYTES
        || (version, kind, tag) != (USBMUX_VERSION, USBMUX_KIND_PLIST, USBMUX_TAG)
    {
        bail!("invalid usbmux response header");
    }
    let mut resp = vec![0u8; size - USBMUX_HEADER_LEN];
    stream.read_exact(&mut resp).await?;
    let xml = std::str::from_utf8(&resp)?;
    parse_xml_plist(xml)
}

pub async fn list_usb_devices(host: &str, port: u16) -> Result<Vec<i64>> {
    let mut stream = TcpStream::connect((host, port)).await?;
    let reply = exchange(&mut stream, "ListDevices", &[]).await?;
    let mut ids = Vec::new();
    if let Some(list) = reply
        .as_dict()
        .and_then(|d| d.get("DeviceList"))
        .and_then(PlistValue::as_array)
    {
        for item in list {
            let Some(obj) = item.as_dict() else {
                continue;
            };
            let is_usb = obj
                .get("Properties")
                .and_then(PlistValue::as_dict)
                .and_then(|p| p.get("ConnectionType"))
                .and_then(PlistValue::as_str)
                == Some("USB");
            if is_usb {
                if let Some(dev_id) = obj.get("DeviceID").and_then(PlistValue::as_i64) {
                    ids.push(dev_id);
                }
            }
        }
    }
    Ok(ids)
}

pub async fn connect_usb_device(
    host: &str,
    usbmux_port: u16,
    device_id: i64,
    phone_port: u16,
) -> Result<TcpStream> {
    let mut stream = TcpStream::connect((host, usbmux_port)).await?;
    // Apple usbmux expects PortNumber in network byte order (htons(phone_port)).
    let port_nbo = u16::from_ne_bytes(phone_port.to_be_bytes()) as i64;
    let reply = exchange(
        &mut stream,
        "Connect",
        &[
            ("DeviceID", PlistValue::Integer(device_id)),
            ("PortNumber", PlistValue::Integer(port_nbo)),
        ],
    )
    .await?;
    let num = reply
        .as_dict()
        .and_then(|d| d.get("Number"))
        .and_then(PlistValue::as_i64)
        .unwrap_or(-1);
    if num != 0 {
        bail!("usbmux connect rejected with Number={num}");
    }
    let _ = SockRef::from(&stream).set_send_buffer_size(8192);
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plist_parser_handles_usbmux_list_devices_and_connect() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
        <plist version="1.0">
        <dict>
            <key>DeviceList</key>
            <array>
                <dict>
                    <key>DeviceID</key><integer>7</integer>
                    <key>Properties</key>
                    <dict>
                        <key>ConnectionType</key><string>USB</string>
                    </dict>
                </dict>
                <dict>
                    <key>DeviceID</key><integer>8</integer>
                    <key>Properties</key>
                    <dict>
                        <key>ConnectionType</key><string>Network</string>
                    </dict>
                </dict>
            </array>
        </dict>
        </plist>"#;
        let parsed = parse_xml_plist(xml).unwrap();
        let list = parsed.as_dict().unwrap()["DeviceList"].as_array().unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].as_dict().unwrap()["DeviceID"].as_i64(), Some(7));

        let req = String::from_utf8(encode_usbmux_plist("ListDevices", &[])).unwrap();
        let reparsed = parse_xml_plist(&req).unwrap();
        assert_eq!(
            reparsed.as_dict().unwrap()["MessageType"].as_str(),
            Some("ListDevices")
        );
    }
}
