//! Persistent store (DPAPI-protected paired devices & settings) and per-phone chat outbox/inbox.

use crate::crypto::{b64, now_secs_f64, random_bytes, unb64};
use crate::mail_beacon::infer_imap_host;
use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const FIND_MODES: &[&str] = &["mail", "ipv6", "dht", "pair"];
pub const OUTBOX_KEEP: usize = 200;
pub const SEEN_KEEP: usize = 500;

#[derive(Debug, Clone, PartialEq)]
pub struct Device {
    pub dev: [u8; 8],
    pub name: String,
    pub key: [u8; 32],
    pub paired: f64,
}

impl Device {
    pub fn dev_hex(&self) -> String {
        let mut out = String::with_capacity(16);
        for b in self.dev {
            use std::fmt::Write;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    pub fn dev_b64(&self) -> String {
        b64(&self.dev)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredDevice {
    dev: String,
    name: String,
    key: String,
    paired: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MailConfig {
    pub host: String,
    pub port: u16,
    pub user: String,
    pub password: String,
}

pub fn write_atomic(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_file_name(format!(
        "{}.tmp",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("file")
    ));
    fs::write(&tmp, text.as_bytes())?;
    fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(windows)]
pub fn dpapi_protect(data: &[u8]) -> Result<Vec<u8>> {
    use windows_sys::Win32::Security::Cryptography::{
        CryptProtectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };
    use windows_sys::Win32::Foundation::LocalFree;

    let input = CRYPT_INTEGER_BLOB {
        cbData: u32::try_from(data.len()).map_err(|_| anyhow!("dpapi input too large"))?,
        pbData: data.as_ptr() as *mut u8,
    };
    let mut output = CRYPT_INTEGER_BLOB {
        cbData: 0,
        pbData: std::ptr::null_mut(),
    };
    let ok = unsafe {
        CryptProtectData(
            &input,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut output,
        )
    };
    if ok == 0 {
        bail!("CryptProtectData failed: {}", std::io::Error::last_os_error());
    }
    if output.pbData.is_null() {
        if output.cbData == 0 {
            return Ok(Vec::new());
        }
        bail!("CryptProtectData returned null buffer");
    }
    let res = if output.cbData == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(output.pbData, output.cbData as usize).to_vec() }
    };
    unsafe {
        LocalFree(output.pbData as _);
    }
    Ok(res)
}

#[cfg(windows)]
pub fn dpapi_unprotect(data: &[u8]) -> Result<Vec<u8>> {
    use windows_sys::Win32::Security::Cryptography::{
        CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };
    use windows_sys::Win32::Foundation::LocalFree;

    let input = CRYPT_INTEGER_BLOB {
        cbData: u32::try_from(data.len()).map_err(|_| anyhow!("dpapi input too large"))?,
        pbData: data.as_ptr() as *mut u8,
    };
    let mut output = CRYPT_INTEGER_BLOB {
        cbData: 0,
        pbData: std::ptr::null_mut(),
    };
    let ok = unsafe {
        CryptUnprotectData(
            &input,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut output,
        )
    };
    if ok == 0 {
        bail!(
            "CryptUnprotectData failed: {}",
            std::io::Error::last_os_error()
        );
    }
    if output.pbData.is_null() {
        if output.cbData == 0 {
            return Ok(Vec::new());
        }
        bail!("CryptUnprotectData returned null buffer");
    }
    let res = if output.cbData == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(output.pbData, output.cbData as usize).to_vec() }
    };
    unsafe {
        LocalFree(output.pbData as _);
    }
    Ok(res)
}

#[cfg(not(windows))]
pub fn dpapi_protect(data: &[u8]) -> Result<Vec<u8>> {
    Ok(data.to_vec())
}

#[cfg(not(windows))]
pub fn dpapi_unprotect(data: &[u8]) -> Result<Vec<u8>> {
    Ok(data.to_vec())
}

pub struct Store {
    pub folder: PathBuf,
    pub devices: HashMap<[u8; 8], Device>,
    pub settings: Map<String, Value>,
}

impl Store {
    pub fn open(folder: PathBuf) -> Result<Self> {
        fs::create_dir_all(&folder)?;
        let mut settings = Map::new();
        settings.insert("find".to_owned(), Value::from("ipv6"));
        settings.insert("name".to_owned(), Value::from(""));
        let mut store = Self {
            folder,
            devices: HashMap::new(),
            settings,
        };
        store.load()?;
        Ok(store)
    }

    pub fn dht_file(&self) -> PathBuf {
        self.folder.join("dht.json")
    }

    pub fn find(&self) -> &str {
        self.settings
            .get("find")
            .and_then(Value::as_str)
            .unwrap_or("ipv6")
    }

    pub fn settings_value(&self) -> Value {
        Value::Object(self.settings.clone())
    }

    pub fn mail_config(&self) -> Result<Option<MailConfig>> {
        let Some(enc) = self.settings.get("mail_dpapi").and_then(Value::as_str) else {
            return Ok(None);
        };
        if enc.is_empty() {
            return Ok(None);
        }
        let raw = dpapi_unprotect(&unb64(enc)?)?;
        let parsed: MailConfig = serde_json::from_slice(&raw)?;
        Ok(Some(parsed))
    }

    pub fn save_mail(
        &mut self,
        mut cfg: MailConfig,
        published: Option<Value>,
        due: f64,
    ) -> Result<()> {
        cfg.user = cfg.user.trim().to_owned();
        cfg.host = cfg.host.trim().to_owned();
        if cfg.host.is_empty() && !cfg.user.is_empty() {
            if let Some((host, inferred_port)) = infer_imap_host(&cfg.user, true) {
                cfg.host = host;
                if cfg.port == 0 {
                    cfg.port = inferred_port;
                }
            }
        }
        if cfg.port == 0 {
            cfg.port = 993;
        }
        let enc = b64(&dpapi_protect(&serde_json::to_vec(&cfg)?)?);
        let mut updates = Map::new();
        updates.insert("find".to_owned(), Value::from("mail"));
        updates.insert("mail_dpapi".to_owned(), Value::from(enc));
        updates.insert(
            "mail_published".to_owned(),
            published.unwrap_or(Value::Null),
        );
        updates.insert("mail_due".to_owned(), Value::from(due));
        self.update_settings(updates)
    }

    pub fn clear_mail(&mut self) -> Result<()> {
        let mut updates = Map::new();
        updates.insert("mail_dpapi".to_owned(), Value::Null);
        updates.insert("mail_published".to_owned(), Value::Null);
        updates.insert("mail_due".to_owned(), Value::from(0.0));
        self.update_settings(updates)
    }

    fn load(&mut self) -> Result<()> {
        let settings_path = self.folder.join("settings.json");
        if settings_path.is_file() {
            let text = fs::read_to_string(&settings_path)?;
            let parsed: Value = serde_json::from_str(&text)?;
            if let Some(obj) = parsed.as_object() {
                for (k, v) in obj {
                    self.settings.insert(k.clone(), v.clone());
                }
            }
        }
        let devices_path = self.folder.join("devices.json");
        if devices_path.is_file() {
            let text = fs::read_to_string(&devices_path)?;
            let saved: Vec<StoredDevice> = serde_json::from_str(&text)?;
            for item in saved {
                let dev_vec = unb64(&item.dev)?;
                if dev_vec.len() != 8 {
                    continue;
                }
                let mut dev = [0u8; 8];
                dev.copy_from_slice(&dev_vec);
                let key_vec = dpapi_unprotect(&unb64(&item.key)?)?;
                if key_vec.len() != 32 {
                    continue;
                }
                let mut key = [0u8; 32];
                key.copy_from_slice(&key_vec);
                self.devices.insert(
                    dev,
                    Device {
                        dev,
                        name: item.name,
                        key,
                        paired: item.paired,
                    },
                );
            }
        }
        Ok(())
    }

    pub fn save(&self) -> Result<()> {
        let mut stored = Vec::with_capacity(self.devices.len());
        for d in self.devices.values() {
            stored.push(StoredDevice {
                dev: b64(&d.dev),
                name: d.name.clone(),
                key: b64(&dpapi_protect(&d.key)?),
                paired: d.paired,
            });
        }
        write_atomic(
            &self.folder.join("devices.json"),
            &serde_json::to_string_pretty(&stored)?,
        )?;
        write_atomic(
            &self.folder.join("settings.json"),
            &serde_json::to_string_pretty(&self.settings)?,
        )?;
        Ok(())
    }

    pub fn add(&mut self, dev: [u8; 8], name: String, key: [u8; 32]) -> Result<Device> {
        let device = Device {
            dev,
            name,
            key,
            paired: now_secs_f64(),
        };
        self.devices.insert(dev, device.clone());
        self.save()?;
        Ok(device)
    }

    pub fn forget(&mut self, dev: &[u8; 8]) -> Result<Option<Device>> {
        let removed = self.devices.remove(dev);
        self.save()?;
        Ok(removed)
    }

    pub fn update_settings(&mut self, values: Map<String, Value>) -> Result<()> {
        if let Some(find_val) = values.get("find") {
            let mode = find_val
                .as_str()
                .ok_or_else(|| anyhow!("find must be a string"))?;
            if !FIND_MODES.contains(&mode) {
                bail!("find must be one of {:?}", FIND_MODES);
            }
        }
        for (k, v) in values {
            self.settings.insert(k, v);
        }
        self.save()
    }
}

pub fn item_id() -> Result<String> {
    Ok(b64(&random_bytes::<8>()?))
}

pub fn is_valid_msg_id(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Per-phone reliable outbox (`<id>.json`), seen receipts (`seen.json`), and staged inbox (`incoming/`).
pub struct Outbox {
    folder: PathBuf,
    seen_file: PathBuf,
    seen_ids: Vec<String>,
}

impl Outbox {
    pub fn open(folder: PathBuf) -> Result<Self> {
        fs::create_dir_all(&folder)?;
        let seen_file = folder.join("seen.json");
        let seen_ids = fs::read_to_string(&seen_file)
            .ok()
            .and_then(|s| serde_json::from_str::<Vec<String>>(&s).ok())
            .unwrap_or_default();
        Ok(Self {
            folder,
            seen_file,
            seen_ids,
        })
    }

    pub fn put(&mut self, mut item: Value) -> Result<()> {
        let Some(obj) = item.as_object_mut() else {
            bail!("outbox item must be a JSON object");
        };
        let name = obj
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        if !obj.contains_key("her") || !is_valid_msg_id(&name) {
            bail!("invalid outbox message id");
        }
        let path = self.folder.join(format!("{name}.json"));
        if !obj.contains_key("rev") && path.is_file() {
            let next_rev = fs::read_to_string(&path)
                .ok()
                .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                .and_then(|v| v.get("rev").and_then(Value::as_i64))
                .map(|r| r + 1)
                .unwrap_or_else(|| if obj.get("opus").is_some() { 2 } else { 1 });
            obj.insert("rev".to_owned(), Value::from(next_rev));
        }
        write_atomic(&path, &serde_json::to_string(&item)?)?;
        self.prune_old()?;
        Ok(())
    }

    fn prune_old(&self) -> Result<()> {
        let mut files: Vec<(PathBuf, std::time::SystemTime)> = Vec::new();
        for entry in fs::read_dir(&self.folder)? {
            let entry = entry?;
            let path = entry.path();
            if path == self.seen_file || !path.is_file() {
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let mtime = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            files.push((path, mtime));
        }
        if files.len() <= OUTBOX_KEEP {
            return Ok(());
        }
        files.sort_by_key(|(_, t)| *t);
        let drop_count = files.len() - OUTBOX_KEEP;
        for (old, _) in files.into_iter().take(drop_count) {
            let _ = fs::remove_file(old);
        }
        Ok(())
    }

    pub fn got(&mut self, entries: &[Value]) {
        for entry in entries {
            let Some(obj) = entry.as_object() else {
                continue;
            };
            let name = obj.get("id").and_then(Value::as_str).unwrap_or("");
            let Some(acked_rev) = obj.get("rev").and_then(Value::as_i64) else {
                continue;
            };
            if !is_valid_msg_id(name) {
                continue;
            }
            let path = self.folder.join(format!("{name}.json"));
            if !path.is_file() {
                continue;
            }
            let stored_rev = fs::read_to_string(&path)
                .ok()
                .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                .and_then(|v| v.get("rev").and_then(Value::as_i64))
                .unwrap_or(1);
            if stored_rev <= acked_rev {
                let _ = fs::remove_file(&path);
            }
        }
    }

    pub fn waiting(&self) -> Vec<Value> {
        let mut items = Vec::new();
        let Ok(entries) = fs::read_dir(&self.folder) else {
            return items;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path == self.seen_file || !path.is_file() {
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let parsed = fs::read_to_string(&path)
                .ok()
                .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                .filter(|v| {
                    v.is_object()
                        && v.get("id").and_then(Value::as_str).is_some_and(|s| !s.is_empty())
                        && v.get("t").and_then(Value::as_f64).is_some()
                        && v.get("her").is_some()
                });
            match parsed {
                Some(obj) => items.push(obj),
                None => {
                    let invalid = path.with_extension("invalid");
                    let _ = fs::rename(&path, invalid);
                }
            }
        }
        items.sort_by(|a, b| {
            let ta = a.get("t").and_then(Value::as_f64).unwrap_or(0.0);
            let tb = b.get("t").and_then(Value::as_f64).unwrap_or(0.0);
            ta.total_cmp(&tb)
        });
        items
    }

    pub fn enqueue(&self, item: &Value) -> Result<bool> {
        let inbox = self.folder.join("incoming");
        fs::create_dir_all(&inbox)?;
        let name = item
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("missing incoming message id"))?;
        if !is_valid_msg_id(name) {
            bail!("invalid incoming message id");
        }
        let path = inbox.join(format!("{name}.json"));
        if path.exists() {
            return Ok(false);
        }
        write_atomic(&path, &serde_json::to_string(item)?)?;
        Ok(true)
    }

    pub fn incoming(&self) -> Vec<Value> {
        let inbox = self.folder.join("incoming");
        let Ok(entries) = fs::read_dir(&inbox) else {
            return Vec::new();
        };
        let mut items = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(text) = fs::read_to_string(&path) {
                if let Ok(val) = serde_json::from_str::<Value>(&text) {
                    items.push(val);
                }
            }
        }
        items.sort_by(|a, b| {
            let ta = a.get("t").and_then(Value::as_f64).unwrap_or(0.0);
            let tb = b.get("t").and_then(Value::as_f64).unwrap_or(0.0);
            ta.total_cmp(&tb)
        });
        items
    }

    pub fn seen(&self, id: &str) -> bool {
        self.seen_ids.iter().any(|s| s == id)
    }

    pub fn remember(&mut self, id: &str) -> Result<()> {
        if !is_valid_msg_id(id) {
            bail!("invalid remembered message id");
        }
        if self.seen_ids.len() >= SEEN_KEEP {
            let drop_n = self.seen_ids.len() - (SEEN_KEEP - 1);
            self.seen_ids.drain(0..drop_n);
        }
        self.seen_ids.push(id.to_owned());
        write_atomic(&self.seen_file, &serde_json::to_string(&self.seen_ids)?)?;
        let incoming = self.folder.join("incoming").join(format!("{id}.json"));
        let _ = fs::remove_file(incoming);
        Ok(())
    }
}

pub fn make_device_summary(dev: &Device) -> Value {
    json!({
        "dev": dev.dev_b64(),
        "name": dev.name,
        "paired": dev.paired,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "wife_mobile_store_{tag}_{}",
            crate::crypto::now_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn dpapi_roundtrip_and_store_persistence() {
        let dir = temp_dir("dpapi");
        let dev = [1, 2, 3, 4, 5, 6, 7, 8];
        let key = [0x42u8; 32];
        {
            let mut store = Store::open(dir.clone()).unwrap();
            store.add(dev, "TestPhone".to_owned(), key).unwrap();
            store
                .save_mail(
                    MailConfig {
                        host: String::new(),
                        port: 0,
                        user: "alice@gmail.com".to_owned(),
                        password: "secret-app-password".to_owned(),
                    },
                    None,
                    0.0,
                )
                .unwrap();
        }
        {
            let store = Store::open(dir.clone()).unwrap();
            let loaded = store.devices.get(&dev).expect("device loaded");
            assert_eq!(loaded.name, "TestPhone");
            assert_eq!(loaded.key, key);
            assert_eq!(store.find(), "mail");
            let mail = store.mail_config().unwrap().expect("mail loaded");
            assert_eq!(mail.host, "imap.gmail.com");
            assert_eq!(mail.port, 993);
            assert_eq!(mail.password, "secret-app-password");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn outbox_revision_ack_and_incoming_dedup() {
        let dir = temp_dir("outbox");
        let mut outbox = Outbox::open(dir.clone()).unwrap();
        outbox
            .put(json!({"id": "m1", "t": 100, "rev": 1, "her": "A", "text": "hi"}))
            .unwrap();
        outbox
            .put(json!({"id": "m1", "t": 100, "her": "A", "text": "hi", "opus": "AA"}))
            .unwrap();
        let waiting = outbox.waiting();
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting[0]["rev"], 2);

        // Stale ack rev=1 must not delete rev=2 item.
        outbox.got(&[json!({"id": "m1", "rev": 1})]);
        assert_eq!(outbox.waiting().len(), 1);
        outbox.got(&[json!({"id": "m1", "rev": 2})]);
        assert!(outbox.waiting().is_empty());

        let incoming = json!({"id": "in1", "t": 200, "text": "hello"});
        assert!(outbox.enqueue(&incoming).unwrap());
        assert!(!outbox.enqueue(&incoming).unwrap());
        assert_eq!(outbox.incoming().len(), 1);
        outbox.remember("in1").unwrap();
        assert!(outbox.seen("in1"));
        assert!(outbox.incoming().is_empty());
        assert!(outbox.remember("../escape").is_err());
        assert!(outbox.remember("").is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
