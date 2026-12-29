//! Headless phone connection controller for Settings (zero `egui` dependency).
//! All network operations run on Tokio worker threads; UI reads JSON snapshots via IPC.

use crate::WifeUiState;
use anyhow::Result;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::oneshot;
use wife_core::config::WifeConfig;
use wife_i18n::{his, ErrKey, UiKey};
use wife_services::mobile_service::{MobileClient, MobileService};

/// Visibility and enablement context for polling mobile status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MobileTickContext {
    pub enabled: bool,
    pub active_view: bool,
}

/// Standard well-known IMAP provider table (TLS port 993).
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

fn is_non_public_domain(domain: &str) -> bool {
    let low = domain.trim().to_ascii_lowercase();
    low.is_empty()
        || !low.contains('.')
        || low.ends_with(".internal")
        || low.ends_with(".local")
        || low.ends_with(".localhost")
        || low.ends_with(".invalid")
        || low.ends_with(".example")
        || low.ends_with(".test")
        || low == "example.com"
        || low == "example.org"
        || low == "example.net"
}

/// Discovers IMAPS server and port via RFC 6186 DNS SRV (`_imaps._tcp.<domain>`) on Windows.
#[cfg(windows)]
pub fn discover_imap_srv(domain: &str) -> Option<(String, u16)> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    if is_non_public_domain(domain) {
        return None;
    }
    #[repr(C)]
    struct DnsSrvDataW {
        p_name_target: *const u16,
        w_priority: u16,
        w_weight: u16,
        w_port: u16,
        pad: u16,
    }
    #[repr(C)]
    struct DnsRecordW {
        p_next: *mut DnsRecordW,
        p_name: *const u16,
        w_type: u16,
        w_data_length: u16,
        flags: u32,
        dw_ttl: u32,
        dw_reserved: u32,
        srv: DnsSrvDataW,
    }
    #[link(name = "dnsapi")]
    extern "system" {
        fn DnsQuery_W(
            psz_name: *const u16,
            w_type: u16,
            options: u32,
            p_extra: *mut std::ffi::c_void,
            pp_query_results: *mut *mut DnsRecordW,
            p_reserved: *mut std::ffi::c_void,
        ) -> i32;
        fn DnsRecordListFree(p_record_list: *mut DnsRecordW, free_type: i32);
    }
    const DNS_TYPE_SRV: u16 = 0x0021;
    const DNS_QUERY_STANDARD: u32 = 0;
    const DNS_FREE_RECORD_LIST: i32 = 1;

    let qname: Vec<u16> = OsStr::new(&format!("_imaps._tcp.{}", domain.trim()))
        .encode_wide()
        .chain(Some(0))
        .collect();
    let mut list: *mut DnsRecordW = std::ptr::null_mut();
    let status = unsafe {
        DnsQuery_W(
            qname.as_ptr(),
            DNS_TYPE_SRV,
            DNS_QUERY_STANDARD,
            std::ptr::null_mut(),
            &mut list,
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
            if rec.w_type == DNS_TYPE_SRV && !rec.srv.p_name_target.is_null() && rec.srv.w_port > 0
            {
                let mut len = 0usize;
                while *rec.srv.p_name_target.add(len) != 0 {
                    len += 1;
                }
                let target = String::from_utf16_lossy(std::slice::from_raw_parts(
                    rec.srv.p_name_target,
                    len,
                ))
                .trim_end_matches('.')
                .to_string();
                if !target.is_empty() && target != "." {
                    let prio = rec.srv.w_priority;
                    if best.as_ref().is_none_or(|b| prio < b.0) {
                        best = Some((prio, target, rec.srv.w_port));
                    }
                }
            }
            cur = rec.p_next;
        }
        DnsRecordListFree(list, DNS_FREE_RECORD_LIST);
    }
    best.map(|(_, host, port)| (host, port))
}

#[cfg(not(windows))]
pub fn discover_imap_srv(_domain: &str) -> Option<(String, u16)> {
    None
}

/// Infers the IMAP server and TLS port from an email address via standard providers or RFC 6186
/// `_imaps._tcp.<domain>` DNS SRV discovery; returns `None` when manual override is required.
pub fn infer_imap_from_email(email: &str) -> Option<(&'static str, u16)> {
    let trimmed = email.trim();
    let (local, domain) = trimmed.rsplit_once('@')?;
    if local.trim().is_empty() || domain.trim().is_empty() {
        return None;
    }
    if let Some(known) = infer_imap_from_known_domain(domain) {
        return Some(known);
    }
    let domain_key = domain.trim().to_ascii_lowercase();
    static SRV_CACHE: std::sync::OnceLock<
        parking_lot::Mutex<std::collections::HashMap<String, Option<(&'static str, u16)>>>,
    > = std::sync::OnceLock::new();
    let cache = SRV_CACHE.get_or_init(|| parking_lot::Mutex::new(std::collections::HashMap::new()));
    if let Some(&hit) = cache.lock().get(&domain_key) {
        return hit;
    }
    let resolved = discover_imap_srv(&domain_key).map(|(host, port)| {
        let leaked: &'static str = Box::leak(host.into_boxed_str());
        (leaked, port)
    });
    let mut guard = cache.lock();
    if guard.len() < 128 {
        guard.insert(domain_key, resolved);
    }
    resolved
}

impl WifeUiState {
    pub fn start_mobile_service(
        &mut self,
        port: u16,
        rt: tokio::runtime::Handle,
    ) -> Option<MobileService> {
        self.mobile.rt_handle = Some(rt.clone());
        match MobileService::start(
            &self.project_root,
            port,
            self.config.get_bool("mobile_enabled", true),
            rt,
        ) {
            Ok(service) => {
                self.mobile.client = Some(service.client());
                Some(service)
            }
            Err(e) => {
                self.mobile.error = e.to_string();
                None
            }
        }
    }
}

pub(crate) enum MobileAction {
    Status,
    Begin,
    Cancel,
    Copy(String),
    Show(String),
    Forget(String),
    Settings(Value),
    Guard(bool),
    Mail(Value),
    Clear,
}

#[derive(Default)]
pub(crate) struct MobilePanel {
    pub(crate) client: Option<MobileClient>,
    pub(crate) rt_handle: Option<tokio::runtime::Handle>,
    pending: Option<(Option<UiKey>, oneshot::Receiver<(MobileAction, Result<Value>)>)>,
    next: Option<Instant>,
    pub(crate) status: Value,
    pub(crate) pair: Value,
    pub(crate) address: Value,
    pub(crate) note: String,
    pub(crate) error: String,
    pub(crate) offline: String,
    pub(crate) host: String,
    pub(crate) port: String,
    pub(crate) user: String,
    pub(crate) last_copied_uri: Option<String>,
    wake_cb: Option<Arc<dyn Fn() + Send + Sync>>,
}

fn text(v: &Value) -> &str {
    v.as_str().unwrap_or_default()
}

#[cfg(test)]
pub(crate) fn connected_item(his: &wife_i18n::HisLocale<'_>, phone: &Value) -> wife_i18n::UiText {
    his.fmt_mobile_connected_item(text(&phone["doing"]), text(&phone["name"]))
}

impl MobilePanel {
    pub(crate) fn set_wake_callback(&mut self, cb: Arc<dyn Fn() + Send + Sync>) {
        self.wake_cb = Some(cb);
    }

    pub(crate) fn send(&mut self, mut action: MobileAction) {
        let Some(api) = self.client.clone() else {
            return;
        };
        let Some(rt) = self
            .rt_handle
            .clone()
            .or_else(|| tokio::runtime::Handle::try_current().ok())
        else {
            return;
        };
        let (tx, rx) = oneshot::channel();
        let wake = self.wake_cb.clone();
        let message = match action {
            MobileAction::Status => None,
            MobileAction::Guard(_) => Some(UiKey::MobileActionGuard),
            MobileAction::Mail(_) => Some(UiKey::MobileActionMail),
            _ => Some(UiKey::MobileActionUpdating),
        };
        if message.is_some() {
            self.note.clear();
            self.error.clear();
        }
        self.pending = Some((message, rx));
        rt.spawn(async move {
            let result = match &mut action {
                MobileAction::Status => api.status().await,
                MobileAction::Begin => api.pair_begin().await,
                MobileAction::Cancel => api.pair_cancel().await,
                MobileAction::Copy(dev) | MobileAction::Show(dev) => api.device_here_uri(dev).await,
                MobileAction::Forget(dev) => api.device_forget(dev).await,
                MobileAction::Settings(values) => api.update_settings(values.take()).await,
                MobileAction::Guard(on) => api.set_pan_guard(*on).await,
                MobileAction::Mail(config) => {
                    let res = api.save_mail(config.take()).await;
                    if res.is_ok() {
                        let _ = api.update_settings(json!({"find": "mail"})).await;
                    }
                    res
                }
                MobileAction::Clear => {
                    let res = api.clear_mail().await;
                    if res.is_ok() {
                        let _ = api.update_settings(json!({"find": "ipv6"})).await;
                    }
                    res
                }
            };
            let _ = tx.send((action, result));
            if let Some(w) = wake {
                w();
            }
        });
    }

    fn apply_status(&mut self, status: Value) {
        self.offline.clear();
        if self.status.is_null() {
            let mail = &status["mail_config"];
            self.host = text(&mail["host"]).into();
            self.user = text(&mail["user"]).into();
            let port_num = mail["port"].as_u64().unwrap_or(993);
            self.port = port_num.to_string();
        }
        if status["pairing"]["active"] != true {
            self.pair = Value::Null;
        }
        self.status = status;
    }

    /// Polls any completed async response and schedules periodic status refresh when active.
    pub(crate) fn tick(&mut self, ctx: MobileTickContext) -> bool {
        let mut changed = self.receive();
        if ctx.enabled
            && ctx.active_view
            && self.pending.is_none()
            && self.next.is_none_or(|t| t <= Instant::now())
        {
            self.send(MobileAction::Status);
            changed = true;
        }
        changed
    }

    pub(crate) fn receive(&mut self) -> bool {
        let Some((_, rx)) = &mut self.pending else {
            return false;
        };
        let (action, result) = match rx.try_recv() {
            Ok(res) => res,
            Err(oneshot::error::TryRecvError::Empty) => return false,
            Err(_) => (
                MobileAction::Status,
                Err(anyhow::anyhow!("{}", his().error(ErrKey::ErrorMobileInterrupted))),
            ),
        };
        self.pending = None;
        self.next = None;
        let mut data = match result {
            Ok(data) => data,
            Err(e) => {
                if matches!(action, MobileAction::Status) {
                    self.offline = e.to_string();
                } else {
                    self.error = e.to_string();
                }
                self.next = Some(Instant::now() + Duration::from_secs(3));
                return true;
            }
        };
        match action {
            MobileAction::Status => {
                self.apply_status(data);
                self.next = Some(
                    Instant::now()
                        + Duration::from_secs(if self.pair.is_null() { 4 } else { 1 }),
                );
            }
            MobileAction::Begin => {
                self.pair = data;
                self.next = Some(Instant::now() + Duration::from_secs(1));
            }
            MobileAction::Cancel => self.pair = Value::Null,
            MobileAction::Copy(_) => {
                self.last_copied_uri = Some(text(&data["uri"]).to_owned());
                self.note = his()
                    .text(if data["has_away"] == true {
                        UiKey::MobileCopiedUri
                    } else {
                        UiKey::MobileCopiedUriLocal
                    })
                    .into_string();
            }
            MobileAction::Show(_) => self.address = data,
            MobileAction::Forget(_) => {
                self.note = his().text(UiKey::MobileForgotDevice).into_string();
            }
            MobileAction::Settings(_) => {
                let status = data["status"].take();
                self.apply_status(status);
                self.note = his().text(UiKey::CommonSaved).into_string();
            }
            MobileAction::Guard(_) | MobileAction::Mail(_) => {
                self.note = text(&data["message"]).into();
            }
            MobileAction::Clear => {
                self.user.clear();
                self.host.clear();
                self.port = "993".into();
                self.note = his().text(UiKey::MobileMailCleared).into_string();
            }
        }
        true
    }

    pub(crate) fn set_enabled(&mut self, cfg: &mut WifeConfig, enabled: bool) {
        cfg.values.insert("mobile_enabled".into(), json!(enabled));
        if let Err(e) = cfg.save() {
            cfg.values.insert("mobile_enabled".into(), json!(!enabled));
            self.error = his().fmt_error_config_save(&e.to_string()).into_string();
        } else if let Some(client) = self.client.clone() {
            let wake = self.wake_cb.clone();
            client.set_enabled(enabled);
            *self = Self {
                client: Some(client),
                wake_cb: wake,
                ..Default::default()
            };
        }
    }

    pub(crate) fn leave_settings(&mut self) {
        self.receive();
        self.address = Value::Null;
        if !self.pair.is_null() && self.pending.as_ref().is_none_or(|(m, _)| m.is_none()) {
            self.pair = Value::Null;
            self.send(MobileAction::Cancel);
        }
    }

    pub(crate) fn to_json(&self, cfg: &WifeConfig) -> Value {
        let enabled = cfg.get_bool("mobile_enabled", true);
        let busy_msg = self
            .pending
            .as_ref()
            .and_then(|(m, _)| *m)
            .map(|k| his().text(k).into_string());
        let pair_remaining = if !self.pair.is_null() {
            let s = (self.pair["expires_at"].as_f64().unwrap_or_default()
                - chrono::Utc::now().timestamp_millis() as f64 / 1000.0)
                .ceil() as i64;
            s.max(0)
        } else {
            0
        };
        json!({
            "enabled": enabled,
            "busy_message": busy_msg,
            "note": self.note,
            "error": self.error,
            "offline": self.offline,
            "status": self.status,
            "pair": self.pair,
            "pair_remaining_secs": pair_remaining,
            "address": self.address,
            "mail_user": self.user,
            "mail_host": self.host,
            "mail_port": self.port,
            "last_copied_uri": self.last_copied_uri,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fx() -> &'static Value {
        static FX: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
        FX.get_or_init(|| {
            serde_json::from_str(include_str!("../tests/fixtures/mobile_panel.json"))
                .expect("valid mobile_panel fixture json")
        })
    }

    #[test]
    fn connected_phone_shows_name_before_activity() {
        let phone = json!({"name": "Phone A", "doing": "USB"});
        for lang in wife_i18n::Lang::ALL {
            let ctx = wife_i18n::LocaleContext::new(wife_i18n::Lang::Zh, lang);
            let line = connected_item(&ctx.his(), &phone).into_string();
            assert!(line.find("Phone A").unwrap() < line.find("USB").unwrap());
        }
    }

    #[test]
    fn refresh_preserves_drafts_and_clears_consumed_pair_code() {
        let mut panel = MobilePanel::default();
        let mut status = json!({
            "find":"mail", "pairing":{"active":true}, "mapped_ipv4":"",
            "mail_config":{"host":"imap.example.org", "port":993},
            "devices":[{"dev":"test","name":"iPhone","paired":1}],
            "phones":[{"name":"iPhone","doing":"USB"}],
            "endpoints":[{"id":"a","name": fx()["endpoint_name"]}]
        });
        panel.apply_status(status.clone());
        panel.user = "draft@example.org".into();
        panel.host = "imap.custom.org".into();
        panel.pair = json!({
            "uri": "wife://pair?v=1&pc=test&s=test&n=PC&l=192.168.1.2:18766",
            "qr_matrix": [[true, false], [false, true]],
            "expires_at": chrono::Utc::now().timestamp() + 300
        });
        panel.address = panel.pair.clone();
        let workspace = wife_core::TestWorkspace::new("mobile_panel");
        let cfg = WifeConfig::load(&workspace.path(), None);
        let snap = panel.to_json(&cfg);
        assert_eq!(snap["enabled"], true);
        assert_eq!(snap["pair"]["qr_matrix"][0][0], true);
        status["pairing"]["active"] = json!(false);
        panel.apply_status(status);
        assert!(panel.pair.is_null());
        assert_eq!(panel.host, "imap.custom.org");
        assert_eq!(panel.user, "draft@example.org");
    }

    #[test]
    fn test_infer_imap_from_email_known_and_custom_domains() {
        assert_eq!(
            infer_imap_from_email("alice@gmail.com"),
            Some(("imap.gmail.com", 993))
        );
        assert_eq!(
            infer_imap_from_email("  BOB@iCloud.com "),
            Some(("imap.mail.me.com", 993))
        );
        assert_eq!(
            infer_imap_from_email("user@me.com"),
            Some(("imap.mail.me.com", 993))
        );
        assert_eq!(
            infer_imap_from_email("user@outlook.com"),
            Some(("outlook.office365.com", 993))
        );
        assert_eq!(
            infer_imap_from_email("user@hotmail.com"),
            Some(("outlook.office365.com", 993))
        );
        assert_eq!(
            infer_imap_from_email("user@live.com"),
            Some(("outlook.office365.com", 993))
        );
        assert_eq!(
            infer_imap_from_email("user@fastmail.com"),
            Some(("imap.fastmail.com", 993))
        );

        assert_eq!(infer_imap_from_email("admin@my-company.internal"), None);
        assert_eq!(infer_imap_from_email("selfhosted@example.org"), None);
        assert_eq!(infer_imap_from_email("not-an-email"), None);
        assert_eq!(infer_imap_from_email("@gmail.com"), None);
    }

    #[test]
    fn begin_pairing_defers_next_status_poll() {
        let mut panel = MobilePanel::default();
        let (tx, rx) = oneshot::channel();
        panel.pending = Some((Some(UiKey::MobileActionUpdating), rx));
        let pair_data = json!({
            "uri": "wife://pair?v=1&pc=a&s=b&n=PC&l=192.168.1.2:18766",
            "expires_at": chrono::Utc::now().timestamp() + 300,
            "qr_matrix": [[true]]
        });
        assert!(tx.send((MobileAction::Begin, Ok(pair_data.clone()))).is_ok());
        let before = Instant::now();
        assert!(panel.receive());
        assert_eq!(panel.pair, pair_data);
        assert!(panel
            .next
            .is_some_and(|t| t > before + Duration::from_millis(500)));
    }

    #[test]
    fn start_mobile_service_and_panel_send_work_outside_tokio_context() {
        let ws = wife_core::TestWorkspace::new("mobile_no_tokio_ctx");
        let root = ws.path();
        let tokio_rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let handle = tokio_rt.handle().clone();

        // Execute strictly on a plain OS thread with NO entered Tokio runtime context.
        let join = std::thread::spawn(move || {
            assert!(
                tokio::runtime::Handle::try_current().is_err(),
                "test thread must not have an ambient Tokio runtime"
            );
            let bus = wife_core::bus::Bus::new();
            let mut st = WifeUiState::open_headless(
                root.clone(),
                root.join("Wife.exe"),
                None,
                bus,
                None,
            )
            .unwrap();
            st.config.values.insert("mobile_enabled".into(), json!(false));

            let mut service = st
                .start_mobile_service(0, handle)
                .expect("start_mobile_service must succeed outside Tokio runtime");
            assert!(st.mobile.client.is_some());
            assert!(st.mobile.rt_handle.is_some());

            // Dispatch an async MobileAction::Status via MobilePanel::send on this non-Tokio thread.
            let (woke_tx, woke_rx) = std::sync::mpsc::channel();
            st.mobile.set_wake_callback(Arc::new(move || {
                let _ = woke_tx.send(());
            }));
            st.mobile.send(MobileAction::Status);
            woke_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("MobilePanel::send task must complete on explicit runtime handle");
            assert!(st.mobile.receive());
            service.stop();
        });
        join.join()
            .expect("plain non-Tokio thread must not panic on start_mobile_service or send");
        tokio_rt.shutdown_timeout(Duration::from_secs(1));
    }
}
