pub use wife_i18n as i18n;

pub mod autostart;
pub mod bus;
pub mod character;
pub mod config;
pub mod cpu_topology;
pub mod embedded_assets;
pub mod home;
pub mod output_bus;
pub mod performance;
pub mod privacy;
pub mod proc;
pub mod text;

/// Created before DB, UI, and runtime and dropped last; for isolated local tests only.
#[cfg(feature = "test-workspace")]
pub struct TestWorkspace(std::path::PathBuf);

#[cfg(feature = "test-workspace")]
impl TestWorkspace {
    pub fn new(label: &str) -> Self {
        assert!(label.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'));
        let root = std::env::temp_dir().join(format!("wife_test_{label}_{}", rand::random::<u64>()));
        std::fs::create_dir(&root).unwrap();
        Self(root)
    }

    pub fn path(&self) -> std::path::PathBuf {
        self.0.clone()
    }
}

#[cfg(feature = "test-workspace")]
impl Drop for TestWorkspace {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        let parent = std::env::temp_dir().canonicalize().unwrap();
        let root = self.0.canonicalize().unwrap();
        assert_eq!(root.parent(), Some(parent.as_path()));
        assert_eq!(root.file_name(), self.0.file_name());
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            let mut pending = vec![root.clone()];
            while let Some(dir) = pending.pop() {
                for entry in std::fs::read_dir(dir).unwrap() {
                    let entry = entry.unwrap();
                    let meta = entry.metadata().unwrap();
                    assert_eq!(meta.file_attributes() & 0x400, 0, "test workspace contains reparse point");
                    if meta.is_dir() {
                        pending.push(entry.path());
                    }
                }
            }
        }
        std::fs::remove_dir_all(&root).unwrap_or_else(|e| panic!("failed cleaning test workspace {root:?} {e}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn test_privacy_redaction_levels() {
        let text = "api_key=sk-12345678 phone 13812345678 ip 192.168.1.10 card 6222021234567890123";
        let basic = privacy::redact(text, "basic");
        assert!(basic.contains("api_key=[REDACTED]"));
        assert!(basic.contains("13812345678"));
        let max = privacy::redact(text, "maximum");
        assert!(!max.contains("13812345678"));
        assert!(!max.contains("192.168.1.10"));
        assert!(!max.contains("6222021234567890123"));
    }

    #[test]
    fn test_bus_delivery() {
        let bus = bus::Bus::new();
        let count = Arc::new(AtomicUsize::new(0));
        let count2 = count.clone();
        bus.on(
            bus::Topic::Notify,
            Arc::new(move |v| {
                if v.get("x") == Some(&json!(42)) {
                    count2.fetch_add(1, Ordering::SeqCst);
                }
            }),
        );
        bus.start();
        bus.post(bus::Topic::Notify, json!({"x": 42}));
        for _ in 0..50 {
            if count.load(Ordering::SeqCst) == 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(count.load(Ordering::SeqCst), 1);
        bus.stop();
    }
}
