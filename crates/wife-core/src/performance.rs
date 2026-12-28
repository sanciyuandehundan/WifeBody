use parking_lot::Mutex;
use serde_json::{Map, Value};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

struct PerfState {
    path: Option<PathBuf>,
    run_id: String,
    epoch: Instant,
}

fn perf_state() -> &'static Mutex<PerfState> {
    static STATE: OnceLock<Mutex<PerfState>> = OnceLock::new();
    STATE.get_or_init(|| {
        Mutex::new(PerfState {
            path: None,
            run_id: String::new(),
            epoch: Instant::now(),
        })
    })
}

pub fn configure(path: Option<&Path>, run_id: &str) {
    let mut s = perf_state().lock();
    if let Some(p) = path {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        s.path = Some(p.to_path_buf());
    } else {
        s.path = None;
    }
    s.run_id = run_id.to_string();
    s.epoch = Instant::now();
}

pub fn record(event: &str, fields: Map<String, Value>) {
    let s = perf_state().lock();
    let Some(path) = s.path.as_ref() else {
        return;
    };
    let at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let monotonic_ns = s.epoch.elapsed().as_nanos() as u64;
    let mut row = Map::new();
    row.insert("run_id".to_string(), Value::String(s.run_id.clone()));
    row.insert("event".to_string(), Value::String(event.to_string()));
    row.insert("at".to_string(), Value::from(at));
    row.insert("monotonic_ns".to_string(), Value::from(monotonic_ns));
    row.insert("pid".to_string(), Value::from(std::process::id()));
    for (k, v) in fields {
        row.insert(k, v);
    }
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path) {
        if let Ok(line) = serde_json::to_string(&Value::Object(row)) {
            let _ = writeln!(f, "{line}");
        }
    }
}

pub fn elapsed_ms(start: Instant) -> f64 {
    (start.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0
}
