use rand::RngCore;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub const SHUTDOWN_SECONDS: u64 = 20;

pub type IpcHandler = Arc<dyn Fn(&Map<String, Value>) -> Value + Send + Sync>;

pub fn daemon_file(data_dir: &Path) -> PathBuf {
    data_dir.join("runtime").join("daemon.json")
}

pub fn manager_file(data_dir: &Path) -> PathBuf {
    data_dir.join("runtime").join("manager.json")
}

fn random_token_hex32() -> String {
    let mut bytes = [0u8; 16];
    rand::thread_rng().fill_bytes(&mut bytes);
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub struct IPCServer {
    info_file: PathBuf,
    pub token: String,
    stop_flag: Arc<AtomicBool>,
    port: u16,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl IPCServer {
    pub fn start(handlers: HashMap<String, IpcHandler>, info_file: PathBuf) -> anyhow::Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        listener.set_nonblocking(true)?;
        let port = listener.local_addr()?.port();
        let token = random_token_hex32();
        if let Some(parent) = info_file.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let info = json!({
            "port": port,
            "token": token,
            "pid": std::process::id(),
        });
        std::fs::write(&info_file, serde_json::to_string(&info)?)?;

        let handlers = Arc::new(handlers);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = stop_flag.clone();
        let handlers_clone = handlers.clone();
        let token_clone = token.clone();

        let thread = std::thread::Builder::new()
            .name("ipc".to_string())
            .spawn(move || {
                while !stop_clone.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let h = handlers_clone.clone();
                            let t = token_clone.clone();
                            std::thread::spawn(move || handle_client(stream, &h, &t));
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(10));
                        }
                        Err(_) => break,
                    }
                }
            })?;

        Ok(Self {
            info_file,
            token,
            stop_flag,
            port,
            thread: Some(thread),
        })
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        if let Ok(text) = std::fs::read_to_string(&self.info_file) {
            if let Ok(val) = serde_json::from_str::<Value>(&text) {
                if val.get("pid").and_then(|v| v.as_u64()) == Some(std::process::id() as u64) {
                    let _ = std::fs::remove_file(&self.info_file);
                }
            }
        }
    }
}

impl Drop for IPCServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn handle_client(
    mut stream: TcpStream,
    handlers: &HashMap<String, IpcHandler>,
    token: &str,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let Ok(clone) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(clone);
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap_or(0) > 0 {
        let resp = match serde_json::from_str::<Map<String, Value>>(&line) {
            Ok(req) => {
                let req_token = req.get("token").and_then(|v| v.as_str()).unwrap_or("");
                if req_token != token {
                    json!({"ok": false, "error": "unauthorized"})
                } else {
                    let cmd = req.get("cmd").and_then(|v| v.as_str()).unwrap_or("");
                    match handlers.get(cmd) {
                        None => json!({"ok": false, "error": "unknown command"}),
                        Some(handler) => {
                            let mut out = match handler(&req) {
                                Value::Object(m) => m,
                                _ => Map::new(),
                            };
                            out.insert("ok".to_string(), Value::Bool(true));
                            Value::Object(out)
                        }
                    }
                }
            }
            Err(e) => json!({"ok": false, "error": e.to_string()}),
        };
        let encoded = format!("{}\n", resp);
        if stream.write_all(encoded.as_bytes()).is_err() {
            break;
        }
        line.clear();
    }
}

pub fn daemon_info(info_file: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(info_file).ok()?;
    serde_json::from_str(&text).ok()
}

pub fn ipc_request(cmd: &str, info_file: &Path, payload: Map<String, Value>, timeout: Duration) -> Value {
    let Some(info) = daemon_info(info_file) else {
        return json!({"ok": false, "error": "daemon not running"});
    };
    let Some(port) = info.get("port").and_then(|v| v.as_u64()) else {
        return json!({"ok": false, "error": "invalid daemon info"});
    };
    let Some(token) = info.get("token").and_then(|v| v.as_str()) else {
        return json!({"ok": false, "error": "invalid daemon token"});
    };
    let addr = format!("127.0.0.1:{port}");
    let Ok(addr_parsed) = addr.parse() else {
        return json!({"ok": false, "error": "bad address"});
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr_parsed, timeout) else {
        return json!({"ok": false, "error": "connection failed"});
    };
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let mut req = payload;
    req.insert("token".to_string(), Value::String(token.to_string()));
    req.insert("cmd".to_string(), Value::String(cmd.to_string()));
    let line = format!("{}\n", Value::Object(req));
    if stream.write_all(line.as_bytes()).is_err() {
        return json!({"ok": false, "error": "write failed"});
    }
    let mut reader = BufReader::new(stream);
    let mut resp_line = String::new();
    match reader.read_line(&mut resp_line) {
        Ok(0) | Err(_) => json!({"ok": false, "error": "empty response"}),
        Ok(_) => serde_json::from_str(&resp_line)
            .unwrap_or_else(|e| json!({"ok": false, "error": e.to_string()})),
    }
}
