//! The Python backend as a child process: spawn, handshake, watch, stop.
//!
//! Contract (backend/server.py --desktop):
//! * argv: -I -X utf8 server.py --desktop --data-dir <dir> --port 0
//! * env LLAMAFORGE_DESKTOP_TOKEN guards /api/desktop/* (header X-LlamaForge-Desktop)
//! * first stdout line: {"ready": true, "url": ...} or {"ready": false, "error": ...}
//! * stdin closing (this process died) makes the backend shut down by itself

use serde::Deserialize;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Manager};

const READY_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Default)]
pub struct Sidecar {
    inner: Mutex<Option<Running>>,
    booting: AtomicBool,
}

struct Running {
    child: Arc<Mutex<Child>>,
    stdin: Option<ChildStdin>,
    port: u16,
    url: String,
    token: String,
    stopping: Arc<AtomicBool>,
}

#[derive(Deserialize)]
struct Ready {
    ready: bool,
    url: Option<String>,
    error: Option<String>,
}

/// The app's own data dir (`%LOCALAPPDATA%\com.dadwritestech.llamaforge`,
/// `~/.local/share/com.dadwritestech.llamaforge`, `~/Library/Application Support/...`).
/// Never the script install's home (`%LOCALAPPDATA%\LlamaForge`, `~/.local/share/llamaforge`),
/// so the two installs can't touch each other's config, models or files.
pub fn data_dir(app: &AppHandle) -> PathBuf {
    app.path()
        .app_local_data_dir()
        .unwrap_or_else(|_| std::env::temp_dir().join("com.dadwritestech.llamaforge"))
}

pub fn log_dir(app: &AppHandle) -> PathBuf {
    data_dir(app).join("logs")
}

fn strip_unc(p: PathBuf) -> PathBuf {
    let s = p.to_string_lossy().to_string();
    match s.strip_prefix(r"\\?\") {
        Some(rest) => PathBuf::from(rest),
        None => p,
    }
}

/// (python, server.py): the bundled runtime; in debug builds, the repo + system Python.
fn runtime(app: &AppHandle) -> Result<(PathBuf, PathBuf), String> {
    if let Ok(res) = app.path().resource_dir() {
        let res = strip_unc(res);
        let py = if cfg!(windows) {
            res.join("python").join("python.exe")
        } else {
            res.join("python").join("bin").join("python3")
        };
        let script = res.join("app").join("backend").join("server.py");
        if py.is_file() && script.is_file() {
            return Ok((py, script));
        }
    }
    if cfg!(debug_assertions) {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        let script = repo.join("backend").join("server.py");
        let py = std::env::var_os("LLAMAFORGE_PYTHON")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(if cfg!(windows) { "python" } else { "python3" }));
        if script.is_file() {
            return Ok((py, script));
        }
    }
    Err("the bundled Python runtime is missing; reinstall LlamaForge".into())
}

fn new_token() -> String {
    let mut b = [0u8; 32];
    getrandom::getrandom(&mut b).expect("OS random source");
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn pct(s: &str) -> String {
    s.bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect()
}

fn splash_url(fragment: &str) -> String {
    let base = if cfg!(windows) { "http://tauri.localhost/index.html" } else { "tauri://localhost/index.html" };
    if fragment.is_empty() {
        base.to_string()
    } else {
        format!("{base}#{fragment}")
    }
}

fn navigate(app: &AppHandle, url: &str) {
    if let (Some(w), Ok(u)) = (app.get_webview_window("main"), tauri::Url::parse(url)) {
        let _ = w.navigate(u);
    }
}

/// The splash page reads `#error=` / `#crash=` and shows Retry + Open logs.
fn show_error(app: &AppHandle, kind: &str, msg: &str) {
    navigate(app, &splash_url(&format!("{kind}={}", pct(msg))));
}

fn open_log(dir: &Path) -> Option<File> {
    fs::create_dir_all(dir).ok()?;
    let p = dir.join("desktop-backend.log");
    if fs::metadata(&p).map(|m| m.len() > 5_000_000).unwrap_or(false) {
        let _ = fs::rename(&p, dir.join("desktop-backend.log.1"));
    }
    OpenOptions::new().create(true).append(true).open(p).ok()
}

fn port_of(url: &str) -> Option<u16> {
    tauri::Url::parse(url).ok()?.port()
}

/// A tiny HTTP/1.1 client for the backend's loopback port (no extra crates).
fn http(port: u16, method: &str, path: &str, token: &str, body: &str, timeout: Duration) -> Option<(u16, String)> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut s = TcpStream::connect_timeout(&addr, timeout).ok()?;
    s.set_read_timeout(Some(timeout)).ok()?;
    s.set_write_timeout(Some(timeout)).ok()?;
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-LlamaForge-Desktop: {token}\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).ok()?;
    let mut out = String::new();
    let _ = s.read_to_string(&mut out);
    let status = out.split_whitespace().nth(1)?.parse().ok()?;
    let body = out.split_once("\r\n\r\n").map(|x| x.1.to_string()).unwrap_or_default();
    Some((status, body))
}

/// Start the backend in the background and point the window at it (or at the error page).
pub fn boot(app: AppHandle) {
    if app.state::<Sidecar>().booting.swap(true, Ordering::SeqCst) {
        return;
    }
    thread::spawn(move || {
        let result = start(&app);
        app.state::<Sidecar>().booting.store(false, Ordering::SeqCst);
        match result {
            Ok(url) => navigate(&app, &url),
            Err(e) => show_error(&app, "error", &e),
        }
    });
}

fn start(app: &AppHandle) -> Result<String, String> {
    stop_running(app, false, Duration::from_secs(5)); // a retry after a crash
    let (py, script) = runtime(app)?;
    let data = data_dir(app);
    fs::create_dir_all(&data).map_err(|e| format!("cannot create {}: {e}", data.display()))?;
    let token = new_token();
    let mut cmd = Command::new(&py);
    cmd.arg("-I").arg("-X").arg("utf8").arg(&script)
        .arg("--desktop").arg("--data-dir").arg(&data).arg("--port").arg("0")
        .env("LLAMAFORGE_DESKTOP_TOKEN", &token)
        .env("PYTHONUNBUFFERED", "1")
        .current_dir(&data)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = cmd.spawn().map_err(|e| format!("could not start {}: {e}", py.display()))?;
    let stdin = child.stdin.take();
    let stdout = child.stdout.take().ok_or("backend has no stdout")?;
    let mut stderr = child.stderr.take().ok_or("backend has no stderr")?;

    let mut log = open_log(&log_dir(app));
    thread::spawn(move || {
        let mut buf = [0u8; 8192];
        loop {
            match stderr.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if let Some(f) = log.as_mut() {
                        let _ = f.write_all(&buf[..n]);
                    }
                }
            }
        }
    });

    let (tx, rx) = mpsc::channel::<Ready>();
    thread::spawn(move || {
        let mut sent = false;
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            if !sent {
                if let Ok(r) = serde_json::from_str::<Ready>(line.trim()) {
                    let _ = tx.send(r);
                    sent = true;
                }
            }
        }
    });

    let child = Arc::new(Mutex::new(child));
    let deadline = Instant::now() + READY_TIMEOUT;
    let ready = loop {
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(r) => break r,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if let Ok(Some(st)) = child.lock().unwrap().try_wait() {
                    return Err(format!("the backend exited during startup ({st}); see the log"));
                }
                if Instant::now() > deadline {
                    let _ = child.lock().unwrap().kill();
                    return Err("the backend did not start within 30 s; see the log".into());
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let mut c = child.lock().unwrap();
                let _ = c.kill();
                let st = c.wait().map(|s| s.to_string()).unwrap_or_default();
                return Err(format!("the backend exited during startup ({st}); see the log"));
            }
        }
    };
    if !ready.ready {
        let _ = child.lock().unwrap().kill();
        return Err(ready.error.unwrap_or_else(|| "the backend failed to start".into()));
    }
    let url = ready.url.ok_or("the backend's handshake had no url")?;
    let port = port_of(&url).ok_or("the backend's handshake url had no port")?;
    let stopping = Arc::new(AtomicBool::new(false));
    watch(app.clone(), child.clone(), stopping.clone());
    *app.state::<Sidecar>().inner.lock().unwrap() =
        Some(Running { child, stdin, port, url: url.clone(), token, stopping });
    Ok(url)
}

/// Show the crash page if the backend exits while nobody asked it to.
fn watch(app: AppHandle, child: Arc<Mutex<Child>>, stopping: Arc<AtomicBool>) {
    thread::spawn(move || loop {
        thread::sleep(Duration::from_secs(1));
        let done = child.lock().ok().and_then(|mut c| c.try_wait().ok().flatten());
        if let Some(st) = done {
            if !stopping.load(Ordering::SeqCst) {
                show_error(&app, "crash", &format!("The backend stopped unexpectedly ({st})."));
            }
            break;
        }
    });
}

/// Ask the backend to stop, wait up to `wait`, then kill it. No-op if none runs.
pub(crate) fn stop_running(app: &AppHandle, stop_engines: bool, wait: Duration) {
    let run = app.state::<Sidecar>().inner.lock().unwrap().take();
    let Some(mut run) = run else { return };
    run.stopping.store(true, Ordering::SeqCst);
    let body = format!("{{\"stop_engines\": {stop_engines}}}");
    let _ = http(run.port, "POST", "/api/desktop/shutdown", &run.token, &body, Duration::from_secs(3));
    let deadline = Instant::now() + wait;
    while Instant::now() < deadline {
        if let Ok(Some(_)) = run.child.lock().unwrap().try_wait() {
            return;
        }
        thread::sleep(Duration::from_millis(100));
    }
    drop(run.stdin.take()); // EOF on its stdin: the backend's own watchdog
    let _ = run.child.lock().unwrap().kill();
}

pub fn quit(app: AppHandle, stop_engines: bool) {
    thread::spawn(move || {
        let wait = Duration::from_secs(if stop_engines { 10 } else { 5 });
        stop_running(&app, stop_engines, wait);
        app.exit(0);
    });
}

pub fn on_exit(app: &AppHandle) {
    stop_running(app, false, Duration::from_secs(3));
}

pub fn open_in_browser(app: &AppHandle) {
    let url = app.state::<Sidecar>().inner.lock().unwrap().as_ref().map(|r| r.url.clone());
    if let Some(u) = url {
        crate::open_external(app, &u);
    }
}

/// Every 10 s: "LlamaForge - 1/5 models loaded" on the tray icon.
pub fn tooltip_loop(app: AppHandle) {
    thread::spawn(move || loop {
        thread::sleep(Duration::from_secs(10));
        let target = app.state::<Sidecar>().inner.lock().unwrap().as_ref().map(|r| (r.port, r.token.clone()));
        let Some((port, token)) = target else { continue };
        let text = match http(port, "GET", "/api/desktop/status", &token, "", Duration::from_secs(3)) {
            Some((200, body)) => {
                let v: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
                format!(
                    "LlamaForge - {}/{} models loaded",
                    v["loaded"].as_u64().unwrap_or(0),
                    v["total"].as_u64().unwrap_or(0)
                )
            }
            _ => "LlamaForge".to_string(),
        };
        if let Some(t) = app.tray_by_id("main") {
            let _ = t.set_tooltip(Some(text));
        }
    });
}

#[tauri::command]
pub fn retry(app: AppHandle) {
    navigate(&app, &splash_url(""));
    boot(app);
}

#[tauri::command]
pub fn open_logs(app: AppHandle) -> Result<(), String> {
    use tauri_plugin_opener::OpenerExt;
    let d = log_dir(&app);
    let _ = fs::create_dir_all(&d);
    app.opener().open_path(d.to_string_lossy(), None::<&str>).map_err(|e| e.to_string())
}
