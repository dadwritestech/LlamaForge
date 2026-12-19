//! LlamaForge desktop shell: a window, a tray and the Python backend as a child
//! process. No product logic lives here; the UI is the same web/ the browser gets.

mod sidecar;
mod tray;
#[cfg(feature = "updater")]
mod updater;

use tauri::{AppHandle, Manager, WebviewUrl, WebviewWindowBuilder, WindowEvent};

/// Sends target=_blank links and window.open() to the system browser. They are
/// routed through a sentinel host that on_navigation catches; same-window links
/// to other hosts are caught there directly.
const LINK_SCRIPT: &str = r#"
(function () {
  if (window.__lfLinks) return; window.__lfLinks = true;
  function web(u) { try { var x = new URL(u, location.href); return (x.protocol === 'http:' || x.protocol === 'https:') ? x.href : null; } catch (e) { return null; } }
  function out(u) { location.assign('https://lf-open.invalid/?u=' + encodeURIComponent(u)); }
  document.addEventListener('click', function (e) {
    var a = e.target && e.target.closest ? e.target.closest('a[href]') : null;
    if (!a || a.hasAttribute('download') || a.target !== '_blank') return;
    var u = web(a.href); if (!u) return;
    e.preventDefault(); out(u);
  }, true);
  var open = window.open;
  window.open = function (u) { var w = u ? web(String(u)) : null; if (w) { out(w); return null; } return open.apply(window, arguments); };
})();
"#;

pub fn show_main(app: &AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.unminimize();
        let _ = w.show();
        let _ = w.set_focus();
    }
}

/// Open an http(s) URL in the user's browser; anything else is ignored.
pub fn open_external(app: &AppHandle, u: &str) {
    use tauri_plugin_opener::OpenerExt;
    if let Ok(url) = tauri::Url::parse(u) {
        if url.scheme() == "http" || url.scheme() == "https" {
            let _ = app.opener().open_url(url.as_str(), None::<&str>);
        }
    }
}

fn nav_allowed(app: &AppHandle, url: &tauri::Url) -> bool {
    if url.host_str() == Some("lf-open.invalid") {
        if let Some((_, u)) = url.query_pairs().find(|(k, _)| k == "u") {
            open_external(app, &u);
        }
        return false;
    }
    if matches!(url.scheme(), "tauri" | "about" | "data" | "blob") {
        return true;
    }
    match url.host_str() {
        Some("tauri.localhost") | Some("127.0.0.1") | Some("localhost") => true,
        _ => {
            open_external(app, url.as_str());
            false
        }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let builder = tauri::Builder::default()
        // Must be first: a second launch focuses this one instead of starting a second backend.
        .plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| show_main(app)))
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_window_state::Builder::default().build());
    #[cfg(feature = "updater")]
    let builder = builder.plugin(tauri_plugin_updater::Builder::new().build());
    builder
        .manage(sidecar::Sidecar::default())
        .invoke_handler(tauri::generate_handler![sidecar::retry, sidecar::open_logs])
        .setup(|app| {
            let h = app.handle().clone();
            WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                .title("LlamaForge")
                .inner_size(1360.0, 900.0)
                .min_inner_size(900.0, 600.0)
                .initialization_script(LINK_SCRIPT)
                .on_navigation(move |url| nav_allowed(&h, url))
                .build()?;
            tray::build(app.handle())?;
            sidecar::boot(app.handle().clone());
            sidecar::tooltip_loop(app.handle().clone());
            Ok(())
        })
        .on_window_event(|window, event| {
            // Closing the window keeps LlamaForge in the tray, serving its clients.
            if let WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .build(tauri::generate_context!())
        .expect("failed to start LlamaForge")
        .run(|app, event| match event {
            // No code = the last window closed; only the tray's Quit items exit.
            tauri::RunEvent::ExitRequested { api, code, .. } if code.is_none() => api.prevent_exit(),
            tauri::RunEvent::Exit => sidecar::on_exit(app),
            _ => {}
        });
}
