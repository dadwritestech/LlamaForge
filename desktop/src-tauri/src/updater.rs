//! Optional self-updater (cargo feature "updater"). One tray item walks through
//! "Check for updates" -> "Install update X and restart" -> install. It never
//! installs on its own.

use std::sync::Mutex;
use std::time::Duration;

use tauri::menu::MenuItem;
use tauri::{AppHandle, Manager, Wry};
use tauri_plugin_updater::{Update, UpdaterExt};

#[derive(Default)]
struct State {
    item: Option<MenuItem<Wry>>,
    pending: Option<Update>,
    busy: bool,
}

pub struct Updates(Mutex<State>);

pub fn menu_item(app: &AppHandle) -> tauri::Result<MenuItem<Wry>> {
    let item = MenuItem::with_id(app, "update", "Check for updates", true, None::<&str>)?;
    app.manage(Updates(Mutex::new(State { item: Some(item.clone()), ..Default::default() })));
    Ok(item)
}

fn set_text(app: &AppHandle, text: &str) {
    if let Some(u) = app.try_state::<Updates>() {
        if let Some(item) = u.0.lock().unwrap().item.as_ref() {
            let _ = item.set_text(text);
        }
    }
}

pub fn clicked(app: &AppHandle) {
    let Some(u) = app.try_state::<Updates>() else { return };
    let pending = {
        let mut s = u.0.lock().unwrap();
        if s.busy {
            return;
        }
        s.busy = true;
        s.pending.take()
    };
    let app = app.clone();
    tauri::async_runtime::spawn(async move {
        match pending {
            None => check(&app).await,
            Some(update) => install(&app, update).await,
        }
        if let Some(u) = app.try_state::<Updates>() {
            u.0.lock().unwrap().busy = false;
        }
    });
}

async fn check(app: &AppHandle) {
    set_text(app, "Checking for updates...");
    let found = match app.updater() {
        Ok(up) => up.check().await,
        Err(e) => Err(e),
    };
    match found {
        Ok(Some(update)) => {
            set_text(app, &format!("Install update {} and restart", update.version));
            if let Some(u) = app.try_state::<Updates>() {
                u.0.lock().unwrap().pending = Some(update);
            }
        }
        Ok(None) => set_text(app, &format!("Up to date ({}), check again", app.package_info().version)),
        Err(e) => {
            eprintln!("update check failed: {e}");
            set_text(app, "Update check failed, try again");
        }
    }
}

async fn install(app: &AppHandle, update: Update) {
    set_text(app, &format!("Downloading {}...", update.version));
    // Download first, so a slow download never takes the panel down.
    let bytes = match update.download(|_, _| {}, || {}).await {
        Ok(b) => b,
        Err(e) => {
            eprintln!("update download failed: {e}");
            set_text(app, "Update download failed, check again");
            return;
        }
    };
    set_text(app, "Installing...");
    // The bundled backend runs from the install dir: stop it (models keep running)
    // before the installer replaces its files.
    let a = app.clone();
    let _ = tauri::async_runtime::spawn_blocking(move || {
        crate::sidecar::stop_running(&a, false, Duration::from_secs(5))
    })
    .await;
    match update.install(bytes) {
        Ok(()) => app.restart(),
        Err(e) => {
            eprintln!("update install failed: {e}");
            set_text(app, "Update failed, check again");
            crate::sidecar::boot(app.clone());
        }
    }
}
