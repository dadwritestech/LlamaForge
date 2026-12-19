//! Tray icon and menu. Left click opens the window; the menu has both quits.

use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::AppHandle;

pub fn build(app: &AppHandle) -> tauri::Result<()> {
    let open = MenuItem::with_id(app, "open", "Open LlamaForge", true, None::<&str>)?;
    let browser = MenuItem::with_id(app, "browser", "Open in browser", true, None::<&str>)?;
    let sep = PredefinedMenuItem::separator(app)?;
    let quit_keep = MenuItem::with_id(app, "quit_keep", "Quit (keep models running)", true, None::<&str>)?;
    let quit_all = MenuItem::with_id(app, "quit_all", "Quit and stop models", true, None::<&str>)?;
    #[cfg(feature = "updater")]
    let update = crate::updater::menu_item(app)?;
    let mut items: Vec<&dyn tauri::menu::IsMenuItem<tauri::Wry>> = vec![&open, &browser];
    #[cfg(feature = "updater")]
    items.push(&update);
    items.push(&sep);
    items.push(&quit_keep);
    items.push(&quit_all);
    let menu = Menu::with_items(app, &items)?;
    let mut tray = TrayIconBuilder::with_id("main")
        .tooltip("LlamaForge")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(|app, event| match event.id.as_ref() {
            "open" => crate::show_main(app),
            "browser" => crate::sidecar::open_in_browser(app),
            "quit_keep" => crate::sidecar::quit(app.clone(), false),
            "quit_all" => crate::sidecar::quit(app.clone(), true),
            #[cfg(feature = "updater")]
            "update" => crate::updater::clicked(app),
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = event {
                crate::show_main(tray.app_handle());
            }
        });
    if let Some(icon) = app.default_window_icon() {
        tray = tray.icon(icon.clone());
    }
    tray.build(app)?;
    Ok(())
}
