// Release builds have no console window on Windows.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    // WebKitGTK's DMA-BUF renderer shows a blank window on NVIDIA + Wayland.
    #[cfg(target_os = "linux")]
    {
        use std::path::Path;
        let nvidia = Path::new("/proc/driver/nvidia/version").exists() || Path::new("/dev/nvidia0").exists();
        if nvidia
            && std::env::var_os("WAYLAND_DISPLAY").is_some()
            && std::env::var_os("WEBKIT_DISABLE_DMABUF_RENDERER").is_none()
        {
            std::env::set_var("WEBKIT_DISABLE_DMABUF_RENDERER", "1");
        }
    }
    llamaforge_desktop_lib::run()
}
