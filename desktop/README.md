# LlamaForge desktop (optional)

**What it is:** an optional native wrapper around the same panel. The script install stays the main way to run LlamaForge.

**How it works:** the app bundles Python plus `backend/` and `web/`, spawns `server.py --desktop`, and does a JSON handshake on stdout. A small splash window shows startup progress and any failure, with Retry and Open logs.

**Where it keeps data:** `%LOCALAPPDATA%\LlamaForge` on Windows, or `~/.local/share/llamaforge` elsewhere. This is separate from a script install.

## Build

```sh
python desktop/scripts/stage.py
cd desktop/src-tauri && cargo tauri build --bundles nsis
```

The installer lands in `desktop/src-tauri/target/release/bundle/nsis/`.

## Dev

```sh
cd desktop/src-tauri && cargo tauri dev
```

The debug build falls back to the repo's backend and uses `LLAMAFORGE_PYTHON` or `python`.

## Signing

Windows builds are unsigned, so expect a SmartScreen "More info → Run anyway" prompt. macOS builds are experimental and ad-hoc signed.
