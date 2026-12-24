# LlamaForge desktop (optional)

**What it is:** an optional native wrapper around the same panel. The script install stays the main way to run LlamaForge.

**How it works:** the app bundles Python plus `backend/` and `web/`, spawns `server.py --desktop`, and does a JSON handshake on stdout. A small splash window shows startup progress and any failure, with Retry and Open logs.

**Where it keeps data:** its own folder, `%LOCALAPPDATA%\com.dadwritestech.llamaforge` on Windows, `~/.local/share/com.dadwritestech.llamaforge` on Linux, `~/Library/Application Support/com.dadwritestech.llamaforge` on macOS. A script install keeps its own settings and models in its own folder; the two never share files, and the desktop app installs under the name "LlamaForge Desktop" so neither installer touches the other.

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

## Self-updater (optional)

Default builds have no updater. To ship one:

1. Generate a key pair once, on your own machine: `npx @tauri-apps/cli signer generate -w ~/.tauri/llamaforge-desktop.key`. Keep the private key out of the repo.
2. In the GitHub repo settings, add the secret `TAURI_SIGNING_PRIVATE_KEY` (the private key's contents) and, if you set one, `TAURI_SIGNING_PRIVATE_KEY_PASSWORD`; add the variable `TAURI_UPDATER_PUBKEY` (the `.pub` file's contents).
3. Push a `desktop-vX.Y.Z` tag. The release workflow builds with `--features updater`, signs the bundles and attaches `latest.json` to the draft prerelease.
4. Publish the draft with **Set as a pre-release** ticked (never **Set as the latest release**: the one-line installers fetch Latest), then run the **desktop promote** workflow with that tag. Installed apps see the update under the tray's **Check for updates**. Nothing installs without a click.
