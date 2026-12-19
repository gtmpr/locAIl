# locAIl

A cross-platform (**macOS, Windows, Linux**), symmetric peer-to-peer AI compute mesh, smart router, and zero-clutter ephemeral sandbox written in **Rust**.

Designed for developers with heterogeneous personal hardware (e.g., an Apple Silicon MacBook + Windows/Linux desktops with RTX 4090 / 3090 GPUs) who want to leverage idle local GPUs alongside subscription-backed CLIs (`claude`, `agy`) without cluttering their machines.

---

## Status: What's Done (v0.10.0 — locAIl Studio)

| Component | Status | Details |
| :--- | :---: | :--- |
| **Learn, Coach & Tier 1 Local Distillation (v0.10)** | Done | Local-only opt-in session recording with one-click **Learn & Coach Me** (`/api/learn/analyze`): drafts reusable **`SKILL.md`** skills, gives prompting/productivity feedback, saves **Golden Examples**, automatically injects matching skills & examples into local GPU prompts (`X-Locail-Distilled`), and exports **ChatML JSONL** ready for Tier 2 Unsloth QLoRA training. |
| **Native OS Folder Picker & Modern Studio UI (v0.9.2)** | Done | One-click **`+ Choose Folder`** opens native Finder (macOS), FolderBrowserDialog (Windows), or zenity/kdialog (Linux); crisp SVG sidebar, toast notifications, and in-app Apply-to-File modal. |
| **Native macOS `locAIl.app` DMG & Singleton Controls (v0.8)** | Done | `locail-macos-arm64.dmg` ships a real draggable **`locAIl.app`** + `/Applications` shortcut (runs silently without a Terminal window, inherits Homebrew/CLI/Antigravity PATH), cross-platform singleton check, `locail stop`, and in-UI **Quit Daemon**. |
| **Local Autonomous Agent Loop & Visual Artifacts (v0.9)** | Done | Toggle **Autonomous Agent (Zone 3 Sandbox)** in Chat (`/api/agent/run`): local GPUs run a multi-step `list_files` → `read_file` → `write_file` → `run_command` → `finish` loop inside a delete-after-use sandbox, harvest newly generated **Playwright screenshots & Python/matplotlib plots** inline (`/api/artifacts/*`), and present verified **Proposed Edits** with one-click **Apply to Zone 1**. |
| **Zero-Setup Engine Auto-Installer** | Done | One-click **Auto-Install llama.cpp** right from the Model Hub banner — downloads the matching CUDA/Metal/Linux `llama-server` & `rpc-server` release into Zone 2 (`~/.cache/locail/bin/`) with zero global PATH pollution. |
| **Built-in Vibe-Coding Edit / Apply Loop** | Done | Every code block in Chat has an **Apply to File** button (`/api/workspace/apply`) with optional **Zone 3 ephemeral pre-flight test verification** (only writes to Zone 1 if the sandbox test passes) + automatic Git Diff refresh. |
| **Modular Studio Desktop UI (`apps/studio-ui/`)** | Done | Built from scratch (100% MIT / Apache-2.0) with a left-rail desktop layout, smart readiness guard when no local LLM is running, persistent granted Zone 1 folders, clickable File Tree + Code Preview + Attach to Chat + Inline Git Diff. |
| **Hugging Face GGUF Search, Fit Badges & Live Downloader** | Done | Search HF Hub GGUF models with live **Hardware Fit Badges** (*Fits on node* vs *Needs Pool*), engine readiness banner, and streaming downloads into Zone 4 with real-time progress bar & MB/s (`/api/hf/*`). |
| **One-Click "Pool All Idle GPUs"** | Done | Auto-starts `rpc-server` on every IDLE LAN peer (skipping BUSY gaming PCs) and launches `llama-server --rpc ...` in one click (`/api/pool/start`, `/api/pool/stop`). |
| **Symmetric Peer Daemon (`locail` / `locail up`)** | Done | Single ~10 MB Rust binary; double-clicking auto-creates config, starts the daemon, and opens `http://127.0.0.1:7777`. |
| **LAN Auto-Discovery (`mDNS`) & Dynamic GPU Telemetry** | Done | Zero-config `_locail._tcp.local.` discovery + direct **NVML FFI** (Windows/Linux), **AMD ROCm** (Linux), Apple Silicon unified memory (macOS), configurable `priority_weight`, and **Gaming Auto-Evict**. |
| **OpenAI-Compatible Router (`/v1`) & Subscription CLIs** | Done | Streaming `/v1/chat/completions` across IDLE local GPUs + official headless `claude -p` & `agy -p` adapters. |
| **Cross-OS Ephemeral Sandboxes, Remote GPU & Test Runner** | Done | Zone 3 sandboxes (`cmd /C` on Windows, `sh -c` on macOS/Linux), APFS CoW/reflink cloning, automatic delete-after-use, `locail run --remote`, `locail test` presets (`cli`, `web-playwright`, `desktop-gui`, `mobile-android`, `mobile-ios`), and `locail gc`. |
| **Trusted LAN Folder/Model Sync & Stdio MCP Server** | Done | Multi-peer BLAKE3 delta sync for `.locailignore`-filtered Zone 1 folders & Zone 4 models, inline Git diff viewer, and `locail mcp` / `locail install-mcp`. |
| **Cached CI & Automated GitHub Releases** | Done | GitHub Actions publishes `locail-macos-arm64.dmg`, `locail-windows-x86_64.exe`, and `locail-linux-x86_64` to GitHub Releases on `v*` tags. |

### Next Iteration Roadmap (v0.6.0)
- **Auto-download `llama-server` / `rpc-server`** (CUDA on Windows, Metal on macOS) on first click if not already on PATH.
- **NAT-traversing `iroh` (`iroh-blobs`) QUIC transport** for away-from-home P2P folder & model torrenting.
- **Native macOS `.app` menu-bar & Windows system tray wrapper** (Tauri).

---

## Quickstart

```bash
# 1. Build (or grab locail-macos-arm64.dmg / locail-windows-x86_64.exe from releases/CI)
cargo build --release

# 2. Initialize local config (gitignored)
./target/release/locail init

# 3. Start the symmetric peer daemon + router + live dashboard (http://localhost:7777)
./target/release/locail up

# 4. Inspect live cluster state across LAN peers
./target/release/locail status

# 5. Run a command/script in an ephemeral zero-clutter sandbox (deleted after exit)
./target/release/locail run --workspace . -- python3 -c "print('hello from ephemeral sandbox')"

# 6. Audit or sweep Zone 3 & Zone 4 caches (never touches Zone 1 code/data)
./target/release/locail gc
./target/release/locail gc --sweep
```

### Packaging Locally
- **macOS (`.dmg`):**
  ```bash
  mkdir -p dist /tmp/locail-stage
  cp target/release/locail config.example.toml .locailignore README.md /tmp/locail-stage/
  hdiutil create -volname "locail" -srcfolder /tmp/locail-stage -ov -format UDZO dist/locail-macos-arm64.dmg
  rm -rf /tmp/locail-stage
  ```
- **Windows (`.exe`):**
  - Native on Windows: `cargo build --release --bin locail` → `target\release\locail.exe`
  - Or push to GitHub to let `.github/workflows/ci.yml` build both `.dmg` and `.exe` cleanly on native runners.

---

## Workspace Layout

- `crates/locail-core` — Shared types, config, capability manifest, 4-zone storage paths
- `crates/locail-telemetry` — Cross-platform GPU/VRAM busy detection (NVML, Apple Silicon) + mDNS discovery
- `crates/locail-sandbox` — Ephemeral APFS/reflink sandboxes, isolated `uv`/tmp runner, Zone 3/4 GC
- `crates/locail-sync` — Content-addressed BLAKE3 LAN model & `.locailignore` folder sync
- `crates/locail-router` — Axum OpenAI-compatible router, `claude`/`agy` adapters, embedded dashboard
- `crates/locail-mcp` — Stdio JSON-RPC 2.0 MCP server
- `crates/locail-cli` — Single cross-platform `locail` binary

## License

Dual-licensed under MIT or Apache-2.0.
