# locAIl

A cross-platform (**macOS, Windows, Linux**), symmetric peer-to-peer AI compute mesh, smart router, and zero-clutter ephemeral sandbox written in **Rust**.

Designed for developers with heterogeneous personal hardware (e.g., an Apple Silicon MacBook + Windows/Linux desktops with RTX 4090 / 3090 GPUs) who want to leverage idle local GPUs alongside subscription-backed CLIs (`claude`, `agy`) without cluttering their machines.

---

## Status: What's Done (v0.4.0)

| Component | Status | Details |
| :--- | :---: | :--- |
| **Symmetric Peer Daemon (`locail` / `locail up`)** | Done | Single ~10 MB Rust binary; double-clicking auto-creates config, starts the daemon, and opens `http://127.0.0.1:7777`. |
| **LAN Auto-Discovery (`mDNS`)** | Done | Advertises and discovers peers on `_locail._tcp.local.` + supports `static_peers` (LAN/Tailscale). |
| **Dynamic Cross-Platform GPU Telemetry** | Done | Direct **NVML FFI** on Windows/Linux, **AMD ROCm (`rocm-smi`)** on Linux, and Apple Silicon unified memory on macOS — zero hardcoded GPU names, with configurable `node.priority_weight`. |
| **Gaming Auto-Evict** | Done | Automatically stops supervised `llama-server` / `rpc-server` the instant an external game or heavy app marks the node `BUSY`, immediately returning VRAM. |
| **OpenAI-Compatible Router (`/v1`)** | Done | `/v1/models` and streaming `/v1/chat/completions` routing across IDLE local LLM nodes + direct `model: "claude"` / `"agy"` routing. |
| **LLM & Pooled RPC Supervisor** | Done | Start/stop local `llama-server` and toggle `rpc-server` workers for cross-machine pooled inference directly from the API or embedded dashboard (`/api/llm/*`, `/api/rpc/*`). |
| **Subscription CLI Adapters** | Done | Clean headless execution via `claude -p --output-format json` and `agy -p --output-format json` (`/api/delegate/claude`, `/api/delegate/agy`). |
| **Cross-OS Ephemeral Sandboxes & Remote GPU Dispatch** | Done | Zone 3 sandboxes (`~/.cache/locail/runs/`) using APFS `cp -c` (macOS) / reflink (Linux), native OS shell dispatch (`cmd /C` on Windows, `sh -c` on macOS/Linux), automatic delete-after-use, and `locail run --remote` dispatch to the best IDLE GPU peer. |
| **Automated Test Runner (`locail test`)** | Done | Presets for `cli`, `web-playwright`, `desktop-gui`, `mobile-android`, and `mobile-ios`; deletes everything on pass and saves a compact TTL-pruned failure trace in Zone 3 on fail. |
| **Zero-Clutter Garbage Collection (`locail gc`)** | Done | Disk audit & sweep for Zone 3 sandboxes/traces and Zone 4 LRU model cache; **Zone 1 (user code & data) is never touched**. |
| **Trusted LAN Folder & Model Sync** | Done | Multi-peer round-robin BLAKE3 delta sync for `.locailignore`-filtered Zone 1 folders (`locail sync folder`), one-click LAN model discovery & pull across peers (`/api/peers/models`, `/api/sync/pull-model`), and runtime folder allowlist + Git diff viewer (`/api/worktree/diff`). |
| **Stdio MCP Server (`locail mcp` & `locail install-mcp`)** | Done | Exposes `mesh_status`, `mesh_delegate_claude`, `mesh_delegate_agy`, `mesh_run_ephemeral`, `mesh_run_test`, and `mesh_gc`, with `locail install-mcp` setup snippets for Claude Code, Antigravity, OpenCode, and Goose. |
| **Interactive Embedded Web Dashboard (v0.4)** | Done | Served directly from the Rust binary at `http://localhost:7777` (live peer cards, LLM & RPC pool controls, runtime folder allowlist + Git diff, LAN model catalog + one-click pull, cross-OS ephemeral GPU/test runner, router/CLI playground, GC & trace viewer). |
| **Cached CI & Automated GitHub Releases** | Done | GitHub Actions with `Swatinem/rust-cache` builds and publishes `locail-macos-arm64.dmg`, `locail-windows-x86_64.exe`, and `locail-linux-x86_64` directly to GitHub Releases on every `v*` tag. |

### Next Iteration Roadmap (v0.5.0)
- **NAT-traversing `iroh` (`iroh-blobs`) QUIC transport** for away-from-home P2P folder & model torrenting alongside LAN HTTP.
- **Native macOS `.app` bundle + Windows system tray icon** for zero-console background operation.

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
