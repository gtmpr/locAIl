# locAIl

A cross-platform (**macOS, Windows, Linux**), symmetric peer-to-peer AI compute mesh, smart router, and zero-clutter ephemeral sandbox written in **Rust**.

Designed for developers with heterogeneous personal hardware (e.g., an Apple Silicon MacBook + Windows/Linux desktops with RTX 4090 / 3090 GPUs) who want to leverage idle local GPUs alongside subscription-backed CLIs (`claude`, `agy`) without cluttering their machines.

---

## Status: What's Done (v0.1.0)

| Component | Status | Details |
| :--- | :---: | :--- |
| **Symmetric Peer Daemon (`locail up`)** | Done | Single ~10 MB Rust binary; no single-machine controller lock-in. |
| **LAN Auto-Discovery (`mDNS`)** | Done | Advertises and discovers peers on `_locail._tcp.local.` + supports `static_peers` (LAN/Tailscale). |
| **Gaming/Workload-Aware Telemetry** | Done | Direct **NVML FFI** (`nvml-wrapper`) on Windows & Linux (auto-marks `BUSY` if a game/app exceeds GPU util or free VRAM thresholds); unified memory telemetry on Apple Silicon macOS. |
| **OpenAI-Compatible Router (`/v1`)** | Done | `/v1/models` and streaming `/v1/chat/completions` routing across IDLE local LLM nodes (`4090 > 3090 > Mac`) + direct `model: "claude"` / `"agy"` routing. |
| **Subscription CLI Adapters** | Done | Clean headless execution via `claude -p --output-format json` and `agy -p --output-format json` (`/api/delegate/claude`, `/api/delegate/agy`). |
| **Zero-Clutter Ephemeral Sandboxes** | Done | Zone 3 sandboxes (`~/.cache/locail/runs/`) using APFS `cp -c` (macOS) / reflink (Linux), isolated `TMPDIR`/`UV_CACHE_DIR`, and **automatic delete-after-use** on exit. |
| **Zero-Clutter Garbage Collection (`locail gc`)** | Done | Disk audit & sweep for Zone 3 sandboxes/traces and Zone 4 LRU model cache; **Zone 1 (user code & data) is never touched**. |
| **Content-Addressed BLAKE3 Sync** | Done | Streaming BLAKE3 manifests respecting `.locailignore` (syncs only Zone 1 clean code/data) + verified LAN model blob pulls (`/api/sync/models`, `/api/sync/blob/models/:hash`). |
| **Stdio MCP Server (`locail mcp`)** | Done | Exposes `mesh_status`, `mesh_delegate_claude`, `mesh_delegate_agy`, `mesh_run_ephemeral`, and `mesh_gc` to Claude Code, Antigravity, OpenCode, or Goose. |
| **Embedded Web Dashboard** | Done | Served directly from the Rust binary at `http://localhost:7777` (live peer cards, VRAM bars, BUSY reasons, one-click GC sweep). |
| **CI & Packaging** | Done | GitHub Actions workflow builds `locail-macos-arm64.dmg`, `locail-windows-x86_64.exe`, and `locail-linux-x86_64`. |

### Next Iteration Roadmap (v0.2.0)
- **`iroh` (`iroh-blobs`) multi-peer QUIC torrenting** for bidirectional folder sync & multi-source model pulls across LAN and NAT.
- **Auto-supervised `llama-server` & 96GB RPC pool toggle** directly from the dashboard/CLI.
- **Playwright, Agent S, and Mobile (`adb`/`simctl`) test-runner orchestration** with automatic trace pruning.
- **Remote GPU Python/PyTorch job dispatch** (`/api/exec` routing to idle 4090/3090 with dataset sync).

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
