# locAIl

[![Latest Release](https://img.shields.io/github/v/release/gtmpr/locAIl?label=latest%20release&color=10b981)](https://github.com/gtmpr/locAIl/releases/latest)
[![CI](https://github.com/gtmpr/locAIl/actions/workflows/ci.yml/badge.svg)](https://github.com/gtmpr/locAIl/actions/workflows/ci.yml)

A cross-platform (**macOS, Windows, Linux**), symmetric peer-to-peer AI compute mesh, smart router, and zero-clutter ephemeral sandbox written in **Rust**.

Designed for developers with heterogeneous personal hardware (e.g., an Apple Silicon MacBook + Windows/Linux desktops with RTX 4090 / 3090 GPUs) who want to leverage idle local GPUs alongside subscription-backed CLIs (`claude`, `agy`) without cluttering their machines.

## Download Latest Builds

These links always point to the newest GitHub Release automatically:

| Platform | Direct Download |
| :--- | :--- |
| **macOS (Apple Silicon)** | [`locail-macos-arm64.dmg`](https://github.com/gtmpr/locAIl/releases/latest/download/locail-macos-arm64.dmg) |
| **Windows (x64)** | [`locail-windows-x86_64.exe`](https://github.com/gtmpr/locAIl/releases/latest/download/locail-windows-x86_64.exe) |
| **Linux (x64)** | [`locail-linux-x86_64`](https://github.com/gtmpr/locAIl/releases/latest/download/locail-linux-x86_64) |
| **All Releases & Notes** | [github.com/gtmpr/locAIl/releases/latest](https://github.com/gtmpr/locAIl/releases/latest) |

---

## Why locAIl? (USP)

Most local AI tools either run on **one machine** (LM Studio, Unsloth Studio, Ollama) or try to **slice one model's layers** across machines (`exo`, `distributed-llama`, `llama.cpp --rpc`), which stalls over Wi-Fi/Tailscale.

**locAIl is built for developers with mixed everyday hardware** (e.g., a MacBook + a gaming Windows/Linux desktop with an RTX 4090/3090) and wins on four things together:

1. **Gaming-Aware Auto-Routing:** Zero-config discovery across macOS, Windows, and Linux. Automatically routes work to your fastest idle GPU (**2.58× faster** on an RTX 4090 over Tailscale than Mac M4 Max alone), auto-evicts VRAM the moment you launch a game, and fails over cleanly with zero manual switching.
2. **Task-Parallel Multi-Node Dispatch (Over Layer Splitting):** Instead of paying per-token network latency across Wi-Fi/Tailscale, `/api/mesh/dispatch` fans independent tasks/subagents concurrently across all idle GPUs using a work-stealing queue — hitting **161.96 tok/s aggregate (3.02× faster wall time)** across Mac M4 Max + RTX 4090 in our 3-task Snake benchmark (vs. `12.9–14.9 tok/s` for Tailscale `--rpc` layer splitting).
3. **Zero-Clutter Ephemeral Sandboxes (Zone 3):** Agent edits, Python scripts, and Playwright tests execute in delete-after-use sandboxes with automatic OS memory reserves (`os_reserve_gb`, default `8 GB`) on macOS, Windows, and Linux — your projects and disks stay clean.
4. **One ~10 MB Rust Binary + Unified Gateway:** Combines your local runtimes (`Unsloth`, `LM Studio`, `Ollama`, `llama-server`) and installed CLIs (`claude`, `agy`, `opencode`) behind a single OpenAI `/v1` + MCP endpoint, with zero Python/Docker cluster setup.

### How locAIl Compares

| Tool | Best At | Gap locAIl Fills |
| :--- | :--- | :--- |
| **`exo`** | Multi-Mac layer/tensor splitting over Thunderbolt/10GbE for 70B+ models | Not built for gaming-aware Windows + Mac routing, task-parallel dispatch, or Zone 3 ephemeral sandboxes |
| **`llama.cpp` RPC** | Low-level cross-OS GGUF tensor offload | No peer discovery, no gaming auto-evict, no router, slow cold transfers over Tailscale |
| **`vLLM` + `Ray` / `LiteLLM`** | Production Linux server-rack load balancing | Requires server/Docker/YAML setup; not a zero-config desktop binary |
| **LM Studio / Unsloth / Ollama** | Single-machine local inference & model UX | Single-node only — no automatic multi-PC routing, gaming eviction, or cross-machine dispatch |
| **`locAIl`** | **Personal multi-GPU smart router + task-parallel dispatch + ephemeral agent sandboxes** | Layer splitting (`--rpc`) is kept opt-in for wired/10GbE oversized models |

### Honest Gap Analysis

**What they have that `locAIl` doesn't:**
- **`exo` / `distributed-llama` / `Petals`:** Polished multi-Mac Thunderbolt/RDMA layer & tensor sharding for single 70B–400B+ models, plus larger communities.
- **`vLLM` + `Ray` / `LiteLLM`:** Production-grade EWMA `tok/s` & TTFT tracking, continuous batching, queuing, retries, API key auth, and observability dashboards.
- **LM Studio / Unsloth Studio / Ollama:** Mature single-machine engines (native MLX/Splash/Flash-Attention), polished model UX, and authenticated remote servers (e.g., LM Studio Bearer token support is not yet in `locAIl`).
- **Claude Code / Antigravity / Codex / OpenCode:** Deeper autonomous multi-file refactoring, automatic parallel subagent decomposition, richer diff/review UIs, and tighter IDE/terminal integration.
- **Remaining platform polish:** OS login service (`launchd` / Task Scheduler / `systemd`), Wake-on-LAN / Sleep controls, system tray wrapper, Windows Radeon (Vulkan/WMI) telemetry, and LAN-subnet preference over Tailscale relay for `--rpc`.

**What `locAIl` has that they don't:**
- **Gaming-aware heterogeneous mesh (Mac + Windows RTX 4090/3090 + Linux):** Zero-config mDNS + Tailscale discovery, live VRAM telemetry, automatic VRAM eviction the moment a game launches, and instant fallback to another idle device.
- **Task-parallel multi-node dispatch (`POST /api/mesh/dispatch`):** Work-stealing queue across *different* backends (`Unsloth` on Mac + `llama-server` on 4090, etc.) with zero per-token network overhead (**161.96 tok/s aggregate, 3.02× faster** than Mac alone).
- **Zero-clutter 4-zone architecture & Zone 3 ephemeral sandboxes:** Delete-after-use test/agent sandboxes, file checkpoints with one-click Undo, and enforced `os_reserve_gb` (default `8 GB`) across macOS, Windows, and Linux.
- **One ~10 MB Rust binary + unified OpenAI `/v1` & MCP gateway:** Bridges local GPUs, discovered runtimes, installed CLIs (`claude`, `agy`, `opencode`), and stdio MCP servers — no Python, Docker, or YAML setup.
- **Local learning & distillation loop (`Learn & Coach`):** Drafts reusable `SKILL.md` skills from local sessions, injects saved best Q&As (`Teach Local AI`) into local GPU prompts, and generates ephemeral Zone 3 Unsloth QLoRA scripts.

---

## Status: What's Done (v0.19.0 — locAIl Studio)

| Component | Status | Details |
| :--- | :---: | :--- |
| **Hybrid MinionS, Best-of-N, EWMA Routing & Full Studio Ergonomics (v0.19.0)** | Done | Added Stanford `MinionS`-style hybrid endpoint (`POST /api/mesh/minions`), parallel Zone 3 `Best-of-N` verified patching (`POST /api/agent/best-of-n`), test-gated escalation, `grep_search` + line-ranged `read_file` + `scout_repo` context isolation, automatic `AGENTS.md`/`CLAUDE.md` loading, live EWMA `tok/s` scoring, `auth_required` runtime badges + Bearer token API, true backend `/api/runs/cancel`, Markdown tables, sidebar Recent Chats, Tools menu, context token meter, `@file` + drag-drop/paste image attachments, and rich card persistence. |
| **Chat Ergonomics: Persistent Sessions, Retry/Edit/Copy, Settings & Slash Commands (v0.18.0)** | Done | Persists chat sessions across reloads (`localStorage`) with a session switcher; adds **Copy**, **Retry / Regenerate**, and **Edit & Re-run** buttons on messages; adds a collapsible **Settings** bar (Temperature, Max Tokens, Custom System Prompt); adds `/review`, `/plan`, `/compact`, `/clear`, and `/help` slash commands in the composer. |
| **Workflow-Intent Layer, Built-in Playbooks, Mesh Deep Review & Clean Markdown (v0.17.0)** | Done | Added `WorkflowIntent` classifier (`explain_analyze`, `review_audit`, `plan_design`, `implement_fix`, `ambiguous`) + `GET /api/mesh/intent` enforcing read-only mode on explain/review/plan runs; auto-seeded 4 structured `SKILL.md` playbooks (`repo-onboarding`, `code-review`, `bug-triage`, `architecture-tradeoffs`); added opt-in **Mesh Deep Review** (`POST /api/mesh/deep-review`) fanning 3 parallel lenses + synthesizer across idle GPUs; upgraded Studio `renderMarkdown` to render headings, lists, links, and hide raw `file:///` URIs as clean filename pills. |
| **Tier 1 `Auto (Best for Task)` Router & UX Controls (v0.16.0)** | Done | Added lightweight task classifier (`vision`, `embed`, `coding`, `reasoning`, `fast_chat`) + `GET /api/mesh/auto-route` + `model: "auto"` in `/v1/chat/completions`, preferring already-loaded matching models across `IDLE` nodes (zero reload penalty) and reporting `X-Locail-Task` / `X-Locail-AutoModel` in Chat. Also includes the live **Stop** button (`AbortController`) and **Switch to Agent** suggestion banner. |
| **Cross-OS Memory Reserve Guard (v0.15.1)** | Done | Added configurable `telemetry.os_reserve_gb` (default `8.0 GB`) enforced on **macOS, Windows, and Linux** — caps reported CPU/unified RAM budgets and blocks `llama-server` / pool launches that would dip below OS headroom (with split-GGUF shard summing and optional `force: true` override). |
| **Speed-Aware Worker Ranking & Parallel Multi-Node Dispatch (v0.15)** | Done | Added `GET /api/mesh/workers` (concurrent `/v1/models` reachability probe skipping localhost-bound ports, ranked by GPU speed tier) and `POST /api/mesh/dispatch` (work-stealing concurrent fan-out across all `IDLE` GPUs), wired into **Compute Mesh** in locAIl Studio. Benchmarked **3.02× faster** wall time (`161.96 tok/s` aggregate across Mac M4 Max + RTX 4090 over Tailscale). |
| **Qwen XML Tool Parsing, Pool Routing & Windows CUDA RPC Retry (v0.14.3)** | Done | Added Qwen/Unsloth `<tool_call><function=...><parameter=...>` XML parser + `8192` token budget in `agent.rs`; prioritized active local/pooled `llama-server` (`:8080`) over external runtimes for `coder-fast`; added 5s TCP readiness retry in `post_pool_start` for Windows `ggml-rpc-server.exe` CUDA init. |
| **Agent Permission Modes, Native Tool Calling, Checkpoints & Live Traces (v0.14)** | Done | Toggle **`Sandbox & Review` / `Auto-Apply Verified` / `Direct Edit`** in Agent mode; native OpenAI `tools[]` function calling with JSON fallback and surgical **`edit_file`** (search/replace); automatic **file checkpoints & one-click Undo** (`/api/workspace/undo`); **live SSE streaming step traces** (`/api/agent/run-stream`); and **Tier 2 One-Click QLoRA Dispatcher** (`/api/learn/train-qlora`) generating ephemeral Zone 3 Unsloth QLoRA scripts from saved Golden Examples. |
| **MCP Client, Browser Tools & Streaming Reasoning Fix (v0.13)** | Done | Built-in **stdio JSON-RPC 2.0 MCP client** registry (`/api/mcp/servers`) with `mcp_call` tool, plus `open_browser` and `fetch_url` tools inside the Autonomous Agent loop; persistent DOM `<details>` streaming so Reasoning blocks stay open smoothly. |
| **Live Runtime Discovery & Hardware-Optimal Search (v0.12)** | Done | Auto-probes **Unsloth Studio (`:8888`)**, **LM Studio (`:1234`)**, **Ollama (`:11434`)**, **MLX/vLLM (`:8000`)**, and **Jan (`:1337`)**; scans **LM Studio / Unsloth** models read-only; detects **Apple Silicon MLX/Splash** and **CUDA Compute Capability** (`NVFP4` on SM 10+, `FP8` on SM 8.9+, `GGUF` universally) to rank Hugging Face search results and Chat models automatically. |
| **Tailscale + mDNS Discovery & Self-Eviction Guard (v0.11)** | Done | Zero-config `_locail._tcp.local.` mDNS + automatic **Tailscale (`100.x.y.z`) peer discovery**, manual peer persistence (`/api/peers/add`), remote loopback `llm_endpoint` rewriting, and **owned-PID NVML/macOS guards** so active local LLMs & Windows WDDM compositors never trigger false self-eviction. |
| **On-Demand Auto-Load, Streaming Sync & Failover (v0.11)** | Done | Cold-start `/v1/chat/completions` auto-loads a matching cached `.gguf` on the highest-ranked IDLE GPU (`X-Locail-AutoLoaded`), displays live **`tok/s`**, fails over across IDLE nodes, uses `.blake3-cache.json` + constant-RAM streaming blob transfers, and **auto-syncs Zone 1 folders** on remote GPU dispatch. |
| **Hybrid Local + Frontier Autonomous Agent (v0.11)** | Done | Zone 3 Autonomous Agent runs on local GPUs or installed CLIs (`claude`, `agy`) with optional frontier auto-escalation, `<think>` / `reasoning_content` + multi-JSON tool parsing, inline **diff previews**, and **Golden Example** saving. |
| **Learn, Coach & Tier 1 Local Distillation (v0.10)** | Done | Local-only opt-in session recording with one-click **Learn & Coach Me** (`/api/learn/analyze`): drafts reusable **`SKILL.md`** skills, gives prompting/productivity feedback, saves **Golden Examples**, automatically injects matching skills & examples into local GPU prompts (`X-Locail-Distilled`), and exports **ChatML JSONL** ready for Tier 2 Unsloth QLoRA training. |
| **Native OS Folder Picker & Modern Studio UI (v0.9.2)** | Done | One-click **`+ Choose Folder`** opens native Finder (macOS), FolderBrowserDialog (Windows), or zenity/kdialog (Linux); crisp SVG sidebar, toast notifications, and in-app Apply-to-File modal. |
| **Native macOS `locAIl.app` DMG & Singleton Controls (v0.8)** | Done | `locail-macos-arm64.dmg` ships a real draggable **`locAIl.app`** + `/Applications` shortcut (runs silently without a Terminal window, inherits Homebrew/CLI/Antigravity PATH), cross-platform singleton check, `locail stop`, and in-UI **Quit Daemon**. |
| **Local Autonomous Agent Loop & Visual Artifacts (v0.9)** | Done | Toggle **Autonomous Agent (Zone 3 Sandbox)** in Chat (`/api/agent/run`): local GPUs run a multi-step `list_files` → `read_file` → `write_file` → `run_command` → `finish` loop inside a delete-after-use sandbox, harvest newly generated **Playwright screenshots & Python/matplotlib plots** inline (`/api/artifacts/*`), and present verified **Proposed Edits** with one-click **Apply to Zone 1**. |
| **Zero-Setup Engine Auto-Installer** | Done | One-click **Auto-Install llama.cpp** right from the Model Hub banner — downloads the matching CUDA (`+ cudart`), Metal, or Linux `llama-server` & `ggml-rpc-server` release into Zone 2 (`~/.cache/locail/bin/`) with zero global PATH pollution. |
| **Built-in Vibe-Coding Edit / Apply Loop** | Done | Every code block in Chat has an **Apply to File** button (`/api/workspace/apply`) with optional **Zone 3 ephemeral pre-flight test verification** (only writes to Zone 1 if the sandbox test passes) + automatic Git Diff refresh. |
| **Modular Studio Desktop UI (`apps/studio-ui/`)** | Done | Built from scratch (100% MIT / Apache-2.0) with a left-rail desktop layout, smart readiness guard when no local LLM is running, persistent granted Zone 1 folders, clickable File Tree + Code Preview + Attach to Chat + Inline Git Diff. |
| **Hugging Face GGUF Search, Fit Badges & Live Downloader** | Done | Search HF Hub GGUF models with live **Hardware Fit Badges** (*Fits on node* vs *Needs Pool*), engine readiness banner, and streaming downloads into Zone 4 with real-time progress bar & MB/s (`/api/hf/*`). |
| **One-Click "Pool All Idle GPUs"** | Done | Auto-starts `ggml-rpc-server -c` (with tensor caching & TCP verification) on every IDLE peer (skipping BUSY gaming PCs) and launches `llama-server --rpc ...` in one click (`/api/pool/start`, `/api/pool/stop`), paired with Smart Single-vs-Pool fit badges. |
| **Symmetric Peer Daemon (`locail` / `locail up`)** | Done | Single ~10 MB Rust binary; double-clicking auto-creates config, starts the daemon, and opens `http://127.0.0.1:7777`. |
| **LAN Auto-Discovery (`mDNS`) & Dynamic GPU Telemetry** | Done | Zero-config `_locail._tcp.local.` discovery + direct **NVML FFI** (Windows/Linux), **AMD ROCm** (Linux), Apple Silicon unified memory (macOS), configurable `priority_weight`, and **Gaming Auto-Evict**. |
| **OpenAI-Compatible Router (`/v1`) & Subscription CLIs** | Done | Streaming `/v1/chat/completions` across IDLE local GPUs + official headless `claude -p` & `agy -p` adapters. |
| **Cross-OS Ephemeral Sandboxes, Remote GPU & Test Runner** | Done | Zone 3 sandboxes (`cmd /C` on Windows, `sh -c` on macOS/Linux), APFS CoW/reflink cloning, automatic delete-after-use, `locail run --remote`, `locail test` presets (`cli`, `web-playwright`, `desktop-gui`, `mobile-android`, `mobile-ios`), and `locail gc`. |
| **Trusted LAN Folder/Model Sync & Stdio MCP Server** | Done | Multi-peer BLAKE3 delta sync for `.locailignore`-filtered Zone 1 folders & Zone 4 models, inline Git diff viewer, and `locail mcp` / `locail install-mcp`. |
| **Cached CI & Automated GitHub Releases** | Done | GitHub Actions publishes `locail-macos-arm64.dmg`, `locail-windows-x86_64.exe`, and `locail-linux-x86_64` to GitHub Releases on `v*` tags. |

### Next Iteration Roadmap
- **Tier 2 One-Click QLoRA Distillation:** Dispatch an ephemeral Zone 3 `uv` Unsloth QLoRA job to an idle GPU from `examples.jsonl` and hot-load the resulting `.gguf` LoRA via `--lora`.
- **OS Login Service & Wake-on-LAN:** `locail service install` (`launchd` / Task Scheduler / `systemd`) and Wake-on-LAN / Sleep controls in Compute Mesh.
- **Native Tray Wrapper:** Optional system tray / menu-bar wrapper.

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
