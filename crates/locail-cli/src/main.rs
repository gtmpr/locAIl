use locail_core::{MeshConfig, NodeInfo, StorageZones};
use locail_mcp::run_stdio_mcp;
use locail_router::downloads::DownloadManager;
use locail_router::engine::EngineManager;
use locail_router::learning::LearningStore;
use locail_router::mcp_client::McpRegistry;
use locail_router::supervisor::LlmSupervisor;
use locail_router::{
    build_router, load_persisted_folders, load_persisted_peers, spawn_busy_eviction_watcher,
    AppState,
};
use locail_sandbox::{
    gc_audit, gc_sweep, run_ephemeral, run_ephemeral_test, EphemeralRunRequest,
    EphemeralTestRequest, TestTarget,
};
use locail_sync::{build_folder_manifest, pull_blob_from_peer, sync_folder_from_peers};
use locail_telemetry::{sample_local_node, spawn_background_loops, PeerRegistry};
use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::sync::Arc;
use tracing::info;

#[derive(Parser)]
#[command(
    name = "locail",
    version,
    about = "Cross-platform, gaming-aware, zero-clutter P2P AI compute mesh & router"
)]
struct Cli {
    /// Optional explicit path to config TOML
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    /// Subcommand to run (defaults to starting the daemon and opening the dashboard when double-clicked)
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Write a starter locail.local.toml config file (gitignored)
    Init,
    /// Start the symmetric peer daemon, mDNS discovery, OpenAI router, and live dashboard
    Up {
        /// Do not automatically open the Studio UI in the default browser
        #[arg(long, default_value_t = false)]
        no_open: bool,
    },
    /// Cleanly stop a backgrounded locAIl daemon on this machine
    Stop,
    /// Show live local and discovered LAN compute nodes (IDLE / BUSY / OFFLINE)
    Status,
    /// Run a command inside an ephemeral Zone 3 sandbox (deleted automatically after exit)
    Run {
        /// Optional Zone 1 workspace folder to clone via APFS CoW / reflink
        #[arg(long)]
        workspace: Option<PathBuf>,
        /// Dispatch to best IDLE remote GPU peer (e.g., 4090) via the local daemon
        #[arg(long, default_value_t = false)]
        remote: bool,
        /// Keep sandbox after exit instead of deleting immediately
        #[arg(long, default_value_t = false)]
        keep: bool,
        /// Command and arguments to execute
        #[arg(last = true, required = true)]
        cmd: Vec<String>,
    },
    /// Run automated tests (cli, web-playwright, desktop-gui, mobile-android, mobile-ios) in an ephemeral sandbox
    Test {
        /// Test target preset
        #[arg(long, default_value = "cli")]
        target: String,
        /// Optional Zone 1 workspace folder to clone via APFS CoW / reflink
        #[arg(long)]
        workspace: Option<PathBuf>,
        /// Test command and arguments
        #[arg(last = true, required = true)]
        cmd: Vec<String>,
    },
    /// Audit or sweep Zone 3 sandboxes/traces and Zone 4 model caches (never touches Zone 1)
    Gc {
        /// Actually delete stale sandboxes/traces
        #[arg(long, default_value_t = false)]
        sweep: bool,
        /// Also enforce LRU cap on Zone 4 model weights
        #[arg(long, default_value_t = false)]
        models: bool,
    },
    /// Content-addressed BLAKE3 P2P sync for models and .locailignore-filtered folders
    Sync {
        #[command(subcommand)]
        action: SyncAction,
    },
    /// Start the stdio JSON-RPC 2.0 MCP server (for Claude Code, Antigravity, OpenCode, Goose)
    Mcp,
    /// Print or install the MCP server config for Claude Code, Antigravity, or OpenCode/Goose
    InstallMcp {
        /// Target client: print (default), claude, or agy
        #[arg(long, default_value = "print")]
        target: String,
    },
}

#[derive(Subcommand)]
enum SyncAction {
    /// Print BLAKE3 manifest for a Zone 1 folder (respecting .locailignore)
    Manifest { path: PathBuf },
    /// Pull a verified BLAKE3 model blob from a trusted LAN peer
    Pull {
        #[arg(long)]
        peer: String,
        #[arg(long)]
        hash: String,
        #[arg(long)]
        dest: PathBuf,
    },
    /// Delta-sync an allowed Zone 1 folder across one or more trusted LAN peers
    Folder {
        /// Trusted peer URLs (repeat --peer for multi-peer transfer)
        #[arg(long = "peer", required = true)]
        peers: Vec<String>,
        /// Folder name listed in peer's storage.allowed_folders
        #[arg(long)]
        name: String,
        /// Local destination directory
        #[arg(long)]
        dest: PathBuf,
    },
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let interactive_double_click = cli.command.is_none();

    if let Err(err) = run_cli(cli, interactive_double_click).await {
        eprintln!("\n[locAIl error] {:#}", err);
        if interactive_double_click {
            eprintln!("\nPress Enter to exit...");
            let mut buf = String::new();
            let _ = std::io::stdin().read_line(&mut buf);
        }
        std::process::exit(1);
    }
}

fn open_in_browser(url: &str) {
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(url).spawn();
    }
    #[cfg(target_os = "linux")]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
}

async fn run_cli(cli: Cli, auto_open_dashboard: bool) -> Result<()> {
    let config = MeshConfig::load_or_default(cli.config.as_deref())?;
    let zones = StorageZones::resolve();
    let command = cli.command.unwrap_or(Commands::Up { no_open: false });

    match command {
        Commands::Init => {
            let dest = PathBuf::from("locail.local.toml");
            if dest.exists() {
                println!("Config already exists at {}", dest.display());
            } else {
                let rendered = toml::to_string_pretty(&MeshConfig::default())?;
                std::fs::write(&dest, rendered)?;
                println!(
                    "Created {} (gitignored). Edit mesh_token & static_peers as needed.",
                    dest.display()
                );
            }
        }
        Commands::Stop => {
            let url = format!("http://127.0.0.1:{}/api/shutdown", config.listen_port());
            match reqwest::Client::new().post(&url).send().await {
                Ok(resp) if resp.status().is_success() => {
                    println!("Stopped locAIl daemon cleanly.");
                }
                _ => {
                    println!("No running locAIl daemon found on port {}.", config.listen_port());
                }
            }
        }
        Commands::Up { no_open } => {
            let dashboard_url = format!("http://127.0.0.1:{}", config.listen_port());
            // Singleton check: if locAIl is already running, just open Studio UI instead of failing to bind
            if let Ok(resp) = reqwest::get(format!("{}/health", dashboard_url)).await {
                if resp.status().is_success() {
                    println!("locAIl is already running at {}", dashboard_url);
                    if !no_open {
                        open_in_browser(&dashboard_url);
                    }
                    return Ok(());
                }
            }

            if auto_open_dashboard {
                let dest = PathBuf::from("locail.local.toml");
                if !dest.exists() {
                    if let Ok(rendered) = toml::to_string_pretty(&MeshConfig::default()) {
                        let _ = std::fs::write(&dest, rendered);
                    }
                }
            }

            tracing_subscriber::fmt()
                .with_env_filter(
                    tracing_subscriber::EnvFilter::try_from_default_env()
                        .unwrap_or_else(|_| "locail=info,mdns_sd=off,warn".into()),
                )
                .init();

            zones.ensure_dirs()?;
            let registry = PeerRegistry::new(&config);
            load_persisted_peers(&zones.cache_root, &registry).await;
            spawn_background_loops(registry.clone(), config.clone());

            let supervisor = LlmSupervisor::with_registry(zones.cache_root.clone(), registry.clone());
            spawn_busy_eviction_watcher(
                registry.clone(),
                supervisor.clone(),
                config.telemetry.auto_evict_llm_on_busy,
                config.telemetry.poll_interval_secs,
            );

            let persisted_folders =
                load_persisted_folders(&zones.cache_root, &config.storage.allowed_folders);
            let engine = EngineManager::new(&zones.cache_root);
            let learning = LearningStore::new(&zones.cache_root);
            let mcp_registry = McpRegistry::new(&zones.cache_root);
            let runtime_tokens = locail_router::load_runtime_tokens(&zones.cache_root);
            let state = AppState {
                config: Arc::new(config.clone()),
                registry,
                zones,
                supervisor,
                downloads: DownloadManager::new(),
                engine,
                learning,
                mcp_registry,
                allowed_folders: Arc::new(tokio::sync::RwLock::new(persisted_folders)),
                worker_ewma_tps: Arc::new(tokio::sync::RwLock::new(std::collections::HashMap::new())),
                runtime_tokens: Arc::new(tokio::sync::RwLock::new(runtime_tokens)),
                active_cancels: Arc::new(tokio::sync::RwLock::new(std::collections::HashMap::new())),
                http: reqwest::Client::builder()
                    .no_proxy()
                    .connect_timeout(std::time::Duration::from_secs(4))
                    .pool_idle_timeout(std::time::Duration::from_secs(60))
                    .build()
                    .unwrap_or_default(),
            };
            let app = build_router(state);
            let listener = tokio::net::TcpListener::bind(&config.node.listen_addr).await?;
            let dashboard_url = format!("http://127.0.0.1:{}", config.listen_port());
            info!(
                "locAIl v{} symmetric daemon listening on http://{} (dashboard: {})",
                env!("CARGO_PKG_VERSION"),
                config.node.listen_addr,
                dashboard_url
            );
            println!("locAIl Studio v{} is running!", env!("CARGO_PKG_VERSION"));
            println!("Open in browser: {}", dashboard_url);
            println!("Press Ctrl+C to stop.");

            if !no_open {
                let url_to_open = dashboard_url.clone();
                tokio::spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_millis(350)).await;
                    open_in_browser(&url_to_open);
                });
            }

            axum::serve(
                listener,
                app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
            )
            .await?;
        }
        Commands::Status => {
            let url = format!("http://127.0.0.1:{}/api/peers", config.listen_port());
            let nodes: Vec<NodeInfo> = match reqwest::get(&url).await {
                Ok(resp) if resp.status().is_success() => resp.json().await.unwrap_or_default(),
                _ => vec![sample_local_node("local", &config, false)],
            };
            println!(
                "{:<20} {:<10} {:<10} {:<32} {:<12}",
                "NODE", "STATUS", "OS", "PRIMARY GPU / MEMORY", "CLIs"
            );
            println!("{}", "-".repeat(88));
            for n in nodes {
                let gpu_str = n
                    .gpus
                    .first()
                    .map(|g| {
                        format!(
                            "{} ({:.1}/{:.1}GB free)",
                            g.name, g.free_vram_gb, g.total_vram_gb
                        )
                    })
                    .unwrap_or_else(|| format!("{:.1}/{:.1}GB RAM", n.free_ram_gb, n.total_ram_gb));
                println!(
                    "{:<20} {:<10} {:<10} {:<32} {:<12}",
                    n.name,
                    format!("{:?}", n.status).to_uppercase(),
                    n.os,
                    gpu_str,
                    n.cli_adapters.join(",")
                );
                if let Some(reason) = n.status_reason {
                    println!("  └─ {}", reason);
                }
            }
        }
        Commands::Run {
            workspace,
            remote,
            keep,
            cmd,
        } => {
            if remote {
                let url = format!("http://127.0.0.1:{}/api/dispatch/exec", config.listen_port());
                let payload = serde_json::json!({
                    "command": cmd,
                    "workspace": workspace,
                    "prefer_remote_gpu": true
                });
                let resp = reqwest::Client::new().post(&url).json(&payload).send().await?;
                let val: serde_json::Value = resp.json().await?;
                println!("{}", serde_json::to_string_pretty(&val)?);
                return Ok(());
            }
            let req = EphemeralRunRequest {
                workspace,
                command: cmd,
                shell_command: None,
                delete_after_use: !keep,
                timeout_secs: Some(300),
                sync_from_peer: None,
                sync_folder_name: None,
            };
            let res = run_ephemeral(&zones, &req).await?;
            print!("{}", res.stdout);
            eprint!("{}", res.stderr);
            eprintln!(
                "[locail] run={} exit={} duration={}ms cleaned_up={}",
                res.run_id, res.exit_code, res.duration_ms, res.cleaned_up
            );
            if res.exit_code != 0 {
                std::process::exit(res.exit_code);
            }
        }
        Commands::Test {
            target,
            workspace,
            cmd,
        } => {
            let parsed_target = match target.as_str() {
                "web-playwright" => TestTarget::WebPlaywright,
                "desktop-gui" => TestTarget::DesktopGui,
                "mobile-android" => TestTarget::MobileAndroid,
                "mobile-ios" => TestTarget::MobileIos,
                _ => TestTarget::Cli,
            };
            let req = EphemeralTestRequest {
                target: parsed_target,
                workspace,
                command: cmd,
                shell_command: None,
                timeout_secs: Some(600),
            };
            let res = run_ephemeral_test(&zones, &req).await?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            if !res.passed {
                std::process::exit(res.exit_code);
            }
        }
        Commands::Gc { sweep, models } => {
            if sweep {
                let report = gc_sweep(
                    &zones,
                    config.storage.failed_trace_ttl_hours,
                    models,
                    config.storage.max_model_cache_gb,
                )?;
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                let audit = gc_audit(&zones)?;
                println!("{}", serde_json::to_string_pretty(&audit)?);
            }
        }
        Commands::Sync { action } => match action {
            SyncAction::Manifest { path } => {
                let manifest = build_folder_manifest(&path)?;
                println!("{}", serde_json::to_string_pretty(&manifest)?);
            }
            SyncAction::Pull { peer, hash, dest } => {
                let bytes =
                    pull_blob_from_peer(&peer, "models", &hash, &dest, &config.node.mesh_token)
                        .await?;
                println!(
                    "Verified & pulled {} bytes (blake3={}) -> {}",
                    bytes,
                    hash,
                    dest.display()
                );
            }
            SyncAction::Folder { peers, name, dest } => {
                let report =
                    sync_folder_from_peers(&peers, &name, &dest, &config.node.mesh_token).await?;
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
        },
        Commands::Mcp => {
            run_stdio_mcp(config).await?;
        }
        Commands::InstallMcp { target } => {
            let exe = std::env::current_exe()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| "locail".to_string());
            let snippet = serde_json::json!({
                "mcpServers": {
                    "locail": {
                        "command": exe,
                        "args": ["mcp"]
                    }
                }
            });
            match target.as_str() {
                "claude" => {
                    println!("Run this command to register locAIl with Claude Code:");
                    println!("  claude mcp add locail -- \"{}\" mcp", exe);
                }
                "agy" => {
                    println!("Add this entry to ~/.gemini/antigravity/mcp_config.json:");
                    println!("{}", serde_json::to_string_pretty(&snippet)?);
                }
                _ => {
                    println!("MCP server config (Antigravity / OpenCode / Goose / Cursor):");
                    println!("{}", serde_json::to_string_pretty(&snippet)?);
                    println!("\nClaude Code CLI one-liner:");
                    println!("  claude mcp add locail -- \"{}\" mcp", exe);
                }
            }
        }
    }

    Ok(())
}
