use anyhow::{Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::AsyncWriteExt;
use tokio::sync::RwLock;
use tracing::{info, warn};
use walkdir::WalkDir;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EngineInstallState {
    pub status: String, // "idle" | "downloading" | "extracting" | "installed" | "failed"
    pub asset_name: Option<String>,
    pub pct: f64,
    pub error: Option<String>,
}

#[derive(Clone)]
pub struct EngineManager {
    pub bin_dir: PathBuf,
    state: Arc<RwLock<EngineInstallState>>,
}

impl EngineManager {
    pub fn new(cache_root: &Path) -> Self {
        Self {
            bin_dir: cache_root.join("bin"),
            state: Arc::new(RwLock::new(EngineInstallState {
                status: "idle".to_string(),
                ..Default::default()
            })),
        }
    }

    pub async fn install_state(&self) -> EngineInstallState {
        self.state.read().await.clone()
    }

    /// Resolves a binary (`llama-server` / `rpc-server`) from Zone 2 (`~/.cache/locail/bin/`)
    /// first, then falls back to system PATH.
    pub fn resolve_binary(&self, bin_name: &str) -> Option<String> {
        let exe_name = if cfg!(target_os = "windows") && !bin_name.ends_with(".exe") {
            format!("{}.exe", bin_name)
        } else {
            bin_name.to_string()
        };

        // 1. Check managed Zone 2 bin directory (including nested extracted folders)
        if self.bin_dir.exists() {
            for entry in WalkDir::new(&self.bin_dir).max_depth(3).into_iter().flatten() {
                let p = entry.path();
                if p.is_file() {
                    if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                        if name == exe_name || name == bin_name {
                            return Some(p.display().to_string());
                        }
                    }
                }
            }
        }

        // 2. Fallback to PATH
        let probe = if cfg!(target_os = "windows") {
            "where"
        } else {
            "which"
        };
        let ok = std::process::Command::new(probe)
            .arg(bin_name)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if ok {
            Some(bin_name.to_string())
        } else {
            None
        }
    }

    /// Auto-downloads the matching official `llama.cpp` release binary into Zone 2 (`~/.cache/locail/bin/`).
    pub async fn start_auto_install(
        &self,
        http: reqwest::Client,
        has_nvidia_gpu: bool,
    ) -> Result<EngineInstallState> {
        {
            let mut st = self.state.write().await;
            if st.status == "downloading" || st.status == "extracting" {
                return Ok(st.clone());
            }
            st.status = "downloading".to_string();
            st.pct = 0.0;
            st.error = None;
        }

        let bin_dir = self.bin_dir.clone();
        let state_ref = self.state.clone();

        tokio::spawn(async move {
            if let Err(err) = run_install(&http, &bin_dir, has_nvidia_gpu, &state_ref).await {
                warn!("llama.cpp auto-install failed: {}", err);
                let mut st = state_ref.write().await;
                st.status = "failed".to_string();
                st.error = Some(err.to_string());
            }
        });

        Ok(self.install_state().await)
    }
}

async fn run_install(
    http: &reqwest::Client,
    bin_dir: &Path,
    has_nvidia_gpu: bool,
    state: &Arc<RwLock<EngineInstallState>>,
) -> Result<()> {
    tokio::fs::create_dir_all(bin_dir).await?;

    let release: Value = http
        .get("https://api.github.com/repos/ggml-org/llama.cpp/releases/latest")
        .header("User-Agent", "locAIl-engine-installer")
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;

    let assets = release
        .get("assets")
        .and_then(|v| v.as_array())
        .context("GitHub release had no assets")?;

    let (asset_name, download_url) = pick_best_asset(assets, has_nvidia_gpu)
        .context("No matching llama.cpp binary asset found for this OS/arch")?;

    {
        let mut st = state.write().await;
        st.asset_name = Some(asset_name.clone());
    }
    info!("Downloading llama.cpp asset: {} ({})", asset_name, download_url);

    let resp = http
        .get(&download_url)
        .header("User-Agent", "locAIl-engine-installer")
        .send()
        .await?
        .error_for_status()?;
    let total = resp.content_length().unwrap_or(0);

    let archive_path = bin_dir.join(&asset_name);
    let mut file = tokio::fs::File::create(&archive_path).await?;
    let mut stream = resp.bytes_stream();
    let mut downloaded = 0u64;

    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        file.write_all(&bytes).await?;
        downloaded += bytes.len() as u64;
        if total > 0 {
            let pct = ((downloaded as f64 / total as f64) * 100.0 * 10.0).round() / 10.0;
            state.write().await.pct = pct;
        }
    }
    file.flush().await?;
    drop(file);

    state.write().await.status = "extracting".to_string();

    // Use native `tar -xf` (built into macOS, Linux, and Windows 10/11 — handles both .tar.gz and .zip)
    let out = tokio::process::Command::new("tar")
        .arg("-xf")
        .arg(&archive_path)
        .arg("-C")
        .arg(bin_dir)
        .output()
        .await
        .context("failed running tar to extract llama.cpp archive")?;

    let _ = tokio::fs::remove_file(&archive_path).await;

    if !out.status.success() {
        anyhow::bail!(
            "tar extraction failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let mut st = state.write().await;
    st.status = "installed".to_string();
    st.pct = 100.0;
    info!("Installed llama.cpp binaries into {}", bin_dir.display());
    Ok(())
}

fn pick_best_asset(assets: &[Value], has_nvidia_gpu: bool) -> Option<(String, String)> {
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;

    let patterns: Vec<&str> = match (os, arch) {
        ("macos", "aarch64") => vec!["bin-macos-arm64"],
        ("macos", "x86_64") => vec!["bin-macos-x64"],
        ("windows", "x86_64") => {
            if has_nvidia_gpu {
                vec!["bin-win-cuda-12", "bin-win-cuda-cu12", "bin-win-vulkan-x64", "bin-win-cpu-x64"]
            } else {
                vec!["bin-win-vulkan-x64", "bin-win-cpu-x64"]
            }
        }
        ("linux", "x86_64") => vec!["bin-ubuntu-x64", "bin-linux-x64"],
        _ => vec![],
    };

    for pat in patterns {
        for asset in assets {
            let name = asset.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let url = asset
                .get("browser_download_url")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if name.contains(pat) && (name.ends_with(".zip") || name.ends_with(".tar.gz")) {
                return Some((name.to_string(), url.to_string()));
            }
        }
    }
    None
}
