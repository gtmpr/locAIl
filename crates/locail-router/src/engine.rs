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

    /// Resolves a binary (`llama-server` / `ggml-rpc-server`) from Zone 2 (`~/.cache/locail/bin/`)
    /// first, then falls back to system PATH and known local build paths.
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
        if let Ok(out) = std::process::Command::new(probe).arg(bin_name).output() {
            if out.status.success() {
                if let Some(line) = String::from_utf8_lossy(&out.stdout).lines().next() {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() {
                        return Some(trimmed.to_string());
                    }
                }
            }
        }

        // 3. Fallback to known local install locations (Homebrew, Unsloth llama.cpp)
        if let Some(home) = dirs::home_dir() {
            let candidates = [
                PathBuf::from("/opt/homebrew/bin").join(&exe_name),
                home.join(".unsloth/llama.cpp/build/bin").join(&exe_name),
                home.join(".unsloth/llama.cpp/build/bin/Release").join(&exe_name),
            ];
            for c in candidates {
                if c.is_file() {
                    return Some(c.display().to_string());
                }
            }
        }

        None
    }

    /// Resolves the RPC worker binary, checking `ggml-rpc-server` (modern llama.cpp) as well as legacy names.
    pub fn resolve_rpc_binary(&self, configured: &str) -> Option<String> {
        let mut candidates = Vec::new();
        for name in [configured, "ggml-rpc-server", "rpc-server", "llama-rpc-server"] {
            if !name.trim().is_empty() && !candidates.iter().any(|c| c == name) {
                candidates.push(name.to_string());
            }
        }
        for c in candidates {
            if let Some(found) = self.resolve_binary(&c) {
                return Some(found);
            }
        }
        None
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

    let releases: Vec<Value> = http
        .get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10")
        .header("User-Agent", "locAIl-engine-installer")
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;

    let ((asset_name, download_url), companion) = pick_release_assets(
        &releases,
        std::env::consts::OS,
        std::env::consts::ARCH,
        has_nvidia_gpu,
    )
    .context("No matching llama.cpp binary asset found in recent releases for this OS/arch")?;

    {
        let mut st = state.write().await;
        st.asset_name = Some(asset_name.clone());
    }
    info!("Downloading llama.cpp asset: {} ({})", asset_name, download_url);

    let archive_path = bin_dir.join(&asset_name);
    download_to_path(http, &download_url, &archive_path, Some(state)).await?;

    state.write().await.status = "extracting".to_string();
    extract_archive(&archive_path, bin_dir).await?;
    let _ = tokio::fs::remove_file(&archive_path).await;

    // On Windows CUDA builds, extract the companion cudart DLL zip directly into the directory
    // containing llama-server.exe so cudart64_12.dll / cublas64_12.dll sit right alongside it.
    if let Some((cudart_name, cudart_url)) = companion {
        info!("Downloading companion CUDA runtime: {} ({})", cudart_name, cudart_url);
        let cudart_path = bin_dir.join(&cudart_name);
        download_to_path(http, &cudart_url, &cudart_path, None).await?;
        let target_dir = find_llama_server_dir(bin_dir).unwrap_or_else(|| bin_dir.to_path_buf());
        extract_archive(&cudart_path, &target_dir).await?;
        let _ = tokio::fs::remove_file(&cudart_path).await;
    }

    let mut st = state.write().await;
    st.status = "installed".to_string();
    st.pct = 100.0;
    info!("Installed llama.cpp binaries into {}", bin_dir.display());
    Ok(())
}

async fn download_to_path(
    http: &reqwest::Client,
    url: &str,
    dest: &Path,
    state: Option<&Arc<RwLock<EngineInstallState>>>,
) -> Result<()> {
    let resp = http
        .get(url)
        .header("User-Agent", "locAIl-engine-installer")
        .send()
        .await?
        .error_for_status()?;
    let total = resp.content_length().unwrap_or(0);

    let mut file = tokio::fs::File::create(dest).await?;
    let mut stream = resp.bytes_stream();
    let mut downloaded = 0u64;

    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        file.write_all(&bytes).await?;
        downloaded += bytes.len() as u64;
        if total > 0 {
            if let Some(st_ref) = state {
                let pct = ((downloaded as f64 / total as f64) * 100.0 * 10.0).round() / 10.0;
                st_ref.write().await.pct = pct;
            }
        }
    }
    file.flush().await?;
    Ok(())
}

async fn extract_archive(archive_path: &Path, target_dir: &Path) -> Result<()> {
    tokio::fs::create_dir_all(target_dir).await?;
    let out = tokio::process::Command::new("tar")
        .arg("-xf")
        .arg(archive_path)
        .arg("-C")
        .arg(target_dir)
        .output()
        .await
        .context("failed running tar to extract llama.cpp archive")?;
    if !out.status.success() {
        anyhow::bail!(
            "tar extraction failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    Ok(())
}

fn find_llama_server_dir(bin_dir: &Path) -> Option<PathBuf> {
    for entry in WalkDir::new(bin_dir).max_depth(3).into_iter().flatten() {
        let p = entry.path();
        if p.is_file() {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if name == "llama-server.exe" || name == "llama-server" {
                    return p.parent().map(|d| d.to_path_buf());
                }
            }
        }
    }
    None
}

type AssetPair = (String, String);

pub fn pick_release_assets(
    releases: &[Value],
    os: &str,
    arch: &str,
    has_nvidia_gpu: bool,
) -> Option<(AssetPair, Option<AssetPair>)> {
    for rel in releases {
        let Some(assets) = rel.get("assets").and_then(|v| v.as_array()) else {
            continue;
        };
        if assets.is_empty() {
            continue;
        }
        if let Some(found) = pick_best_assets(assets, os, arch, has_nvidia_gpu) {
            return Some(found);
        }
    }
    None
}

fn pick_best_assets(
    assets: &[Value],
    os: &str,
    arch: &str,
    has_nvidia_gpu: bool,
) -> Option<(AssetPair, Option<AssetPair>)> {
    let patterns: Vec<&str> = match (os, arch) {
        ("macos", "aarch64") => vec!["bin-macos-arm64"],
        ("macos", "x86_64") => vec!["bin-macos-x64"],
        ("windows", "x86_64") => {
            if has_nvidia_gpu {
                vec![
                    "bin-win-cuda-12.4-x64",
                    "bin-win-cuda-12",
                    "bin-win-cuda-cu12",
                    "bin-win-vulkan-x64",
                    "bin-win-cpu-x64",
                ]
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
            if !name.starts_with("cudart-")
                && name.contains(pat)
                && (name.ends_with(".zip") || name.ends_with(".tar.gz"))
            {
                let mut companion = None;
                if os == "windows" && has_nvidia_gpu && pat.contains("win-cuda-12") {
                    for c_asset in assets {
                        let cname = c_asset.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let curl = c_asset
                            .get("browser_download_url")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        if cname.starts_with("cudart-")
                            && cname.contains("win-cuda-12")
                            && cname.contains("x64")
                            && cname.ends_with(".zip")
                        {
                            companion = Some((cname.to_string(), curl.to_string()));
                            break;
                        }
                    }
                }
                return Some(((name.to_string(), url.to_string()), companion));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn picks_b_release_skipping_empty_tag_and_pairs_win_cudart() {
        let releases = vec![
            json!({ "tag_name": "v1.2.0", "assets": [] }),
            json!({
                "tag_name": "b13533",
                "assets": [
                    { "name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example/cudart.zip" },
                    { "name": "llama-b13533-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example/win-cuda.zip" },
                    { "name": "llama-b13533-bin-macos-arm64.tar.gz", "browser_download_url": "https://example/mac.tar.gz" }
                ]
            }),
        ];

        let (win_main, win_cudart) = pick_release_assets(&releases, "windows", "x86_64", true).unwrap();
        assert_eq!(win_main.0, "llama-b13533-bin-win-cuda-12.4-x64.zip");
        assert_eq!(win_cudart.unwrap().0, "cudart-llama-bin-win-cuda-12.4-x64.zip");

        let (mac_main, mac_cudart) = pick_release_assets(&releases, "macos", "aarch64", false).unwrap();
        assert_eq!(mac_main.0, "llama-b13533-bin-macos-arm64.tar.gz");
        assert!(mac_cudart.is_none());
    }
}
