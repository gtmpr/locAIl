use anyhow::{Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokio::io::AsyncWriteExt;
use tokio::sync::RwLock;
use tracing::{info, warn};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareSearchProfile {
    pub node_name: String,
    pub os: String,
    pub arch: String,
    pub gpu_name: String,
    pub compute_capability: Option<String>,
    pub free_vram_gb: f64,
    pub total_vram_gb: f64,
    pub preferred_formats: Vec<String>,
    pub supports_nvfp4: bool,
    pub supports_fp8: bool,
    pub supports_mlx: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfModelCandidate {
    pub repo_id: String,
    pub downloads: u64,
    pub likes: u64,
    pub format: String, // "mlx" | "splash" | "nvfp4" | "fp8" | "gguf"
    pub hardware_match: String,
    pub hardware_score: i32,
    pub total_size_gb: f64,
    pub is_multi_file_repo: bool,
    pub gguf_files: Vec<HfGgufFile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfGgufFile {
    pub filename: String,
    pub size_bytes: u64,
    pub size_gb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadJob {
    pub id: String,
    pub repo_id: String,
    pub filename: String,
    pub status: String, // "downloading" | "completed" | "failed"
    pub bytes_downloaded: u64,
    pub total_bytes: u64,
    pub pct: f64,
    pub speed_mb_s: f64,
    pub dest_path: String,
    pub error: Option<String>,
}

#[derive(Clone, Default)]
pub struct DownloadManager {
    jobs: Arc<RwLock<HashMap<String, DownloadJob>>>,
}

impl DownloadManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn list(&self) -> Vec<DownloadJob> {
        self.jobs.read().await.values().cloned().collect()
    }

    /// Starts a background streaming download of a Hugging Face GGUF into Zone 4 (`models_dir`).
    pub async fn start_hf_download(
        &self,
        http: reqwest::Client,
        models_dir: PathBuf,
        repo_id: String,
        filename: String,
    ) -> Result<DownloadJob> {
        let safe_name = PathBuf::from(&filename)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .context("invalid filename")?;
        tokio::fs::create_dir_all(&models_dir).await?;
        let dest = models_dir.join(&safe_name);
        let id = format!("{}/{}", repo_id, safe_name);

        let initial = DownloadJob {
            id: id.clone(),
            repo_id: repo_id.clone(),
            filename: safe_name.clone(),
            status: "downloading".to_string(),
            bytes_downloaded: 0,
            total_bytes: 0,
            pct: 0.0,
            speed_mb_s: 0.0,
            dest_path: dest.display().to_string(),
            error: None,
        };
        self.jobs.write().await.insert(id.clone(), initial.clone());

        let jobs_ref = self.jobs.clone();
        let url = format!(
            "https://huggingface.co/{}/resolve/main/{}",
            repo_id, filename
        );

        tokio::spawn(async move {
            info!("Starting Hugging Face GGUF download: {} -> {}", url, dest.display());
            let result = stream_download(&http, &url, &dest, &id, &jobs_ref).await;
            if let Err(err) = result {
                warn!("Download {} failed: {}", id, err);
                if let Some(j) = jobs_ref.write().await.get_mut(&id) {
                    j.status = "failed".to_string();
                    j.error = Some(err.to_string());
                }
            }
        });

        Ok(initial)
    }

    /// Downloads a multi-file Hugging Face repository (MLX / Splash / NVFP4 / FP8) into Zone 4 `models/<org>--<repo>/`.
    pub async fn start_hf_repo_download(
        &self,
        http: reqwest::Client,
        models_dir: PathBuf,
        repo_id: String,
    ) -> Result<DownloadJob> {
        let folder_name = repo_id.replace('/', "--");
        let dest_dir = models_dir.join(&folder_name);
        tokio::fs::create_dir_all(&dest_dir).await?;
        let id = format!("repo:{}", repo_id);

        let initial = DownloadJob {
            id: id.clone(),
            repo_id: repo_id.clone(),
            filename: folder_name,
            status: "downloading".to_string(),
            bytes_downloaded: 0,
            total_bytes: 0,
            pct: 0.0,
            speed_mb_s: 0.0,
            dest_path: dest_dir.display().to_string(),
            error: None,
        };
        self.jobs.write().await.insert(id.clone(), initial.clone());

        let jobs_ref = self.jobs.clone();
        tokio::spawn(async move {
            info!("Starting multi-file HF repo download: {} -> {}", repo_id, dest_dir.display());
            let result = stream_repo_download(&http, &repo_id, &dest_dir, &id, &jobs_ref).await;
            if let Err(err) = result {
                warn!("Repo download {} failed: {}", repo_id, err);
                if let Some(j) = jobs_ref.write().await.get_mut(&id) {
                    j.status = "failed".to_string();
                    j.error = Some(err.to_string());
                }
            }
        });

        Ok(initial)
    }
}

async fn stream_repo_download(
    http: &reqwest::Client,
    repo_id: &str,
    dest_dir: &PathBuf,
    id: &str,
    jobs: &Arc<RwLock<HashMap<String, DownloadJob>>>,
) -> Result<()> {
    let tree_url = format!("https://huggingface.co/api/models/{}/tree/main", repo_id);
    let files: Vec<Value> = http
        .get(&tree_url)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;

    let mut target_files: Vec<(String, u64)> = Vec::new();
    for f in files {
        let path = f.get("path").and_then(|v| v.as_str()).unwrap_or("");
        let size = f.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
        let lower = path.to_lowercase();
        if path == "config.json"
            || lower.contains("tokenizer")
            || lower.ends_with(".safetensors")
            || lower.ends_with(".json")
            || lower.ends_with(".npz")
        {
            if !lower.ends_with(".gguf") {
                target_files.push((path.to_string(), size));
            }
        }
    }
    if target_files.is_empty() {
        anyhow::bail!("No model files found in {}", repo_id);
    }
    let total_bytes: u64 = target_files.iter().map(|(_, s)| *s).sum();
    if let Some(j) = jobs.write().await.get_mut(id) {
        j.total_bytes = total_bytes;
    }

    let mut downloaded_total = 0u64;
    let start = Instant::now();
    let mut last_update = Instant::now();
    for (rel_path, _) in target_files {
        let url = format!("https://huggingface.co/{}/resolve/main/{}", repo_id, rel_path);
        let file_dest = dest_dir.join(&rel_path);
        if let Some(parent) = file_dest.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let tmp_dest = PathBuf::from(format!("{}.part", file_dest.display()));
        let resp = http.get(&url).send().await?.error_for_status()?;
        let mut out = tokio::fs::File::create(&tmp_dest).await?;
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let bytes = chunk?;
            out.write_all(&bytes).await?;
            downloaded_total += bytes.len() as u64;
            if last_update.elapsed().as_millis() >= 250 {
                let secs = start.elapsed().as_secs_f64().max(0.001);
                let speed = (downloaded_total as f64 / 1_048_576.0) / secs;
                let pct = if total_bytes > 0 {
                    (downloaded_total as f64 / total_bytes as f64) * 100.0
                } else {
                    0.0
                };
                if let Some(j) = jobs.write().await.get_mut(id) {
                    j.bytes_downloaded = downloaded_total;
                    j.pct = (pct * 10.0).round() / 10.0;
                    j.speed_mb_s = (speed * 10.0).round() / 10.0;
                }
                last_update = Instant::now();
            }
        }
        out.flush().await?;
        drop(out);
        tokio::fs::rename(&tmp_dest, &file_dest).await?;
    }

    if let Some(j) = jobs.write().await.get_mut(id) {
        j.bytes_downloaded = downloaded_total;
        j.total_bytes = downloaded_total.max(total_bytes);
        j.pct = 100.0;
        j.status = "completed".to_string();
    }
    info!("Completed HF repo download: {}", dest_dir.display());
    Ok(())
}

async fn stream_download(
    http: &reqwest::Client,
    url: &str,
    dest: &PathBuf,
    id: &str,
    jobs: &Arc<RwLock<HashMap<String, DownloadJob>>>,
) -> Result<()> {
    let resp = http.get(url).send().await?.error_for_status()?;
    let total = resp.content_length().unwrap_or(0);

    if let Some(j) = jobs.write().await.get_mut(id) {
        j.total_bytes = total;
    }

    let tmp_dest = PathBuf::from(format!("{}.part", dest.display()));
    let mut file = tokio::fs::File::create(&tmp_dest).await?;
    let mut stream = resp.bytes_stream();
    let start = Instant::now();
    let mut downloaded = 0u64;
    let mut last_update = Instant::now();

    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        file.write_all(&bytes).await?;
        downloaded += bytes.len() as u64;

        if last_update.elapsed().as_millis() >= 250 {
            let secs = start.elapsed().as_secs_f64().max(0.001);
            let speed = (downloaded as f64 / 1_048_576.0) / secs;
            let pct = if total > 0 {
                (downloaded as f64 / total as f64) * 100.0
            } else {
                0.0
            };
            if let Some(j) = jobs.write().await.get_mut(id) {
                j.bytes_downloaded = downloaded;
                j.pct = (pct * 10.0).round() / 10.0;
                j.speed_mb_s = (speed * 10.0).round() / 10.0;
            }
            last_update = Instant::now();
        }
    }

    file.flush().await?;
    drop(file);
    tokio::fs::rename(&tmp_dest, dest).await?;

    if let Some(j) = jobs.write().await.get_mut(id) {
        j.bytes_downloaded = downloaded;
        j.total_bytes = downloaded.max(total);
        j.pct = 100.0;
        j.status = "completed".to_string();
    }
    info!("Completed GGUF download: {}", dest.display());
    Ok(())
}

/// Pure hardware-scoring function (zero hardcoded GPU names).
pub fn score_candidate_for_hardware(
    _repo_id: &str,
    format: &str,
    size_gb: f64,
    _downloads: u64,
    profile: &HardwareSearchProfile,
) -> (i32, String) {
    let fits_vram = size_gb > 0.0 && (size_gb * 1.15) <= profile.free_vram_gb;
    let fit_bonus = if fits_vram { 30 } else { 0 };

    if profile.supports_mlx {
        match format {
            "mlx" => (100 + fit_bonus, "Best for Apple Silicon (MLX)".to_string()),
            "splash" => (95 + fit_bonus, "Best for Apple Silicon (Splash)".to_string()),
            "gguf" => (40 + fit_bonus, "Universal GGUF (Metal)".to_string()),
            _ => (15 + fit_bonus, format.to_uppercase()),
        }
    } else if profile.supports_nvfp4 {
        match format {
            "nvfp4" => (110 + fit_bonus, "Hardware NVFP4 (SM 10+)".to_string()),
            "fp8" => (80 + fit_bonus, "FP8 Tensor Core".to_string()),
            "gguf" => (55 + fit_bonus, "Universal GGUF (CUDA)".to_string()),
            _ => (20 + fit_bonus, format.to_uppercase()),
        }
    } else if profile.supports_fp8 {
        match format {
            "fp8" => (90 + fit_bonus, "FP8 Tensor Core (SM 8.9+)".to_string()),
            "gguf" => (85 + fit_bonus, "Optimal CUDA GGUF".to_string()),
            _ => (20 + fit_bonus, format.to_uppercase()),
        }
    } else {
        match format {
            "gguf" => (80 + fit_bonus, "Universal GGUF".to_string()),
            _ => (25 + fit_bonus, format.to_uppercase()),
        }
    }
}

fn detect_repo_format(repo_id: &str, has_gguf: bool) -> String {
    let lower = repo_id.to_lowercase();
    if lower.contains("splash") {
        "splash".to_string()
    } else if lower.contains("nvfp4") {
        "nvfp4".to_string()
    } else if lower.contains("mlx") {
        "mlx".to_string()
    } else if lower.contains("fp8") && !has_gguf {
        "fp8".to_string()
    } else if has_gguf || lower.contains("gguf") {
        "gguf".to_string()
    } else {
        "safetensors".to_string()
    }
}

/// Hardware-aware Hugging Face search: prioritizes MLX & Splash on Apple Silicon,
/// NVFP4 on SM 10+ CUDA, FP8/GGUF on SM 8.9+, and GGUF universally.
pub async fn search_hf_hardware_aware(
    http: &reqwest::Client,
    query: &str,
    profile: &HardwareSearchProfile,
    format_override: &str,
) -> Result<Vec<HfModelCandidate>> {
    let q = if query.trim().is_empty() {
        "Qwen3"
    } else {
        query.trim()
    };

    let mut search_urls: Vec<(String, &'static str)> = Vec::new();
    match format_override.to_lowercase().as_str() {
        "mlx" => search_urls.push((
            format!("https://huggingface.co/api/models?search={}&sort=downloads&direction=-1&limit=8", url_encode(&format!("{} mlx", q))),
            "mlx",
        )),
        "splash" => search_urls.push((
            format!("https://huggingface.co/api/models?search={}&sort=downloads&direction=-1&limit=8", url_encode(&format!("{} splash", q))),
            "splash",
        )),
        "nvfp4" => search_urls.push((
            format!("https://huggingface.co/api/models?search={}&sort=downloads&direction=-1&limit=8", url_encode(&format!("{} NVFP4", q))),
            "nvfp4",
        )),
        "fp8" => search_urls.push((
            format!("https://huggingface.co/api/models?search={}&sort=downloads&direction=-1&limit=8", url_encode(&format!("{} FP8", q))),
            "fp8",
        )),
        "gguf" => search_urls.push((
            format!("https://huggingface.co/api/models?search={}&filter=gguf&sort=downloads&direction=-1&limit=8", url_encode(q)),
            "gguf",
        )),
        _ => {
            if profile.supports_mlx {
                search_urls.push((
                    format!("https://huggingface.co/api/models?search={}&sort=downloads&direction=-1&limit=6", url_encode(&format!("{} mlx", q))),
                    "mlx",
                ));
                search_urls.push((
                    format!("https://huggingface.co/api/models?search={}&sort=downloads&direction=-1&limit=5", url_encode(&format!("{} splash", q))),
                    "splash",
                ));
                search_urls.push((
                    format!("https://huggingface.co/api/models?search={}&filter=gguf&sort=downloads&direction=-1&limit=5", url_encode(q)),
                    "gguf",
                ));
            } else if profile.supports_nvfp4 {
                search_urls.push((
                    format!("https://huggingface.co/api/models?search={}&sort=downloads&direction=-1&limit=6", url_encode(&format!("{} NVFP4", q))),
                    "nvfp4",
                ));
                search_urls.push((
                    format!("https://huggingface.co/api/models?search={}&sort=downloads&direction=-1&limit=5", url_encode(&format!("{} FP8", q))),
                    "fp8",
                ));
                search_urls.push((
                    format!("https://huggingface.co/api/models?search={}&filter=gguf&sort=downloads&direction=-1&limit=5", url_encode(q)),
                    "gguf",
                ));
            } else if profile.supports_fp8 {
                search_urls.push((
                    format!("https://huggingface.co/api/models?search={}&sort=downloads&direction=-1&limit=5", url_encode(&format!("{} FP8", q))),
                    "fp8",
                ));
                search_urls.push((
                    format!("https://huggingface.co/api/models?search={}&filter=gguf&sort=downloads&direction=-1&limit=6", url_encode(q)),
                    "gguf",
                ));
            } else {
                search_urls.push((
                    format!("https://huggingface.co/api/models?search={}&filter=gguf&sort=downloads&direction=-1&limit=8", url_encode(q)),
                    "gguf",
                ));
            }
        }
    }

    let search_futs = search_urls.into_iter().map(|(url, hint_fmt)| {
        let c = http.clone();
        async move {
            let list = match c.get(&url).send().await {
                Ok(resp) => resp.json::<Vec<Value>>().await.unwrap_or_default(),
                Err(_) => Vec::new(),
            };
            (list, hint_fmt)
        }
    });

    let mut seen_repos = std::collections::HashSet::new();
    let mut raw_items: Vec<(String, u64, u64, &'static str)> = Vec::new();
    for (list, hint_fmt) in futures_util::future::join_all(search_futs).await {
        for item in list.into_iter().take(5) {
            let Some(repo_id) = item.get("id").and_then(|v| v.as_str()) else {
                continue;
            };
            if seen_repos.insert(repo_id.to_string()) {
                let downloads = item.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0);
                let likes = item.get("likes").and_then(|v| v.as_u64()).unwrap_or(0);
                raw_items.push((repo_id.to_string(), downloads, likes, hint_fmt));
            }
        }
    }

    let tree_futs = raw_items
        .into_iter()
        .take(12)
        .map(|(repo_id, downloads, likes, hint_fmt)| {
            let c = http.clone();
            async move {
                let tree_url = format!("https://huggingface.co/api/models/{}/tree/main", repo_id);
                let mut gguf_files = Vec::new();
                let mut safetensors_bytes = 0u64;
                if let Ok(resp) = c.get(&tree_url).send().await {
                    if let Ok(files) = resp.json::<Vec<Value>>().await {
                        for f in files {
                            let path = f.get("path").and_then(|v| v.as_str()).unwrap_or("");
                            let size_bytes = f.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
                            if path.ends_with(".gguf") {
                                let size_gb =
                                    ((size_bytes as f64) / 1_073_741_824.0 * 100.0).round() / 100.0;
                                gguf_files.push(HfGgufFile {
                                    filename: path.to_string(),
                                    size_bytes,
                                    size_gb,
                                });
                            } else if path.ends_with(".safetensors") || path.ends_with(".npz") {
                                safetensors_bytes += size_bytes;
                            }
                        }
                    }
                }
                (repo_id, downloads, likes, hint_fmt, gguf_files, safetensors_bytes)
            }
        });

    let mut candidates = Vec::new();
    for (repo_id, downloads, likes, hint_fmt, mut gguf_files, safetensors_bytes) in
        futures_util::future::join_all(tree_futs).await
    {
        gguf_files.sort_by_key(|f| f.size_bytes);
        gguf_files.truncate(6);

        let has_gguf = !gguf_files.is_empty();
        if !has_gguf && safetensors_bytes == 0 {
            continue;
        }

        let detected_fmt = detect_repo_format(&repo_id, has_gguf);
        let format = if detected_fmt == "safetensors" {
            hint_fmt.to_string()
        } else {
            detected_fmt
        };

        let total_size_gb = if has_gguf {
            gguf_files.first().map(|f| f.size_gb).unwrap_or(0.0)
        } else {
            ((safetensors_bytes as f64) / 1_073_741_824.0 * 100.0).round() / 100.0
        };
        let (hardware_score, hardware_match) =
            score_candidate_for_hardware(&repo_id, &format, total_size_gb, downloads, profile);

        candidates.push(HfModelCandidate {
            repo_id,
            downloads,
            likes,
            format,
            hardware_match,
            hardware_score,
            total_size_gb,
            is_multi_file_repo: !has_gguf && safetensors_bytes > 0,
            gguf_files,
        });
    }

    candidates.sort_by(|a, b| {
        b.hardware_score
            .cmp(&a.hardware_score)
            .then_with(|| b.downloads.cmp(&a.downloads))
    });

    Ok(candidates)
}

/// Legacy wrapper kept for compatibility.
pub async fn search_hf_gguf(http: &reqwest::Client, query: &str) -> Result<Vec<HfModelCandidate>> {
    let default_profile = HardwareSearchProfile {
        node_name: "local".into(),
        os: std::env::consts::OS.into(),
        arch: std::env::consts::ARCH.into(),
        gpu_name: "Generic".into(),
        compute_capability: None,
        free_vram_gb: 24.0,
        total_vram_gb: 24.0,
        preferred_formats: vec!["gguf".into()],
        supports_nvfp4: false,
        supports_fp8: false,
        supports_mlx: false,
    };
    search_hf_hardware_aware(http, query, &default_profile, "gguf").await
}

fn url_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_mlx_splash_first_on_mac_and_nvfp4_first_on_blackwell() {
        let mac = HardwareSearchProfile {
            node_name: "GP-MBP-3".into(),
            os: "macos".into(),
            arch: "aarch64".into(),
            gpu_name: "Apple M4 Max".into(),
            compute_capability: Some("apple-metal".into()),
            free_vram_gb: 32.0,
            total_vram_gb: 36.0,
            preferred_formats: vec!["mlx".into(), "splash".into(), "gguf".into()],
            supports_nvfp4: false,
            supports_fp8: false,
            supports_mlx: true,
        };
        let (mlx_s, _) = score_candidate_for_hardware("mlx-community/Qwen3-8B-4bit", "mlx", 4.5, 1000, &mac);
        let (splash_s, _) = score_candidate_for_hardware("Duckets/Qwen4-Splash", "splash", 18.0, 500, &mac);
        let (gguf_s, _) = score_candidate_for_hardware("Qwen/Qwen3-8B-GGUF", "gguf", 5.0, 5000, &mac);
        assert!(mlx_s > splash_s && splash_s > gguf_s);

        let blackwell = HardwareSearchProfile {
            node_name: "win-gpu".into(),
            os: "windows".into(),
            arch: "x86_64".into(),
            gpu_name: "Discrete CUDA GPU".into(),
            compute_capability: Some("12.0".into()),
            free_vram_gb: 30.0,
            total_vram_gb: 32.0,
            preferred_formats: vec!["nvfp4".into(), "fp8".into(), "gguf".into()],
            supports_nvfp4: true,
            supports_fp8: true,
            supports_mlx: false,
        };
        let (nvfp4_s, _) = score_candidate_for_hardware("nvidia/Qwen3-NVFP4", "nvfp4", 16.0, 1000, &blackwell);
        let (fp8_s, _) = score_candidate_for_hardware("Qwen/Qwen3-FP8", "fp8", 24.0, 2000, &blackwell);
        let (bw_gguf_s, _) = score_candidate_for_hardware("Qwen/Qwen3-GGUF", "gguf", 18.0, 9000, &blackwell);
        assert!(nvfp4_s > fp8_s && fp8_s > bw_gguf_s);
    }
}
