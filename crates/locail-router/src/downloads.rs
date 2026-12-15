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
pub struct HfModelCandidate {
    pub repo_id: String,
    pub downloads: u64,
    pub likes: u64,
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

/// Searches Hugging Face Hub for GGUF repositories and fetches `.gguf` file sizes.
pub async fn search_hf_gguf(http: &reqwest::Client, query: &str) -> Result<Vec<HfModelCandidate>> {
    let q = if query.trim().is_empty() {
        "Qwen2.5-Coder GGUF"
    } else {
        query.trim()
    };
    let search_url = format!(
        "https://huggingface.co/api/models?search={}&filter=gguf&sort=downloads&direction=-1&limit=8",
        url_encode(q)
    );
    let list: Vec<Value> = http.get(&search_url).send().await?.error_for_status()?.json().await?;
    let mut candidates = Vec::new();

    for item in list.into_iter().take(6) {
        let Some(repo_id) = item.get("id").and_then(|v| v.as_str()) else {
            continue;
        };
        let downloads = item.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0);
        let likes = item.get("likes").and_then(|v| v.as_u64()).unwrap_or(0);

        let tree_url = format!("https://huggingface.co/api/models/{}/tree/main", repo_id);
        let mut gguf_files = Vec::new();
        if let Ok(resp) = http.get(&tree_url).send().await {
            if let Ok(files) = resp.json::<Vec<Value>>().await {
                for f in files {
                    let path = f.get("path").and_then(|v| v.as_str()).unwrap_or("");
                    if path.ends_with(".gguf") {
                        let size_bytes = f.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
                        let size_gb = ((size_bytes as f64) / 1_073_741_824.0 * 100.0).round() / 100.0;
                        gguf_files.push(HfGgufFile {
                            filename: path.to_string(),
                            size_bytes,
                            size_gb,
                        });
                    }
                }
            }
        }
        // Sort smallest -> largest and keep up to 8 quants for clean UI display
        gguf_files.sort_by_key(|f| f.size_bytes);
        gguf_files.truncate(8);

        if !gguf_files.is_empty() {
            candidates.push(HfModelCandidate {
                repo_id: repo_id.to_string(),
                downloads,
                likes,
                gguf_files,
            });
        }
    }

    Ok(candidates)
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
