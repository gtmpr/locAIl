use anyhow::{Context, Result};
use futures_util::StreamExt;
use globset::{Glob, GlobSet, GlobSetBuilder};
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::path::{Path, PathBuf};
use tokio::io::AsyncWriteExt;
use walkdir::WalkDir;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlobEntry {
    pub relative_path: String,
    pub blake3: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncManifest {
    pub root_name: String,
    pub files: Vec<BlobEntry>,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalModelEntry {
    pub name: String,
    pub path: String,
    pub size_bytes: u64,
    pub format: String, // "mlx" | "splash" | "nvfp4" | "fp8" | "gguf" | "safetensors"
    pub source: String, // "lmstudio" | "unsloth" | "hf-cache"
    pub runnable_via_llama: bool,
}

/// Discovers existing local models in LM Studio and Unsloth directories read-only
/// (never modified or deleted by locAIl GC).
pub fn discover_external_models() -> Vec<ExternalModelEntry> {
    let mut results = Vec::new();
    let mut seen_paths = std::collections::HashSet::new();

    if let Some(home) = dirs::home_dir() {
        let roots = [
            (home.join(".lmstudio/models"), "lmstudio"),
            (home.join(".cache/lm-studio/models"), "lmstudio"),
            (home.join(".unsloth"), "unsloth"),
        ];
        for (dir, source) in &roots {
            for entry in scan_external_models_in_dir(dir, source) {
                if seen_paths.insert(entry.path.clone()) {
                    results.push(entry);
                }
            }
        }
    }

    results.sort_by(|a, b| b.size_bytes.cmp(&a.size_bytes));
    results
}

/// Scans `root` read-only for `.gguf` weights and MLX/Splash/NVFP4/FP8 model directories.
pub fn scan_external_models_in_dir(root: &Path, source: &str) -> Vec<ExternalModelEntry> {
    if !root.is_dir() {
        return Vec::new();
    }
    let mut entries = Vec::new();
    let mut seen_dirs = std::collections::HashSet::new();
    const MIN_GGUF_BYTES: u64 = 50 * 1024 * 1024;

    for entry in WalkDir::new(root).max_depth(5).into_iter().flatten() {
        let p = entry.path();
        let path_str = p.to_string_lossy();
        if path_str.contains("/.staging/")
            || path_str.contains("\\.staging\\")
            || path_str.contains("/llama.cpp/")
            || path_str.contains("\\llama.cpp\\")
        {
            continue;
        }

        if p.is_file() {
            let Some(fname) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let lower = fname.to_lowercase();
            if lower.ends_with(".gguf")
                && !lower.contains("mmproj")
                && !lower.starts_with("ggml-vocab")
                && !lower.ends_with(".part")
            {
                let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
                if size_bytes >= MIN_GGUF_BYTES {
                    entries.push(ExternalModelEntry {
                        name: fname.to_string(),
                        path: p.display().to_string(),
                        size_bytes,
                        format: "gguf".to_string(),
                        source: source.to_string(),
                        runnable_via_llama: true,
                    });
                }
            } else if fname == "config.json" {
                if let Some(model_dir) = p.parent() {
                    if !seen_dirs.insert(model_dir.to_path_buf()) {
                        continue;
                    }
                    let mut total_bytes = 0u64;
                    let mut has_weights = false;
                    if let Ok(rd) = std::fs::read_dir(model_dir) {
                        for f in rd.flatten() {
                            let fp = f.path();
                            if fp.is_file() {
                                let sz = f.metadata().map(|m| m.len()).unwrap_or(0);
                                total_bytes += sz;
                                if let Some(ext) = fp.extension().and_then(|e| e.to_str()) {
                                    if matches!(ext, "safetensors" | "npz") {
                                        has_weights = true;
                                    }
                                }
                            }
                        }
                    }
                    if has_weights {
                        let dir_name = model_dir
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("model")
                            .to_string();
                        let display_name = model_dir
                            .parent()
                            .and_then(|par| par.file_name())
                            .and_then(|n| n.to_str())
                            .filter(|org| *org != "models" && !org.starts_with('.'))
                            .map(|org| format!("{}/{}", org, dir_name))
                            .unwrap_or_else(|| dir_name.clone());
                        let lower_name = display_name.to_lowercase();
                        let format = if lower_name.contains("splash") {
                            "splash"
                        } else if lower_name.contains("nvfp4") {
                            "nvfp4"
                        } else if lower_name.contains("fp8") {
                            "fp8"
                        } else if lower_name.contains("mlx") || cfg!(target_os = "macos") {
                            "mlx"
                        } else {
                            "safetensors"
                        };
                        entries.push(ExternalModelEntry {
                            name: display_name,
                            path: model_dir.display().to_string(),
                            size_bytes: total_bytes,
                            format: format.to_string(),
                            source: source.to_string(),
                            runnable_via_llama: false,
                        });
                    }
                }
            }
        }
    }

    entries
}

/// Computes streaming BLAKE3 hash of a file (handles 40GB GGUF weights with constant RAM).
pub fn hash_file_blake3(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)
        .with_context(|| format!("failed opening {} for hashing", path.display()))?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 1024 * 1024]; // 1 MiB streaming buffer
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().to_hex().to_string())
}

/// Builds a .locailignore filter so ONLY Zone 1 clean code/data syncs across trusted peers.
pub fn load_meshignore(root: &Path) -> GlobSet {
    let mut builder = GlobSetBuilder::new();
    let defaults = [
        ".git",
        ".git/**",
        "target",
        "target/**",
        "node_modules",
        "node_modules/**",
        ".venv",
        ".venv/**",
        "__pycache__",
        "__pycache__/**",
        "*.gguf",
        "*.safetensors",
        ".DS_Store",
    ];
    for pat in defaults {
        if let Ok(g) = Glob::new(pat) {
            builder.add(g);
        }
    }

    let ignore_file = root.join(".locailignore");
    if let Ok(raw) = std::fs::read_to_string(&ignore_file) {
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let normalized = trimmed.trim_end_matches('/');
            if let Ok(g) = Glob::new(normalized) {
                builder.add(g);
            }
            if let Ok(g) = Glob::new(&format!("{}/**", normalized)) {
                builder.add(g);
            }
        }
    }

    builder.build().unwrap_or_else(|_| GlobSet::empty())
}

/// Fast zero-hash workspace file listing (respecting `.locailignore`) for UI tree & `@file` autocomplete.
pub fn list_workspace_files(root: &Path, max_files: usize) -> Vec<(String, u64)> {
    let ignore = load_meshignore(root);
    let skip_dirs = [
        ".git",
        "target",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        "dist",
    ];
    let mut files = Vec::new();

    for entry in WalkDir::new(root)
        .into_iter()
        .filter_entry(|e| {
            let name = e.file_name().to_string_lossy();
            !(e.file_type().is_dir() && skip_dirs.contains(&name.as_ref()))
        })
        .flatten()
    {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Ok(rel) = path.strip_prefix(root) else {
            continue;
        };
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        if ignore.is_match(&rel_str) {
            continue;
        }
        let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
        files.push((rel_str, size_bytes));
    }

    files.sort_by(|a, b| a.0.cmp(&b.0));
    files.truncate(max_files);
    files
}

/// Builds a BLAKE3 manifest for a Zone 1 workspace folder (respecting .locailignore).
pub fn build_folder_manifest(root: &Path) -> Result<SyncManifest> {
    let ignore = load_meshignore(root);
    let mut files = Vec::new();
    let mut total_bytes = 0u64;

    for entry in WalkDir::new(root).into_iter().flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let rel = match path.strip_prefix(root) {
            Ok(r) => r,
            Err(_) => continue,
        };
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        if ignore.is_match(&rel_str) {
            continue;
        }
        let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
        let blake3 = hash_file_blake3(path)?;
        total_bytes += size_bytes;
        files.push(BlobEntry {
            relative_path: rel_str,
            blake3,
            size_bytes,
        });
    }

    files.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
    let root_name = root
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("workspace")
        .to_string();

    Ok(SyncManifest {
        root_name,
        files,
        total_bytes,
    })
}

/// Builds a BLAKE3 manifest of Zone 4 cached model weights for LAN peer-to-peer sync.
/// Uses `.blake3-cache.json` keyed by `(size_bytes, mtime_secs)` so repeated `/api/peers/models`
/// polls don't re-read gigabytes of GGUF files on every 3-second UI refresh.
pub fn build_models_manifest(models_dir: &Path) -> Result<SyncManifest> {
    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct CachedHash {
        size_bytes: u64,
        mtime_secs: u64,
        blake3: String,
    }

    let cache_path = models_dir.join(".blake3-cache.json");
    let mut cache: std::collections::HashMap<String, CachedHash> =
        std::fs::read_to_string(&cache_path)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default();
    let mut cache_dirty = false;

    let mut files = Vec::new();
    let mut total_bytes = 0u64;

    if models_dir.exists() {
        for entry in std::fs::read_dir(models_dir)?.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let name = match path.file_name().and_then(|n| n.to_str()) {
                Some(n) => n.to_string(),
                None => continue,
            };
            if name.starts_with('.') || name.ends_with(".part") {
                continue;
            }
            let meta = entry.metadata()?;
            let size_bytes = meta.len();
            let mtime_secs = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);

            let blake3 = match cache.get(&name) {
                Some(c) if c.size_bytes == size_bytes && c.mtime_secs == mtime_secs => {
                    c.blake3.clone()
                }
                _ => {
                    let h = hash_file_blake3(&path)?;
                    cache.insert(
                        name.clone(),
                        CachedHash {
                            size_bytes,
                            mtime_secs,
                            blake3: h.clone(),
                        },
                    );
                    cache_dirty = true;
                    h
                }
            };

            total_bytes += size_bytes;
            files.push(BlobEntry {
                relative_path: name,
                blake3,
                size_bytes,
            });
        }
    }

    if cache_dirty {
        if let Ok(raw) = serde_json::to_string_pretty(&cache) {
            let _ = std::fs::write(&cache_path, raw);
        }
    }

    files.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));

    Ok(SyncManifest {
        root_name: "models".to_string(),
        files,
        total_bytes,
    })
}

/// Streams a verified BLAKE3 blob from a trusted LAN peer into `dest_path` atomically.
pub async fn pull_blob_from_peer(
    peer_endpoint: &str,
    blob_path_kind: &str, // "models" or "folder"
    expected_blake3: &str,
    dest_path: &Path,
    mesh_token: &str,
) -> Result<u64> {
    let client = reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(std::time::Duration::from_secs(4))
        .build()?;
    pull_blob_from_peer_with_client(
        &client,
        peer_endpoint,
        blob_path_kind,
        expected_blake3,
        dest_path,
        mesh_token,
    )
    .await
}

pub async fn pull_blob_from_peer_with_client(
    client: &reqwest::Client,
    peer_endpoint: &str,
    blob_path_kind: &str,
    expected_blake3: &str,
    dest_path: &Path,
    mesh_token: &str,
) -> Result<u64> {
    if let Some(parent) = dest_path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }

    let url = format!(
        "{}/api/sync/blob/{}/{}",
        peer_endpoint.trim_end_matches('/'),
        blob_path_kind,
        expected_blake3
    );

    let resp = client
        .get(&url)
        .header("X-Locail-Token", mesh_token)
        .send()
        .await?
        .error_for_status()?;

    let tmp_dest = PathBuf::from(format!("{}.part", dest_path.display()));
    let mut out = tokio::fs::File::create(&tmp_dest).await?;
    let mut hasher = blake3::Hasher::new();
    let mut written = 0u64;
    let mut stream = resp.bytes_stream();

    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        hasher.update(&bytes);
        out.write_all(&bytes).await?;
        written += bytes.len() as u64;
    }
    out.flush().await?;
    drop(out);

    let actual_hash = hasher.finalize().to_hex().to_string();
    if actual_hash != expected_blake3 {
        let _ = tokio::fs::remove_file(&tmp_dest).await;
        anyhow::bail!(
            "BLAKE3 mismatch pulling {} (expected {}, got {})",
            dest_path.display(),
            expected_blake3,
            actual_hash
        );
    }

    tokio::fs::rename(&tmp_dest, dest_path).await?;
    Ok(written)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FolderSyncReport {
    pub folder_name: String,
    pub files_checked: usize,
    pub files_pulled: usize,
    pub files_skipped_up_to_date: usize,
    pub bytes_transferred: u64,
    pub peers_used: Vec<String>,
}

/// Delta-syncs a Zone 1 folder from one or more trusted LAN peers ("trusted LAN torrenting").
/// Only missing or hash-mismatched files are transferred; verified with streaming BLAKE3.
pub async fn sync_folder_from_peers(
    peers: &[String],
    folder_name: &str,
    dest_dir: &Path,
    mesh_token: &str,
) -> Result<FolderSyncReport> {
    if peers.is_empty() {
        anyhow::bail!("at least one trusted peer URL is required");
    }
    tokio::fs::create_dir_all(dest_dir).await?;

    // Fetch manifest from the first reachable peer
    let client = reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(std::time::Duration::from_secs(4))
        .build()?;
    let mut remote_manifest: Option<SyncManifest> = None;
    for peer in peers {
        let url = format!(
            "{}/api/sync/folder/{}/manifest",
            peer.trim_end_matches('/'),
            folder_name
        );
        if let Ok(resp) = client.get(&url).header("X-Locail-Token", mesh_token).send().await {
            if resp.status().is_success() {
                if let Ok(m) = resp.json::<SyncManifest>().await {
                    remote_manifest = Some(m);
                    break;
                }
            }
        }
    }
    let manifest = remote_manifest.context("could not fetch folder manifest from any peer")?;

    let mut files_pulled = 0usize;
    let mut files_skipped = 0usize;
    let mut bytes_transferred = 0u64;
    let mut peers_used = Vec::new();

    // Round-robin across trusted peers for multi-peer load distribution
    for (idx, entry) in manifest.files.iter().enumerate() {
        let target_path = dest_dir.join(&entry.relative_path);
        if target_path.exists() {
            if let Ok(existing_hash) = hash_file_blake3(&target_path) {
                if existing_hash == entry.blake3 {
                    files_skipped += 1;
                    continue;
                }
            }
        }

        let peer = &peers[idx % peers.len()];
        let kind = format!("folder/{}", folder_name);
        let written = pull_blob_from_peer_with_client(
            &client,
            peer,
            &kind,
            &entry.blake3,
            &target_path,
            mesh_token,
        )
        .await?;
        files_pulled += 1;
        bytes_transferred += written;
        if !peers_used.contains(peer) {
            peers_used.push(peer.clone());
        }
    }

    Ok(FolderSyncReport {
        folder_name: folder_name.to_string(),
        files_checked: manifest.files.len(),
        files_pulled,
        files_skipped_up_to_date: files_skipped,
        bytes_transferred,
        peers_used,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_respects_meshignore() {
        let tmp = std::env::temp_dir().join(format!("locail-sync-{}", std::process::id()));
        let _ = std::fs::create_dir_all(tmp.join("src"));
        let _ = std::fs::create_dir_all(tmp.join("node_modules/pkg"));
        std::fs::write(tmp.join("src/main.rs"), "fn main() {}").unwrap();
        std::fs::write(tmp.join("node_modules/pkg/index.js"), "junk").unwrap();

        let manifest = build_folder_manifest(&tmp).unwrap();
        assert_eq!(manifest.files.len(), 1);
        assert_eq!(manifest.files[0].relative_path, "src/main.rs");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn models_manifest_uses_blake3_cache_and_skips_part_files() {
        let tmp = std::env::temp_dir().join(format!("locail-models-cache-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        std::fs::write(tmp.join("tiny.gguf"), b"hello-gguf").unwrap();
        std::fs::write(tmp.join("incomplete.gguf.part"), b"partial").unwrap();

        let m1 = build_models_manifest(&tmp).unwrap();
        assert_eq!(m1.files.len(), 1);
        assert_eq!(m1.files[0].relative_path, "tiny.gguf");
        assert!(tmp.join(".blake3-cache.json").exists());

        let m2 = build_models_manifest(&tmp).unwrap();
        assert_eq!(m2.files[0].blake3, m1.files[0].blake3);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn scans_external_lmstudio_and_unsloth_models_skipping_vocabs_and_mmproj() {
        let tmp = std::env::temp_dir().join(format!("locail-ext-{}", std::process::id()));
        let splash_dir = tmp.join("Duckets/Qwen4-35B-A3B-Splash-4bit");
        let _ = std::fs::create_dir_all(&splash_dir);
        std::fs::write(splash_dir.join("config.json"), b"{}").unwrap();
        std::fs::write(splash_dir.join("model.safetensors"), b"weights").unwrap();

        let gguf_dir = tmp.join("org/model");
        let _ = std::fs::create_dir_all(&gguf_dir);
        std::fs::write(gguf_dir.join("mmproj-f16.gguf"), b"mmproj").unwrap();
        std::fs::write(gguf_dir.join("ggml-vocab-llama.gguf"), b"vocab").unwrap();

        let found = scan_external_models_in_dir(&tmp, "lmstudio");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].format, "splash");
        assert_eq!(found[0].name, "Duckets/Qwen4-35B-A3B-Splash-4bit");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
