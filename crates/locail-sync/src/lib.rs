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
pub fn build_models_manifest(models_dir: &Path) -> Result<SyncManifest> {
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
            let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
            let blake3 = hash_file_blake3(&path)?;
            total_bytes += size_bytes;
            files.push(BlobEntry {
                relative_path: name,
                blake3,
                size_bytes,
            });
        }
    }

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
    if let Some(parent) = dest_path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }

    let url = format!(
        "{}/api/sync/blob/{}/{}",
        peer_endpoint.trim_end_matches('/'),
        blob_path_kind,
        expected_blake3
    );

    let client = reqwest::Client::new();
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
}
