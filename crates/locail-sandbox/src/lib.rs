use locail_core::StorageZones;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};
use tokio::process::Command;
use tracing::{info, warn};
use walkdir::WalkDir;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EphemeralRunRequest {
    pub workspace: Option<PathBuf>,
    #[serde(default)]
    pub command: Vec<String>,
    /// Optional raw shell string; executed via `cmd /C` on Windows and `sh -c` on macOS/Linux.
    #[serde(default)]
    pub shell_command: Option<String>,
    #[serde(default = "default_true")]
    pub delete_after_use: bool,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    #[serde(default)]
    pub sync_from_peer: Option<String>,
    #[serde(default)]
    pub sync_folder_name: Option<String>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EphemeralRunResult {
    pub run_id: String,
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub duration_ms: u128,
    pub cleaned_up: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GcAuditReport {
    pub sandboxes_bytes: u64,
    pub sandboxes_count: usize,
    pub traces_bytes: u64,
    pub traces_count: usize,
    pub models_bytes: u64,
    pub models_count: usize,
    pub total_reclaimable_bytes: u64,
    pub zone1_protected: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GcSweepReport {
    pub removed_sandboxes: usize,
    pub removed_traces: usize,
    pub evicted_models: Vec<String>,
    pub freed_bytes: u64,
}

/// Guard that guarantees Zone 3 ephemeral sandboxes are deleted on drop.
pub struct EphemeralSandbox {
    pub run_id: String,
    pub root: PathBuf,
    delete_on_drop: bool,
}

impl EphemeralSandbox {
    pub fn create(zones: &StorageZones, source_workspace: Option<&Path>, delete_on_drop: bool) -> Result<Self> {
        zones.ensure_dirs()?;
        let run_id = format!("run-{}", &uuid::Uuid::new_v4().to_string()[..8]);
        let root = zones.sandboxes_dir.join(&run_id);
        std::fs::create_dir_all(&root)?;

        if let Some(src) = source_workspace {
            if src.exists() {
                clone_workspace_cow(src, &root)?;
            }
        }

        Ok(Self {
            run_id,
            root,
            delete_on_drop,
        })
    }

    pub fn cleanup_now(&mut self) -> bool {
        self.delete_on_drop = false;
        if self.root.exists() {
            match std::fs::remove_dir_all(&self.root) {
                Ok(_) => true,
                Err(e) => {
                    warn!("failed cleaning up sandbox {}: {}", self.root.display(), e);
                    false
                }
            }
        } else {
            true
        }
    }
}

impl Drop for EphemeralSandbox {
    fn drop(&mut self) {
        if self.delete_on_drop && self.root.exists() {
            if let Err(e) = std::fs::remove_dir_all(&self.root) {
                warn!(
                    "Drop cleanup failed for ephemeral sandbox {}: {}",
                    self.root.display(),
                    e
                );
            }
        }
    }
}

/// Executes a command inside an isolated Zone 3 sandbox and deletes it immediately after use.
pub async fn run_ephemeral(
    zones: &StorageZones,
    req: &EphemeralRunRequest,
) -> Result<EphemeralRunResult> {
    let resolved_cmd: Vec<String> = if let Some(ref sh) = req.shell_command {
        if sh.trim().is_empty() {
            anyhow::bail!("shell_command cannot be empty");
        }
        #[cfg(target_os = "windows")]
        {
            vec!["cmd".to_string(), "/C".to_string(), sh.clone()]
        }
        #[cfg(not(target_os = "windows"))]
        {
            vec!["sh".to_string(), "-c".to_string(), sh.clone()]
        }
    } else {
        if req.command.is_empty() {
            anyhow::bail!("command cannot be empty");
        }
        req.command.clone()
    };

    let zones_clone = zones.clone();
    let ws_clone = req.workspace.clone();
    let del_after = req.delete_after_use;
    let mut sandbox = tokio::task::spawn_blocking(move || {
        EphemeralSandbox::create(&zones_clone, ws_clone.as_deref(), del_after)
    })
    .await
    .context("sandbox creation task panicked")??;
    let run_id = sandbox.run_id.clone();
    let start = Instant::now();

    let mut cmd = Command::new(&resolved_cmd[0]);
    if resolved_cmd.len() > 1 {
        cmd.args(&resolved_cmd[1..]);
    }
    cmd.current_dir(&sandbox.root);
    cmd.kill_on_drop(true);
    // Keep any temp files, caches, or uv venvs strictly inside this ephemeral sandbox
    let tmp_dir = sandbox.root.join(".locail-tmp");
    let _ = std::fs::create_dir_all(&tmp_dir);
    cmd.env("TMPDIR", &tmp_dir);
    cmd.env("UV_CACHE_DIR", tmp_dir.join("uv-cache"));
    cmd.env("PIP_CACHE_DIR", tmp_dir.join("pip-cache"));

    let timeout = Duration::from_secs(req.timeout_secs.unwrap_or(300));
    let output = tokio::time::timeout(timeout, cmd.output())
        .await
        .context("ephemeral sandbox command timed out")?
        .with_context(|| format!("failed spawning command {:?}", req.command))?;

    let duration_ms = start.elapsed().as_millis();
    let exit_code = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();

    let cleaned_up = if req.delete_after_use {
        sandbox.cleanup_now()
    } else {
        false
    };

    info!(
        "Ephemeral run {} finished (exit={}, {}ms, cleaned_up={})",
        run_id, exit_code, duration_ms, cleaned_up
    );

    Ok(EphemeralRunResult {
        run_id,
        exit_code,
        stdout,
        stderr,
        duration_ms,
        cleaned_up,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TestTarget {
    Cli,
    WebPlaywright,
    DesktopGui,
    MobileAndroid,
    MobileIos,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EphemeralTestRequest {
    pub target: TestTarget,
    pub workspace: Option<PathBuf>,
    #[serde(default)]
    pub command: Vec<String>,
    #[serde(default)]
    pub shell_command: Option<String>,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EphemeralTestResult {
    pub run_id: String,
    pub target: TestTarget,
    pub passed: bool,
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub duration_ms: u128,
    pub cleaned_up: bool,
    /// Only populated on failure; automatically pruned after `failed_trace_ttl_hours`.
    pub saved_trace_path: Option<PathBuf>,
}

/// Runs automated tests (Web/Playwright, Desktop GUI, Mobile, CLI) inside an ephemeral Zone 3
/// sandbox. Deletes everything immediately on pass; saves only a compact failure trace on fail.
pub async fn run_ephemeral_test(
    zones: &StorageZones,
    req: &EphemeralTestRequest,
) -> Result<EphemeralTestResult> {
    let run_req = EphemeralRunRequest {
        workspace: req.workspace.clone(),
        command: req.command.clone(),
        shell_command: req.shell_command.clone(),
        delete_after_use: true,
        timeout_secs: req.timeout_secs.or(Some(600)),
        sync_from_peer: None,
        sync_folder_name: None,
    };
    let res = run_ephemeral(zones, &run_req).await?;
    let passed = res.exit_code == 0;

    let saved_trace_path = if !passed {
        zones.ensure_dirs()?;
        let trace_file = zones.traces_dir.join(format!("{}-failure.log", res.run_id));
        let report = format!(
            "run_id={}\ntarget={:?}\nexit_code={}\nduration_ms={}\n--- STDOUT ---\n{}\n--- STDERR ---\n{}\n",
            res.run_id, req.target, res.exit_code, res.duration_ms, res.stdout, res.stderr
        );
        let _ = std::fs::write(&trace_file, report);
        Some(trace_file)
    } else {
        None
    };

    Ok(EphemeralTestResult {
        run_id: res.run_id,
        target: req.target.clone(),
        passed,
        exit_code: res.exit_code,
        stdout: res.stdout,
        stderr: res.stderr,
        duration_ms: res.duration_ms,
        cleaned_up: res.cleaned_up,
        saved_trace_path,
    })
}

/// Audits disk usage across Zone 3 (sandboxes & traces) and Zone 4 (models).
/// Zone 1 (user code & data) is NEVER scanned for deletion.
pub fn gc_audit(zones: &StorageZones) -> Result<GcAuditReport> {
    zones.ensure_dirs()?;
    let (sandboxes_bytes, sandboxes_count) = dir_stats(&zones.sandboxes_dir);
    let (mut traces_bytes, mut traces_count) = dir_stats(&zones.traces_dir);
    for aux in ["checkpoints", "artifacts"] {
        let (b, c) = dir_stats(&zones.cache_root.join(aux));
        traces_bytes += b;
        traces_count += c;
    }
    let (models_bytes, models_count) = models_dir_stats(&zones.models_dir);

    Ok(GcAuditReport {
        sandboxes_bytes,
        sandboxes_count,
        traces_bytes,
        traces_count,
        models_bytes,
        models_count,
        total_reclaimable_bytes: sandboxes_bytes + traces_bytes + models_bytes,
        zone1_protected: true,
    })
}

fn models_dir_stats(dir: &Path) -> (u64, usize) {
    let mut bytes = 0u64;
    let mut count = 0usize;
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                continue;
            }
            count += 1;
            bytes += path_size(&entry.path());
        }
    }
    (bytes, count)
}

/// Sweeps stale Zone 3 sandboxes/traces and optionally enforces LRU cap on Zone 4 model weights.
pub fn gc_sweep(
    zones: &StorageZones,
    trace_ttl_hours: u64,
    sweep_models: bool,
    max_model_cache_gb: f64,
) -> Result<GcSweepReport> {
    zones.ensure_dirs()?;
    let mut removed_sandboxes = 0;
    let mut removed_traces = 0;
    let mut evicted_models = Vec::new();
    let mut freed_bytes = 0u64;

    // 1. Wipe all leftover Zone 3 sandboxes
    if let Ok(entries) = std::fs::read_dir(&zones.sandboxes_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let sz = path_size(&path);
            let res = if path.is_dir() {
                std::fs::remove_dir_all(&path)
            } else {
                std::fs::remove_file(&path)
            };
            if res.is_ok() {
                removed_sandboxes += 1;
                freed_bytes += sz;
            }
        }
    }

    // 2. Prune Zone 3 traces, checkpoints, and harvested artifacts older than TTL (or all if ttl == 0)
    let ttl = Duration::from_secs(trace_ttl_hours * 3600);
    let now = SystemTime::now();
    for dir in [
        zones.traces_dir.clone(),
        zones.cache_root.join("checkpoints"),
        zones.cache_root.join("artifacts"),
    ] {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let expired = entry
                    .metadata()
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|mtime| now.duration_since(mtime).ok())
                    .map(|age| age >= ttl)
                    .unwrap_or(true);

                if expired {
                    let sz = path_size(&path);
                    let res = if path.is_dir() {
                        std::fs::remove_dir_all(&path)
                    } else {
                        std::fs::remove_file(&path)
                    };
                    if res.is_ok() {
                        removed_traces += 1;
                        freed_bytes += sz;
                    }
                }
            }
        }
    }

    // 3. Enforce LRU cap on Zone 4 model cache (including multi-file HF repo directories)
    if sweep_models {
        let cap_bytes = (max_model_cache_gb.max(0.0) * 1_073_741_824.0) as u64;
        let mut model_entries: Vec<(PathBuf, u64, SystemTime, bool)> = Vec::new();
        let mut total_model_bytes = 0u64;

        if let Ok(entries) = std::fs::read_dir(&zones.models_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let name = entry.file_name().to_string_lossy().to_string();
                if name.starts_with('.') {
                    continue;
                }
                let meta = match entry.metadata() {
                    Ok(m) => m,
                    Err(_) => continue,
                };
                let is_dir = meta.is_dir();
                let sz = if is_dir { path_size(&path) } else { meta.len() };
                let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                total_model_bytes += sz;
                model_entries.push((path, sz, mtime, is_dir));
            }
        }

        // Oldest accessed/modified first (LRU)
        model_entries.sort_by_key(|(_, _, mtime, _)| *mtime);
        for (path, sz, _, is_dir) in model_entries {
            if total_model_bytes <= cap_bytes {
                break;
            }
            let removed = if is_dir {
                std::fs::remove_dir_all(&path).is_ok()
            } else {
                std::fs::remove_file(&path).is_ok()
            };
            if removed {
                total_model_bytes = total_model_bytes.saturating_sub(sz);
                freed_bytes += sz;
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    evicted_models.push(name.to_string());
                }
            }
        }
    }

    Ok(GcSweepReport {
        removed_sandboxes,
        removed_traces,
        evicted_models,
        freed_bytes,
    })
}

/// Copies a Zone 1 workspace into a Zone 3 sandbox using APFS CoW (macOS), reflink (Linux), or filtered copy.
fn clone_workspace_cow(src: &Path, dst: &Path) -> Result<()> {
    let skip_names = [
        "target",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".cache",
        ".git",
    ];

    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if skip_names.contains(&name_str.as_ref()) {
            continue;
        }
        let from = entry.path();
        let to = dst.join(&name);

        #[cfg(target_os = "macos")]
        {
            let status = std::process::Command::new("cp")
                .args(["-c", "-R"])
                .arg(&from)
                .arg(&to)
                .status();
            if let Ok(s) = status {
                if s.success() {
                    continue;
                }
            }
        }

        #[cfg(target_os = "linux")]
        {
            let status = std::process::Command::new("cp")
                .args(["--reflink=auto", "-R"])
                .arg(&from)
                .arg(&to)
                .status();
            if let Ok(s) = status {
                if s.success() {
                    continue;
                }
            }
        }

        copy_recursive(&from, &to)?;
    }
    Ok(())
}

fn copy_recursive(src: &Path, dst: &Path) -> Result<()> {
    if src.is_dir() {
        std::fs::create_dir_all(dst)?;
        for entry in std::fs::read_dir(src)? {
            let entry = entry?;
            copy_recursive(&entry.path(), &dst.join(entry.file_name()))?;
        }
    } else if src.is_file() {
        std::fs::copy(src, dst)?;
    }
    Ok(())
}

fn dir_stats(dir: &Path) -> (u64, usize) {
    let mut bytes = 0u64;
    let mut count = 0usize;
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            count += 1;
            bytes += path_size(&entry.path());
        }
    }
    (bytes, count)
}

fn path_size(path: &Path) -> u64 {
    if path.is_file() {
        return std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    }
    WalkDir::new(path)
        .into_iter()
        .flatten()
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn ephemeral_sandbox_runs_and_deletes_after_use() {
        let tmp = std::env::temp_dir().join(format!("locail-test-{}", uuid::Uuid::new_v4()));
        let zones = StorageZones {
            cache_root: tmp.clone(),
            sandboxes_dir: tmp.join("runs"),
            traces_dir: tmp.join("traces"),
            models_dir: tmp.join("models"),
        };
        let req = EphemeralRunRequest {
            workspace: None,
            command: vec![],
            shell_command: Some("echo zero-clutter-ok".into()),
            delete_after_use: true,
            timeout_secs: Some(10),
            sync_from_peer: None,
            sync_folder_name: None,
        };
        let res = run_ephemeral(&zones, &req).await.unwrap();
        assert_eq!(res.exit_code, 0);
        assert!(res.stdout.contains("zero-clutter-ok"));
        assert!(res.cleaned_up);

        let audit = gc_audit(&zones).unwrap();
        assert_eq!(audit.sandboxes_count, 0);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn ephemeral_test_runner_prunes_on_pass_and_saves_trace_on_fail() {
        let tmp = std::env::temp_dir().join(format!("locail-test-runner-{}", uuid::Uuid::new_v4()));
        let zones = StorageZones {
            cache_root: tmp.clone(),
            sandboxes_dir: tmp.join("runs"),
            traces_dir: tmp.join("traces"),
            models_dir: tmp.join("models"),
        };

        let pass_res = run_ephemeral_test(
            &zones,
            &EphemeralTestRequest {
                target: TestTarget::Cli,
                workspace: None,
                command: vec![],
                shell_command: Some("echo ok".into()),
                timeout_secs: Some(10),
            },
        )
        .await
        .unwrap();
        assert!(pass_res.passed);
        assert!(pass_res.cleaned_up);
        assert!(pass_res.saved_trace_path.is_none());

        let fail_res = run_ephemeral_test(
            &zones,
            &EphemeralTestRequest {
                target: TestTarget::WebPlaywright,
                workspace: None,
                command: vec![],
                shell_command: Some("echo boom >&2 && exit 2".into()),
                timeout_secs: Some(10),
            },
        )
        .await
        .unwrap();
        assert!(!fail_res.passed);
        assert!(fail_res.cleaned_up);
        assert!(fail_res.saved_trace_path.as_ref().unwrap().exists());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn gc_sweeps_expired_checkpoints_and_multifile_model_repos() {
        let tmp = std::env::temp_dir().join(format!("locail-gc-ext-{}", uuid::Uuid::new_v4()));
        let zones = StorageZones {
            cache_root: tmp.clone(),
            sandboxes_dir: tmp.join("runs"),
            traces_dir: tmp.join("traces"),
            models_dir: tmp.join("models"),
        };
        zones.ensure_dirs().unwrap();
        let cp = tmp.join("checkpoints/cp-old");
        std::fs::create_dir_all(&cp).unwrap();
        std::fs::write(cp.join("f-0.bak"), b"old").unwrap();
        let repo = zones.models_dir.join("mlx-community--Qwen3-4bit");
        std::fs::create_dir_all(&repo).unwrap();
        std::fs::write(repo.join("model.safetensors"), vec![0u8; 4096]).unwrap();

        let audit = gc_audit(&zones).unwrap();
        assert_eq!(audit.models_count, 1);
        assert!(audit.traces_count >= 1);

        let swept = gc_sweep(&zones, 0, true, 0.0).unwrap();
        assert!(swept.removed_traces >= 1);
        assert_eq!(swept.evicted_models, vec!["mlx-community--Qwen3-4bit"]);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
