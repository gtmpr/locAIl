use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionTurn {
    pub id: String,
    pub timestamp: DateTime<Utc>,
    pub backend: String,
    pub mode: String, // "chat" | "agent"
    pub workspace: Option<String>,
    pub prompt: String,
    pub response: String,
    #[serde(default)]
    pub verified: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedSkill {
    pub slug: String,
    pub name: String,
    pub description: String,
    pub triggers: Vec<String>,
    pub body: String,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenExample {
    pub id: String,
    pub title: String,
    pub tags: Vec<String>,
    pub prompt: String,
    pub response: String,
    pub source_backend: String,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearningStats {
    pub session_turns: usize,
    pub skills_count: usize,
    pub golden_examples_count: usize,
    pub qlora_recommended_min: usize,
    pub local_turns: usize,
    pub frontier_turns: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoachAnalysis {
    pub summary: String,
    pub productivity_feedback: Vec<String>,
    pub proposed_skills: Vec<ProposedSkill>,
    pub proposed_examples: Vec<ProposedExample>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProposedSkill {
    pub name: String,
    pub description: String,
    pub triggers: Vec<String>,
    pub body: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProposedExample {
    pub title: String,
    pub tags: Vec<String>,
    pub prompt: String,
    pub response: String,
    pub source_backend: String,
}

#[derive(Clone)]
pub struct LearningStore {
    pub root: PathBuf,
    pub sessions_file: PathBuf,
    pub examples_file: PathBuf,
    pub skills_dir: PathBuf,
}

impl LearningStore {
    pub fn new(cache_root: &Path) -> Self {
        let root = cache_root.join("learning");
        Self {
            sessions_file: root.join("sessions.jsonl"),
            examples_file: root.join("examples.jsonl"),
            skills_dir: root.join("skills"),
            root,
        }
    }

    pub fn ensure_dirs(&self) -> Result<()> {
        std::fs::create_dir_all(&self.skills_dir)?;
        Ok(())
    }

    pub fn record_turn(&self, turn: &SessionTurn) -> Result<()> {
        const MAX_SESSION_BYTES: u64 = 4 * 1024 * 1024;
        self.ensure_dirs()?;
        let mut line = serde_json::to_string(turn)?;
        line.push('\n');
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.sessions_file)?;
        f.write_all(line.as_bytes())?;
        drop(f);

        // Rotate/cap sessions.jsonl when it exceeds 4 MiB so stats & coaching remain fast
        if std::fs::metadata(&self.sessions_file)
            .map(|m| m.len() > MAX_SESSION_BYTES)
            .unwrap_or(false)
        {
            let recent = self.list_turns(500);
            let mut compacted = String::new();
            for t in &recent {
                if let Ok(s) = serde_json::to_string(t) {
                    compacted.push_str(&s);
                    compacted.push('\n');
                }
            }
            let _ = std::fs::write(&self.sessions_file, compacted);
        }
        Ok(())
    }

    pub fn list_turns(&self, limit: usize) -> Vec<SessionTurn> {
        let Ok(raw) = std::fs::read_to_string(&self.sessions_file) else {
            return Vec::new();
        };
        let mut turns: Vec<SessionTurn> = raw
            .lines()
            .filter_map(|l| serde_json::from_str::<SessionTurn>(l).ok())
            .collect();
        if turns.len() > limit {
            turns = turns.split_off(turns.len() - limit);
        }
        turns
    }

    pub fn clear_sessions(&self) -> Result<()> {
        if self.sessions_file.exists() {
            std::fs::remove_file(&self.sessions_file)?;
        }
        Ok(())
    }

    pub fn save_skill(&self, proposed: ProposedSkill) -> Result<SavedSkill> {
        self.ensure_dirs()?;
        let slug = slugify(&proposed.name);
        let skill = SavedSkill {
            slug: slug.clone(),
            name: proposed.name,
            description: proposed.description,
            triggers: proposed.triggers,
            body: proposed.body,
            created_at: Utc::now(),
        };
        let md = format!(
            "---\nname: {}\ndescription: {}\ntriggers: [{}]\n---\n\n{}\n",
            skill.name,
            skill.description,
            skill.triggers.join(", "),
            skill.body
        );
        std::fs::write(self.skills_dir.join(format!("{}.md", slug)), md)?;
        std::fs::write(
            self.skills_dir.join(format!("{}.json", slug)),
            serde_json::to_string_pretty(&skill)?,
        )?;
        Ok(skill)
    }

    pub fn list_skills(&self) -> Vec<SavedSkill> {
        let _ = self.ensure_builtin_playbooks();
        let Ok(entries) = std::fs::read_dir(&self.skills_dir) else {
            return Vec::new();
        };
        let mut skills = Vec::new();
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("json") {
                if let Ok(raw) = std::fs::read_to_string(&p) {
                    if let Ok(s) = serde_json::from_str::<SavedSkill>(&raw) {
                        skills.push(s);
                    }
                }
            }
        }
        skills.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        skills
    }

    /// Seeds 4 built-in structured playbooks (`SKILL.md`) if missing.
    /// Each defines exact exploration order, required `file:line` evidence, and output sections.
    pub fn ensure_builtin_playbooks(&self) -> Result<()> {
        self.ensure_dirs()?;
        let builtins = [
            (
                "repo-onboarding",
                "Repo Onboarding Playbook",
                "Structured read-only exploration for understanding an unfamiliar codebase.",
                vec!["explain".into(), "onboard".into(), "understand".into(), "walkthrough".into()],
                "Exploration Order:\n1. Read README.md and package manifests (Cargo.toml / package.json / pyproject.toml).\n2. Inspect main entrypoints and router/API definitions.\n3. Trace one end-to-end data flow.\n\nRules:\n- READ-ONLY: Do not edit or create files.\n- Cite evidence as `path/to/file:line` for every architectural claim.\n\nOutput Sections:\n1. Purpose & High-Level Architecture\n2. Key Modules & Entrypoints (`file:line`)\n3. Main Execution Flow\n4. Notable Gotchas or Tech Debt",
            ),
            (
                "code-review",
                "Code Review & Audit Playbook",
                "Rubric-driven read-only audit for correctness, security, and maintainability.",
                vec!["review".into(), "audit".into(), "critique".into(), "security".into()],
                "Exploration Order:\n1. List modified or core source files.\n2. Inspect error handling, concurrency, auth/path boundaries, and resource cleanup.\n3. Check existing tests and untested edge cases.\n\nRules:\n- READ-ONLY: Do not edit files unless the user explicitly asks to apply fixes.\n- Every finding MUST cite `file:line`, severity (High/Medium/Low), and a concrete fix.\n\nOutput Sections:\n1. Summary Verdict\n2. High/Medium Findings (`file:line`)\n3. Test Gaps & Edge Cases\n4. Prioritized Next Actions",
            ),
            (
                "bug-triage",
                "Bug Triage & Minimal Fix Playbook",
                "Disciplined reproduce -> root-cause -> minimal-fix -> verify loop.",
                vec!["bug".into(), "fix".into(), "error".into(), "crash".into(), "broken".into()],
                "Exploration Order:\n1. Reproduce or locate the exact failing code path (`file:line`).\n2. Identify the root cause before editing.\n3. Apply the smallest surgical edit (`edit_file` preferred over full rewrites).\n4. Run the test suite or verification command before finishing.\n\nOutput Sections:\n1. Root Cause (`file:line`)\n2. Minimal Fix Applied\n3. Verification Output",
            ),
            (
                "architecture-tradeoffs",
                "Architecture & Tradeoffs Playbook",
                "Plan-first design analysis with explicit options, tradeoffs, and risks.",
                vec!["plan".into(), "design".into(), "architecture".into(), "tradeoff".into(), "options".into()],
                "Exploration Order:\n1. Inspect existing interfaces, state boundaries, and constraints (`file:line`).\n2. Formulate 2-3 concrete design options.\n3. Compare complexity, performance, and maintenance tradeoffs.\n\nRules:\n- PLAN-FIRST: Present the plan and recommendation before writing code.\n- Ground assumptions in observed `file:line` references.\n\nOutput Sections:\n1. Problem & Constraints\n2. Options & Tradeoffs Table\n3. Recommended Plan (Ordered Steps)\n4. Risks & Verification Strategy",
            ),
        ];

        for (slug, name, desc, triggers, body) in builtins {
            let json_path = self.skills_dir.join(format!("{}.json", slug));
            if json_path.exists() {
                continue;
            }
            let _ = self.save_skill(ProposedSkill {
                name: name.to_string(),
                description: desc.to_string(),
                triggers,
                body: body.to_string(),
            });
            // Ensure canonical slug filename exists if slugify(name) differs
            let created_slug = slugify(name);
            if created_slug != slug {
                let _ = std::fs::rename(
                    self.skills_dir.join(format!("{}.json", created_slug)),
                    &json_path,
                );
                let _ = std::fs::rename(
                    self.skills_dir.join(format!("{}.md", created_slug)),
                    self.skills_dir.join(format!("{}.md", slug)),
                );
            }
        }
        Ok(())
    }

    pub fn playbook_for_intent(&self, intent: &str) -> Option<String> {
        let _ = self.ensure_builtin_playbooks();
        let slug = match intent {
            "explain_analyze" => "repo-onboarding",
            "review_audit" => "code-review",
            "plan_design" => "architecture-tradeoffs",
            "implement_fix" => "bug-triage",
            _ => return None,
        };
        let p = self.skills_dir.join(format!("{}.json", slug));
        let raw = std::fs::read_to_string(p).ok()?;
        let s: SavedSkill = serde_json::from_str(&raw).ok()?;
        Some(format!("### Active Playbook: {}\n{}\n\n{}", s.name, s.description, s.body))
    }

    pub fn delete_skill(&self, slug: &str) -> Result<()> {
        if slug.contains("..") || slug.contains('/') {
            anyhow::bail!("invalid slug");
        }
        let _ = std::fs::remove_file(self.skills_dir.join(format!("{}.md", slug)));
        let _ = std::fs::remove_file(self.skills_dir.join(format!("{}.json", slug)));
        Ok(())
    }

    pub fn save_example(&self, proposed: ProposedExample) -> Result<GoldenExample> {
        self.ensure_dirs()?;
        let ex = GoldenExample {
            id: uuid::Uuid::new_v4().to_string()[..8].to_string(),
            title: proposed.title,
            tags: proposed.tags,
            prompt: proposed.prompt,
            response: proposed.response,
            source_backend: proposed.source_backend,
            created_at: Utc::now(),
        };
        let mut line = serde_json::to_string(&ex)?;
        line.push('\n');
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.examples_file)?;
        f.write_all(line.as_bytes())?;
        Ok(ex)
    }

    pub fn list_examples(&self) -> Vec<GoldenExample> {
        let Ok(raw) = std::fs::read_to_string(&self.examples_file) else {
            return Vec::new();
        };
        raw.lines()
            .filter_map(|l| serde_json::from_str::<GoldenExample>(l).ok())
            .collect()
    }

    pub fn delete_example(&self, id: &str) -> Result<()> {
        let remaining: Vec<GoldenExample> = self
            .list_examples()
            .into_iter()
            .filter(|e| e.id != id)
            .collect();
        let mut out = String::new();
        for ex in remaining {
            out.push_str(&serde_json::to_string(&ex)?);
            out.push('\n');
        }
        self.ensure_dirs()?;
        std::fs::write(&self.examples_file, out)?;
        Ok(())
    }

    /// Exports Golden Examples in standard ChatML/ShareGPT JSONL ready for Unsloth QLoRA (Tier 2).
    pub fn export_qlora_jsonl(&self) -> String {
        let mut out = String::new();
        for ex in self.list_examples() {
            let row = json!({
                "messages": [
                    { "role": "user", "content": ex.prompt },
                    { "role": "assistant", "content": ex.response }
                ],
                "meta": { "title": ex.title, "tags": ex.tags, "source": ex.source_backend }
            });
            out.push_str(&row.to_string());
            out.push('\n');
        }
        out
    }

    pub fn stats(&self) -> LearningStats {
        let turns = self.list_turns(500);
        let frontier_turns = turns
            .iter()
            .filter(|t| t.backend == "claude" || t.backend == "agy")
            .count();
        let local_turns = turns.len().saturating_sub(frontier_turns);
        LearningStats {
            session_turns: turns.len(),
            skills_count: self.list_skills().len(),
            golden_examples_count: self.list_examples().len(),
            qlora_recommended_min: 100,
            local_turns,
            frontier_turns,
        }
    }

    /// Tier 1 In-Context Distillation: retrieves top matching Skills & Golden Examples
    /// for a prompt using lightweight token-overlap scoring (<1ms, zero external deps).
    pub fn build_distilled_system_prompt(&self, user_prompt: &str) -> Option<(String, usize, usize)> {
        let query_tokens = tokenize(user_prompt);
        if query_tokens.is_empty() {
            return None;
        }

        let mut scored_skills: Vec<(usize, SavedSkill)> = self
            .list_skills()
            .into_iter()
            .map(|s| {
                let hay = format!("{} {} {}", s.name, s.description, s.triggers.join(" "));
                (overlap_score(&query_tokens, &tokenize(&hay)), s)
            })
            .filter(|(score, _)| *score > 0)
            .collect();
        scored_skills.sort_by(|a, b| b.0.cmp(&a.0));
        scored_skills.truncate(2);

        let mut scored_examples: Vec<(usize, GoldenExample)> = self
            .list_examples()
            .into_iter()
            .map(|e| {
                let hay = format!("{} {} {}", e.title, e.tags.join(" "), e.prompt);
                (overlap_score(&query_tokens, &tokenize(&hay)), e)
            })
            .filter(|(score, _)| *score > 0)
            .collect();
        scored_examples.sort_by(|a, b| b.0.cmp(&a.0));
        scored_examples.truncate(2);

        if scored_skills.is_empty() && scored_examples.is_empty() {
            return None;
        }

        let mut buf = String::from(
            "You have access to the user's distilled local skills and verified golden examples. Follow these skills and patterns when relevant:\n\n",
        );
        for (_, s) in &scored_skills {
            buf.push_str(&format!(
                "### Skill: {}\n{}\n{}\n\n",
                s.name, s.description, s.body
            ));
        }
        for (_, e) in &scored_examples {
            let resp_snippet: String = e.response.chars().take(1800).collect();
            buf.push_str(&format!(
                "### Verified Example: {}\nUser: {}\nIdeal Response:\n{}\n\n",
                e.title, e.prompt, resp_snippet
            ));
        }

        Some((buf, scored_skills.len(), scored_examples.len()))
    }

    /// Fast deterministic heuristic coaching pass (works even when no LLM is running).
    pub fn heuristic_coach(&self) -> CoachAnalysis {
        let turns = self.list_turns(50);
        let stats = self.stats();
        let mut feedback = Vec::new();

        if turns.is_empty() {
            return CoachAnalysis {
                summary: "No recorded sessions yet. Chat or run Autonomous Agent tasks first, then click Analyze.".into(),
                productivity_feedback: vec![
                    "Attach a Zone 1 folder before asking coding questions so models see your real repo context.".into(),
                    "Click the Golden button on great answers to build your Tier 1 In-Context Distillation bank.".into(),
                ],
                proposed_skills: vec![],
                proposed_examples: vec![],
            };
        }

        let no_ws = turns.iter().filter(|t| t.workspace.is_none()).count();
        if no_ws > turns.len() / 2 {
            feedback.push(format!(
                "{} of {} recent turns had no workspace folder attached — selecting a Zone 1 folder avoids re-explaining file structure.",
                no_ws, turns.len()
            ));
        }
        if stats.frontier_turns > stats.local_turns && stats.frontier_turns >= 3 {
            feedback.push(format!(
                "You used frontier CLIs ({} turns) more than local GPUs ({} turns). Start a local GGUF in Model Hub for fast boilerplate & iteration.",
                stats.frontier_turns, stats.local_turns
            ));
        }
        let short_prompts = turns.iter().filter(|t| t.prompt.len() < 35).count();
        if short_prompts >= 3 {
            feedback.push(format!(
                "{} recent prompts were very short (<35 chars). Including expected output format or test criteria cuts back-and-forth turns in half.",
                short_prompts
            ));
        }
        if feedback.is_empty() {
            feedback.push("Solid prompting hygiene! Keep marking verified answers as Golden to strengthen local GPU distillation.".into());
        }

        // Propose the longest verified/frontier turn as a golden example candidate
        let mut proposed_examples = Vec::new();
        if let Some(best) = turns.iter().max_by_key(|t| t.response.len()) {
            proposed_examples.push(ProposedExample {
                title: best.prompt.chars().take(48).collect(),
                tags: tokenize(&best.prompt).into_iter().take(5).collect(),
                prompt: best.prompt.clone(),
                response: best.response.chars().take(2500).collect(),
                source_backend: best.backend.clone(),
            });
        }

        CoachAnalysis {
            summary: format!(
                "Analyzed {} recent turns ({} local, {} frontier). {} skills & {} golden examples saved.",
                turns.len(),
                stats.local_turns,
                stats.frontier_turns,
                stats.skills_count,
                stats.golden_examples_count
            ),
            productivity_feedback: feedback,
            proposed_skills: vec![],
            proposed_examples,
        }
    }
}

pub fn build_coach_llm_prompt(turns: &[SessionTurn]) -> String {
    let mut transcript = String::new();
    for (i, t) in turns.iter().take(15).enumerate() {
        let p: String = t.prompt.chars().take(400).collect();
        let r: String = t.response.chars().take(600).collect();
        transcript.push_str(&format!(
            "[Turn {} | backend={} | mode={}]\nUSER: {}\nASSISTANT: {}\n\n",
            i + 1,
            t.backend,
            t.mode,
            p,
            r
        ));
    }

    format!(
        r#"You are locAIl's Prompting Coach & Skill Distiller. Analyze the user's recent local sessions below and return ONLY a single valid JSON object (no markdown fences) with this exact schema:
{{
  "summary": "1-2 sentence overview",
  "productivity_feedback": ["3-5 concrete, actionable tips to make the user's prompting, workflow, and local-vs-frontier routing more productive"],
  "proposed_skills": [
    {{
      "name": "Short Skill Name",
      "description": "When to activate this skill",
      "triggers": ["keyword1", "keyword2"],
      "body": "Concise markdown instructions/checklist to reuse in future prompts"
    }}
  ],
  "proposed_examples": [
    {{
      "title": "Short title of a high-value solved task",
      "tags": ["tag1", "tag2"],
      "prompt": "clean reusable prompt",
      "response": "concise ideal answer or pattern",
      "source_backend": "claude/agy/local"
    }}
  ]
}}

Sessions:
{}"#,
        transcript
    )
}

pub fn strip_think_blocks(raw: &str) -> String {
    let mut out = raw.to_string();
    while let Some(start) = out.find("<think>") {
        if let Some(end_rel) = out[start..].find("</think>") {
            let end = start + end_rel + "</think>".len();
            out.replace_range(start..end, "");
        } else {
            out.truncate(start);
            break;
        }
    }
    out
}

pub fn parse_coach_json(raw: &str) -> Result<CoachAnalysis> {
    let cleaned = strip_think_blocks(raw);
    let trimmed = cleaned.trim();
    let slice = match (trimmed.find('{'), trimmed.rfind('}')) {
        (Some(s), Some(e)) if e > s => &trimmed[s..=e],
        _ => trimmed,
    };
    let parsed: CoachAnalysis =
        serde_json::from_str(slice).context("could not parse CoachAnalysis JSON from LLM reply")?;
    Ok(parsed)
}

fn slugify(s: &str) -> String {
    let out: String = s
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    let collapsed = out
        .split('-')
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("-");
    if collapsed.is_empty() {
        "skill".to_string()
    } else {
        collapsed
    }
}

fn tokenize(s: &str) -> HashSet<String> {
    const STOP: &[&str] = &[
        "the", "and", "for", "with", "this", "that", "from", "have", "what", "your", "into",
        "about", "please", "make", "code", "file", "files",
    ];
    s.to_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() >= 3 && !STOP.contains(w))
        .map(|w| w.to_string())
        .collect()
}

fn overlap_score(a: &HashSet<String>, b: &HashSet<String>) -> usize {
    a.intersection(b).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeds_builtin_playbooks_and_maps_workflow_intents() {
        let tmp = std::env::temp_dir().join(format!("locail-playbooks-{}", uuid::Uuid::new_v4()));
        let store = LearningStore::new(&tmp);
        store.ensure_builtin_playbooks().unwrap();
        assert!(store.playbook_for_intent("explain_analyze").unwrap().contains("READ-ONLY"));
        assert!(store.playbook_for_intent("review_audit").unwrap().contains("file:line"));
        assert!(store.playbook_for_intent("plan_design").unwrap().contains("PLAN-FIRST"));
        assert!(store.playbook_for_intent("implement_fix").unwrap().contains("Root Cause"));
        assert!(store.playbook_for_intent("ambiguous").is_none());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn saves_skills_examples_and_retrieves_distilled_context() {
        let tmp = std::env::temp_dir().join(format!("locail-learn-{}", uuid::Uuid::new_v4()));
        let store = LearningStore::new(&tmp);

        store
            .save_skill(ProposedSkill {
                name: "Playwright E2E Checklist".into(),
                description: "Verify web apps with zero console errors".into(),
                triggers: vec!["playwright".into(), "browser".into(), "e2e".into()],
                body: "Always assert zero console errors and capture a screenshot.".into(),
            })
            .unwrap();

        store
            .save_example(ProposedExample {
                title: "Playwright Login Test".into(),
                tags: vec!["playwright".into(), "login".into()],
                prompt: "Write a Playwright login test".into(),
                response: "test('login', async ({ page }) => { ... })".into(),
                source_backend: "claude".into(),
            })
            .unwrap();

        let (ctx, skills_n, ex_n) = store
            .build_distilled_system_prompt("Please write a Playwright E2E login test")
            .unwrap();
        assert_eq!(skills_n, 1);
        assert_eq!(ex_n, 1);
        assert!(ctx.contains("Playwright E2E Checklist"));
        assert!(ctx.contains("Playwright Login Test"));

        let jsonl = store.export_qlora_jsonl();
        assert!(jsonl.contains("Playwright login test"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
