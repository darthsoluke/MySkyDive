use super::*;
use desktop::{fingerprint, Focus, Hit};
use std::fs::{File, OpenOptions};
use std::io::Write;

/// A compact, resolution-independent view of the last action's surroundings.
#[derive(Clone)]
pub struct View {
    samples: Vec<u8>,
    focus: Focus,
}
impl View {
    pub fn of(snap: &Snapshot) -> Self {
        let f = &snap.frame;
        let mut samples = Vec::with_capacity(80 * 48);
        for y in 0..48 {
            for x in 0..80 {
                let i = (((2 * y + 1) * f.height / 96) * f.width + (2 * x + 1) * f.width / 160)
                    as usize
                    * 4;
                let rgb = &f.pixels[i..i + 3];
                samples.push(((rgb[0] as u16 + 2 * rgb[1] as u16 + rgb[2] as u16) / 4) as u8);
            }
        }
        Self {
            samples,
            focus: snap.focus.clone(),
        }
    }
    pub fn changed(&self, new: &Self, target: Option<(i32, i32)>) -> bool {
        if !self.focus.same_target(&new.focus) {
            return true;
        }
        let mut changed = 0;
        let mut near = 0;
        for (i, (a, b)) in self.samples.iter().zip(&new.samples).enumerate() {
            if a.abs_diff(*b) < 26 {
                continue;
            }
            changed += 1;
            if let Some((x, y)) = target {
                if ((i % 80) as i32 - x).abs() <= 5 && ((i / 80) as i32 - y).abs() <= 4 {
                    near += 1;
                }
            }
        }
        changed >= 100 || near >= 5
    }
}

pub struct Trace {
    pub id: String,
    file: File,
}
impl Trace {
    pub fn open() -> Result<Self> {
        let folder = dirs::data_local_dir()
            .context("local data directory unavailable")?
            .join("myskydive")
            .join("activity");
        std::fs::create_dir_all(&folder)?;
        let path = folder.join(chrono::Local::now().format("%Y-%m-%d.jsonl").to_string());
        Ok(Self {
            id: Uuid::new_v4().to_string(),
            file: OpenOptions::new().create(true).append(true).open(path)?,
        })
    }
    pub fn log(&mut self, step: usize, kind: &str, details: Value) -> Result<()> {
        let row = json!({"task":self.id,"step":step,"at":chrono::Local::now().to_rfc3339_opts(chrono::SecondsFormat::Millis,true),"event":kind,"data":details});
        let mut bytes = serde_json::to_vec(&row)?;
        bytes.push(b'\n');
        self.file.write_all(&bytes)?;
        Ok(())
    }
}

pub fn text_of(cmd: &SkydiveCommand) -> Option<&str> {
    match cmd {
        SkydiveCommand::Text { text } => Some(text),
        SkydiveCommand::Press {
            character: Some(ch),
            ..
        } => Some(ch),
        _ => None,
    }
}
pub fn action_summary(cmd: &SkydiveCommand) -> String {
    use SkydiveCommand::*;
    match cmd {
        Text { text } => format!("computer.text({} chars)", text.chars().count()),
        Press {
            character: Some(c), ..
        } => format!("computer.press({} chars)", c.chars().count()),
        Move { x, y, .. } => format!("computer.move({x:?}, {y:?})"),
        Click { count, button } => format!("computer.click({button:?} x{count})"),
        Drag { from, to, .. } => format!("computer.drag({from:?} -> {to:?})"),
        Sleep { ms } => format!("computer.sleep({ms:?})"),
        Confirm { .. } => "computer.confirm".to_owned(),
        _ => redact_command(cmd, None),
    }
}
pub fn uses_pointer(cmd: &SkydiveCommand) -> bool {
    use SkydiveCommand::*;
    matches!(
        cmd,
        Move { .. }
            | Click { .. }
            | Scroll { .. }
            | Drag { .. }
            | Angle { .. }
            | Hold {
                button: Some(_),
                ..
            }
    )
}

pub fn changes(cmd: &SkydiveCommand) -> bool {
    use SkydiveCommand::*;
    matches!(
        cmd,
        Click { .. }
            | Text { .. }
            | Press { .. }
            | Hotkey { .. }
            | Drag { .. }
            | Scroll { .. }
            | Release {}
            | Angle { .. }
    )
}

fn norm(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

pub fn echoes(goal: &str, text: &str) -> bool {
    let g = norm(goal);
    let v = norm(text);
    let literal = [
        "type ", "enter ", "write ", "input ", "输入", "键入", "写入", "原样", "逐字", "粘贴",
    ]
    .iter()
    .any(|p| goal.to_lowercase().starts_with(p));
    if literal && g != v && goal.ends_with(text) && !goal.is_empty() {
        return false;
    }
    !v.is_empty()
        && (v == g
            || (g.chars().count() >= 8
                && (v.contains(&g)
                    || (g.contains(&v) && v.chars().count() * 5 >= g.chars().count() * 4))))
}

pub fn terminal_label(s: &str) -> Option<&'static str> {
    let s = s.trim().to_lowercase();
    let any = |terms: &[&str]| terms.iter().any(|term| s.contains(term));
    if any(&[
        "blocked",
        "sign in required",
        "requires sign",
        "login required",
        "please sign in",
        "需登录",
        "请登录",
        "需要登录",
        "人工",
        "等待用户",
        "受阻",
        "验证码",
        "双重验证",
    ]) {
        Some("needs_user")
    } else if any(&[
        "failed",
        "failure",
        "could not",
        "unable to",
        "失败",
        "无法",
        "未完成",
        "error:",
    ]) {
        Some("failed")
    } else if any(&["submitted", "已提交"]) {
        Some("submitted_unverified")
    } else if any(&["pending verification", "待确认", "等待确认"]) {
        Some("stopped_unverified")
    } else if s.starts_with("done") || s.starts_with("完成") || s.starts_with("已完成") {
        Some("reported_complete")
    } else {
        None
    }
}

pub fn web_search(goal: &str) -> bool {
    let goal = goal.to_lowercase();
    [
        "上网查",
        "上网搜",
        "网上查",
        "网上搜",
        "网页搜索",
        "网络搜索",
        "搜索引擎",
        "search the web",
        "search online",
        "web search",
        "look up online",
    ]
    .iter()
    .any(|word| goal.contains(word))
}

pub fn repo_goal(goal: &str) -> bool {
    let lower = goal.to_lowercase();
    lower.contains("github")
        && ["仓库", "repo", "项目"].iter().any(|w| lower.contains(w))
        && ["创建", "新建", "生成", "建一个", "create", "new repo"]
            .iter()
            .any(|w| lower.contains(w))
}
pub fn repo_verified(goal: &str, f: &Focus) -> bool {
    let Some((path, public)) = &f.repository else {
        return false;
    };
    let Some((owner, name)) = path.split_once('/') else {
        return false;
    };
    let g = goal.to_lowercase();
    let requested_owner = g.split_once(&format!("/{name}")).map(|(s, _)| {
        s.rsplit(|c: char| !c.is_ascii_alphanumeric() && c != '-')
            .next()
            .unwrap_or("")
    });
    repo_goal(goal)
        && !owner.is_empty()
        && !name.is_empty()
        && requested_owner.is_none_or(|o| o == owner)
        && g.match_indices(name).any(|(i, _)| {
            let ident = |c: char| c.is_ascii_alphanumeric() || "_-.".contains(c);
            !g[..i].chars().next_back().is_some_and(ident)
                && !g[i + name.len()..].chars().next().is_some_and(ident)
        })
        && !g.contains("private")
        && !g.contains("私有")
        && *public
}

/// Use browser shortcuts only to establish the initial entry point. Never
/// substitute a guessed click for a changed control or submit unverified text.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchStart {
    #[default]
    Initial,
    OpenedTab,
    FocusRequested,
    Ready,
    Finished,
}
impl SearchStart {
    pub fn next(&mut self, goal: &str, f: &Focus) -> Option<&'static str> {
        if !web_search(goal) || !f.browser || f.own || f.private || matches!(self, Self::Finished) {
            return None;
        }
        if *self == Self::Initial
            && !f.new_tab
            && !["当前页", "当前标签", "本页", "不要新建", "current tab"]
                .iter()
                .any(|w| goal.contains(w))
        {
            *self = Self::OpenedTab;
            return Some("ctrl+t");
        }
        if f.role == "address" && f.value.is_some() {
            *self = Self::Ready;
        } else if matches!(self, Self::Initial | Self::OpenedTab) {
            *self = Self::FocusRequested;
            return Some("ctrl+l");
        }
        None
    }
}
#[derive(Default)]
pub struct Progress {
    pub step: usize,
    pub history: Vec<String>,
    pub label: Option<&'static str>,
    pub outcome: Option<&'static str>,
    pub feedback: String,
    pub submitted: bool,
    pub verified_field: bool,
    pub mutated: bool,
    pub last_hash: Option<u64>,
    pub last_region: Option<(i32, i32)>,
    pub window_changed: bool,
    pub unchanged: usize,
    pub idle: usize,
    pub repeats: usize,
    pub last_batch: Vec<String>,
    pub approval: Option<u64>,
    pub typed: Option<(u64, u64)>,
    pub interrupted: Option<u64>,
    pub dispatch: Option<(u64, &'static str)>,
    pub last_change: Option<u64>,
    pub attempt: usize,
    pub search: SearchStart,
    pub focus_retries: u8,
    pub http_images: u64,
    pub streams: Vec<Arc<std::sync::atomic::AtomicU64>>,
}
impl Progress {
    pub fn paused(&mut self) {
        if let Some((key, kind)) = self.dispatch.take() {
            self.interrupted = Some(key);
            self.remember(format!(
                "{kind} interrupted; effect unknown, inspect before any more actions"
            ));
        } else {
            self.interrupted = self.last_change;
        }
        self.approval = None;
        self.focus_retries = 0;
        if self.search != SearchStart::Finished {
            self.search = SearchStart::OpenedTab;
        }
        self.repeats = 0;
        self.unchanged = 0;
        self.idle = 0;
        self.verified_field = false;
        self.last_hash = None;
    }
    pub fn remember(&mut self, summary: String) {
        if self.history.len() >= 16 {
            self.history.remove(0);
        }
        self.history.push(summary);
    }
    pub fn finish_step(&mut self, report: &TurnReport, changed: bool, real_screen: bool) {
        let batch: Vec<_> = report
            .executed_summary
            .iter()
            .filter(|s| !s.starts_with("computer.label"))
            .cloned()
            .collect();
        if self.mutated {
            self.idle = 0;
            self.unchanged = if changed && real_screen {
                0
            } else {
                self.unchanged + 1
            };
        } else if changed && real_screen {
            self.idle = 0;
        } else {
            self.idle += 1;
        }
        self.window_changed = changed && real_screen;
        self.repeats = if self.last_batch == batch && !self.window_changed {
            self.repeats + 1
        } else {
            1
        };
        self.last_batch = batch;
        if self.outcome.is_none()
            && !report.stop_requested
            && (self.idle >= 2 || self.repeats >= 2 || self.unchanged >= 3)
        {
            self.outcome = Some("no_progress");
        }
    }
}

#[derive(PartialEq, Eq, Debug)]
pub enum Decision {
    Execute,
    Skip(&'static str),
    Halt(&'static str),
}
pub fn text_decision(goal: &str, s: &str, focus: &Focus, live: bool) -> Decision {
    let query = focus.role == "address"
        && web_search(goal)
        && !web_search(s)
        && norm(s) != norm(goal)
        && norm(goal).ends_with(&norm(s));
    if !query && echoes(goal, s) {
        return Decision::Halt("goal_echo_blocked");
    }
    if !live {
        return Decision::Execute;
    }
    if focus.private || focus.own {
        return Decision::Halt("needs_user");
    }
    if focus.value.is_none() || !matches!(focus.role, "edit" | "address" | "document" | "run") {
        return Decision::Halt("focus_required");
    }
    if focus.value == Some(fingerprint(s)) {
        return Decision::Skip("field_already_matches");
    }
    if focus.role == "address"
        && !(s.starts_with("https://")
            || s.starts_with("http://")
            || goal.to_lowercase().contains("search")
            || goal.contains("搜索")
            || web_search(goal))
    {
        return Decision::Halt("address_target_mismatch");
    }
    Decision::Execute
}

pub fn action_key(cmd: &SkydiveCommand, focus: &Focus, hit: Option<&Hit>, xy: (f64, f64)) -> u64 {
    let at = if matches!(cmd, SkydiveCommand::Click { .. }) {
        Some(((xy.0 / 32.).round() as i32, (xy.1 / 32.).round() as i32))
    } else {
        None
    };
    fingerprint((
        focus.page,
        focus.window,
        hit.map(|h| h.target),
        at,
        format!("{cmd:?}"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn echo_and_noneditable_fields_never_type() {
        let goal = "继续生成GitHub public仓库，名字是MySkyDive";
        let mut f = Focus {
            role: "edit",
            value: Some(fingerprint("")),
            empty: true,
            ..Default::default()
        };
        assert_eq!(
            text_decision(goal, goal, &f, true),
            Decision::Halt("goal_echo_blocked")
        );
        assert_eq!(
            text_decision(goal, "MySkyDive", &f, true),
            Decision::Execute
        );
        assert_eq!(
            text_decision("输入 Sky653", "Sky653", &f, true),
            Decision::Execute
        );
        f.value = Some(fingerprint("MySkyDive"));
        assert_eq!(
            text_decision(goal, "MySkyDive", &f, true),
            Decision::Skip("field_already_matches")
        );
        f.role = "button";
        assert_eq!(
            text_decision(goal, "MySkyDive", &f, true),
            Decision::Halt("focus_required")
        );
        f.role = "address";
        assert_eq!(
            text_decision(goal, "unrelated", &f, true),
            Decision::Halt("address_target_mismatch")
        );
        f.private = true;
        assert_eq!(
            text_decision(goal, "https://github.com/new", &f, true),
            Decision::Halt("needs_user")
        );
    }

    #[test]
    fn web_queries_are_distinct_from_the_task() {
        let address = Focus {
            role: "address",
            value: Some(fingerprint("")),
            empty: true,
            ..Default::default()
        };
        let task = "帮我上网查一下周末图书馆开放时间";
        assert!(web_search(task));
        assert_eq!(
            text_decision(task, "周末图书馆开放时间", &address, true),
            Decision::Execute
        );
        assert_eq!(
            text_decision(task, task, &address, true),
            Decision::Halt("goal_echo_blocked")
        );
        assert_eq!(
            text_decision("填写项目名称", "图书馆", &address, true),
            Decision::Halt("address_target_mismatch")
        );
    }

    #[test]
    fn public_verification_requires_repository_identity() {
        let goal = "Create GitHub public repo user/TestOne";
        for (path, public, expected) in [
            ("user/testone", true, true),
            ("user/testone", false, false),
            ("other/testone", true, false),
            ("user/test", true, false),
        ] {
            let f = Focus {
                repository: Some((path.into(), public)),
                ..Default::default()
            };
            assert_eq!(repo_verified(goal, &f), expected);
        }
        let f = Focus {
            repository: Some(("user/myskydive".into(), true)),
            ..Default::default()
        };
        assert!(repo_verified(
            "继续生成GitHub public仓库吧，名字是MySkyDive",
            &f
        ));
        assert!(!repo_verified("创建 GitHub 私有仓库 MySkyDive", &f));
    }

    #[test]
    fn activity_contains_no_typed_value() {
        let c = SkydiveCommand::Text {
            text: "private sample".into(),
        };
        assert_eq!(action_summary(&c), "computer.text(14 chars)");
    }
    #[test]
    fn ignores_small_unrelated_pixel_changes_but_detects_local_feedback() {
        let x = View {
            samples: vec![0; 80 * 48],
            focus: Focus::default(),
        };
        let mut y = x.clone();
        y.samples[..10].fill(255);
        assert!(!x.changed(&y, Some((40, 24))));
        y.samples[24 * 80 + 38..24 * 80 + 44].fill(255);
        assert!(x.changed(&y, Some((40, 24))));
    }

    #[test]
    fn web_search_enters_address_bar_once_and_keeps_existing_tabs() {
        let task = "上网查一下图书馆开放时间";
        let mut f = Focus {
            browser: true,
            role: "other",
            ..Default::default()
        };
        let mut phase = SearchStart::Initial;
        assert_eq!(phase.next(task, &f), Some("ctrl+t"));
        f.new_tab = true;
        assert_eq!(phase.next(task, &f), Some("ctrl+l"));
        assert_eq!(phase.next(task, &f), None);
        f.role = "address";
        f.value = Some(fingerprint(""));
        assert_eq!(phase.next(task, &f), None);
        assert_eq!(phase, SearchStart::Ready);
        phase = SearchStart::Finished;
        f.role = "other";
        f.new_tab = false;
        assert_eq!(phase.next(task, &f), None);
        f.new_tab = true;
        assert_eq!(SearchStart::Initial.next(task, &f), Some("ctrl+l"));
        assert_eq!(SearchStart::Initial.next("帮我填表", &f), None);
        f.private = true;
        assert_eq!(SearchStart::Initial.next(task, &f), None);
    }

    #[test]
    fn hover_may_change_keyboard_focus_but_not_the_page() {
        let a = Focus {
            window: 45,
            page: 601,
            field: 1,
            role: "other",
            ..Default::default()
        };
        let mut b = a.clone();
        b.field = 2;
        assert!(a.same_page(&b));
        assert!(!a.same_target(&b));
        b.page = 602;
        assert!(!a.same_page(&b));
        b.page = 601;
        b.private = true;
        assert!(!a.same_page(&b));
        b.private = false;
        b.window = 50;
        assert!(!a.same_page(&b));
    }
}
