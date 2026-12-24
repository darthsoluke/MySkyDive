use anyhow::Result;
use std::hash::{DefaultHasher, Hash, Hasher};

pub fn fingerprint(value: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    value.hash(&mut h);
    h.finish()
}

/// Only local comparisons use field values. No titles, URLs, values or accessible names in logs.
#[derive(Default, Clone)]
pub struct Focus {
    pub window: usize,
    pub page: u64,
    pub field: u64,
    pub role: &'static str,
    pub value: Option<u64>,
    pub empty: bool,
    pub private: bool,
    pub own: bool,
    pub browser: bool,
    pub new_tab: bool,
    pub github_form: bool,
    pub repository: Option<(String, bool)>,
}

impl Focus {
    pub fn summary(&self) -> String {
        let kind = if self.github_form {
            "GitHub repository form"
        } else if self.repository.is_some() {
            "GitHub repository"
        } else if self.browser {
            "browser"
        } else {
            "application"
        };
        let status = if self.private {
            "protected"
        } else if self.value.is_none() {
            "unknown"
        } else if self.empty {
            "empty"
        } else {
            "populated"
        };
        format!("{kind}, focus={}, value={status}", self.role)
    }
    pub fn same_field(&self, other: &Self) -> bool {
        self.window == other.window && self.field == other.field && self.role == other.role
    }
    /// Pointer commands have a separately checked hit target. Hover can change
    /// keyboard focus or accessibility geometry without invalidating that hit.
    pub fn same_page(&self, other: &Self) -> bool {
        self.window == other.window && self.page == other.page && !other.private && !other.own
    }
    pub fn same_target(&self, other: &Self) -> bool {
        self.same_field(other) && self.page == other.page && self.value == other.value
    }
}

#[cfg(windows)]
mod os {
    use super::*;
    use windows::{
        core::VARIANT,
        Win32::{
            Foundation::{HWND, POINT},
            System::Com::{
                CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER,
                COINIT_MULTITHREADED,
            },
            UI::{Accessibility::*, WindowsAndMessaging::*},
        },
    };

    struct Probe {
        api: Option<IUIAutomation>,
    }
    impl Drop for Probe {
        fn drop(&mut self) {
            self.api.take();
            unsafe { CoUninitialize() }
        }
    }
    thread_local! {
        static PROBE:windows::core::Result<Probe>=unsafe {
            use windows::Win32::UI::HiDpi::{SetThreadDpiAwarenessContext,DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2};
            SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            CoInitializeEx(None,COINIT_MULTITHREADED).ok().and_then(|_|{
                let mut p=Probe{api:None};
                p.api=Some(CoCreateInstance(&CUIAutomation,None,CLSCTX_INPROC_SERVER)?);
                Ok(p)
            })
        };
    }
    fn with_api<T>(f: impl FnOnce(&IUIAutomation) -> Result<T>) -> Result<T> {
        PROBE.with(|p| {
            f(p.as_ref()
                .map_err(|e| anyhow::anyhow!("UI Automation: {e}"))?
                .api
                .as_ref()
                .unwrap())
        })
    }
    fn title(hwnd: HWND) -> String {
        // GetWindowTextW sends WM_GETTEXT synchronously for same-process HWNDs.
        // Never wait on one of our UI threads from the capture or automation thread.
        if hwnd.0.is_null() || pid(hwnd) == std::process::id() {
            return String::new();
        }
        let mut title = [0u16; 512];
        let n = unsafe { GetWindowTextW(hwnd, &mut title) } as usize;
        String::from_utf16_lossy(&title[..n]).to_lowercase()
    }
    fn pid(hwnd: HWND) -> u32 {
        let mut pid = 0;
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
        }
        pid
    }
    fn contains(s: &str, markers: &[&str]) -> bool {
        markers.iter().any(|m| s.contains(m))
    }
    fn protected_title(s: &str) -> bool {
        contains(
            s,
            &[
                "sign in to ",
                "sign in ·",
                "sign in -",
                "log in to ",
                "login -",
                "two-factor",
                "two factor authentication",
                "verify your identity",
                "one-time password",
                "verification code",
                "密码登录",
                "登录 ·",
                "登录 -",
                "身份验证",
                "双重验证",
                "验证码",
                "密码管理器",
                "password manager",
            ],
        )
    }
    pub fn window() -> usize {
        unsafe { GetForegroundWindow().0 as usize }
    }
    // Hide launcher's instructions and settings in the outgoing picture, without changing the user's display.
    pub fn mask_launcher(
        frame: &mut skydive_media::FrameBuffer,
        bounds: skydive_protocol::DisplayBounds,
    ) {
        unsafe {
            let mut item = GetTopWindow(None);
            while let Ok(hwnd) = item {
                if IsWindowVisible(hwnd).as_bool()
                    && !IsIconic(hwnd).as_bool()
                    && pid(hwnd) == std::process::id()
                {
                    let mut class = [0u16; 128];
                    let len = GetClassNameW(hwnd, &mut class) as usize;
                    if class[..len]
                        .iter()
                        .copied()
                        .eq("MySkyDiveOverlayWindow".encode_utf16())
                    {
                        item = GetWindow(hwnd, GW_HWNDNEXT);
                        continue;
                    }
                    let mut rect = windows::Win32::Foundation::RECT::default();
                    if GetWindowRect(hwnd, &mut rect).is_ok() {
                        let w = frame.width as usize;
                        let h = frame.height as usize;
                        let x = |n: i32| (n as f64 - bounds.x).clamp(0., w as f64) as usize;
                        let y = |n: i32| (n as f64 - bounds.y).clamp(0., h as f64) as usize;
                        for row in y(rect.top)..y(rect.bottom) {
                            frame.pixels
                                [(row * w + x(rect.left)) * 4..(row * w + x(rect.right)) * 4]
                                .fill(32);
                        }
                    }
                }
                item = GetWindow(hwnd, GW_HWNDNEXT);
            }
        }
    }
    pub fn matches_title(id: usize, required: &str) -> bool {
        required.is_empty() || (id != 0 && title(HWND(id as _)).contains(&required.to_lowercase()))
    }
    pub fn foreground_safe(id: usize) -> bool {
        id != 0 && window() == id && !protected_title(&title(HWND(id as _)))
    }

    /// The launcher can cover Chrome. Return focus to the previously visible application.
    pub fn return_to_desktop() {
        unsafe {
            let fg = GetForegroundWindow();
            if pid(fg) != std::process::id() {
                return;
            }
            let mut next = GetWindow(fg, GW_HWNDNEXT);
            while let Ok(h) = next {
                if IsWindowVisible(h).as_bool()
                    && !IsIconic(h).as_bool()
                    && pid(h) != std::process::id()
                    && GetWindowTextLengthW(h) > 0
                    && title(h) != "myskydive"
                    && GetWindowLongW(h, GWL_EXSTYLE) as u32 & WS_EX_TOOLWINDOW.0 == 0
                {
                    let _ = SetForegroundWindow(h);
                    return;
                }
                next = GetWindow(h, GW_HWNDNEXT);
            }
        }
    }
    pub fn reuse_browser(goal: &str) -> bool {
        let goal = goal.to_lowercase();
        if (!contains(&goal, &["chrome", "浏览器", "github"])
            && !crate::progress::web_search(&goal))
            || contains(
                &goal,
                &[
                    "新窗口",
                    "新开",
                    "new window",
                    "另开",
                    "edge",
                    "firefox",
                    "不要打开",
                    "不要上网",
                    "不要用",
                    "离线",
                ],
            )
        {
            return false;
        }
        unsafe {
            let mut item = GetTopWindow(None);
            while let Ok(hwnd) = item {
                if IsWindowVisible(hwnd).as_bool() && title(hwnd).ends_with(" - google chrome") {
                    if IsIconic(hwnd).as_bool() {
                        let _ = ShowWindow(hwnd, SW_RESTORE);
                    }
                    return GetForegroundWindow() == hwnd || SetForegroundWindow(hwnd).as_bool();
                }
                item = GetWindow(hwnd, GW_HWNDNEXT);
            }
        }
        false
    }

    unsafe fn field_value(el: &IUIAutomationElement) -> windows::core::Result<String> {
        let pat: IUIAutomationValuePattern = el.GetCurrentPatternAs(UIA_ValuePatternId)?;
        Ok(pat.CurrentValue()?.to_string())
    }
    unsafe fn browser_page(api: &IUIAutomation, hwnd: HWND, focus: &mut Focus) -> Result<()> {
        let root = api.ElementFromHandle(hwnd)?;
        let kind = api.CreatePropertyCondition(
            UIA_ControlTypePropertyId,
            &VARIANT::from(UIA_DocumentControlTypeId.0),
        )?;
        let credential =
            api.CreatePropertyCondition(UIA_IsPasswordPropertyId, &VARIANT::from(true))?;
        if root
            .FindFirst(TreeScope_Descendants, &credential)
            .is_ok_and(|p| p.CurrentIsOffscreen().is_ok_and(|v| !v.as_bool()))
        {
            focus.private = true;
            return Ok(());
        }
        let Ok(doc) = root.FindFirst(TreeScope_Descendants, &kind) else {
            return Ok(());
        };
        let Ok(url) = field_value(&doc) else {
            return Ok(());
        };
        let clean = url
            .split(['?', '#'])
            .next()
            .unwrap_or("")
            .trim_end_matches('/')
            .to_lowercase();
        focus.page = fingerprint(&clean);
        focus.new_tab |= matches!(
            clean.as_str(),
            "chrome://newtab" | "chrome://new-tab-page" | "edge://newtab" | "about:newtab"
        );
        focus.private |= contains(
            &clean,
            &[
                "/login",
                "/signin",
                "/sign-in",
                "/sessions/two-factor",
                "/two-factor",
                "/password",
                "/oauth/authorize",
                "/authentication/",
            ],
        );
        if let Some(path) = clean.strip_prefix("https://github.com/") {
            focus.github_form = path == "new" || path.ends_with("/repositories/new");
            if let Some((owner, repo)) = path.split_once('/') {
                if !owner.is_empty()
                    && !repo.is_empty()
                    && !repo.contains('/')
                    && title(hwnd).contains(path)
                {
                    let public =
                        api.CreatePropertyCondition(UIA_NamePropertyId, &VARIANT::from("Public"))?;
                    let visible = doc
                        .FindFirst(TreeScope_Descendants, &public)
                        .is_ok_and(|e| e.CurrentIsOffscreen().is_ok_and(|v| !v.as_bool()));
                    focus.repository = Some((path.to_string(), visible));
                }
            }
        }
        Ok(())
    }
    #[allow(non_upper_case_globals)]
    pub fn read() -> Result<Focus> {
        with_api(|api| unsafe {
            let hwnd = GetForegroundWindow();
            let caption = title(hwnd);
            let process = pid(hwnd);
            let mut s = Focus {
                window: hwnd.0 as usize,
                page: fingerprint(&caption),
                role: "unknown",
                private: hwnd.0.is_null() || protected_title(&caption),
                own: process == std::process::id() || caption == "myskydive",
                new_tab: ["new tab - ", "新标签页 - ", "新建标签页 - "]
                    .iter()
                    .any(|t| caption.starts_with(t)),
                browser: contains(
                    &caption,
                    &[
                        "google chrome",
                        "microsoft edge",
                        "mozilla firefox",
                        "chromium",
                        "brave browser",
                    ],
                ),
                ..Default::default()
            };
            if s.private || s.own {
                return Ok(s);
            }
            let Ok(el) = api.GetFocusedElement() else {
                s.private = true;
                return Ok(s);
            };
            if el.CurrentIsPassword()?.as_bool() {
                s.private = true;
                return Ok(s);
            }
            let kind = el.CurrentControlType()?;
            let id = el.CurrentAutomationId()?.to_string();
            let name = el.CurrentName()?.to_string();
            let hint = format!("{} {} {}", id, name, el.CurrentClassName()?).to_lowercase();
            let field = matches!(
                kind,
                UIA_EditControlTypeId | UIA_ComboBoxControlTypeId | UIA_DocumentControlTypeId
            );
            if field
                && contains(
                    &hint,
                    &[
                        "password",
                        "验证码",
                        "密码",
                        "one-time",
                        "security code",
                        "authentication code",
                        "authenticator code",
                        "api key",
                        "api_key",
                        "credit card",
                        "card number",
                        "cvv",
                        "动态口令",
                    ],
                )
            {
                s.private = true;
                return Ok(s);
            }
            s.role = match kind {
                UIA_EditControlTypeId | UIA_ComboBoxControlTypeId
                    if s.browser
                        && contains(
                            &hint,
                            &[
                                "address and search",
                                "address bar",
                                "地址和搜索",
                                "地址栏",
                                "omnibox",
                                "view_1012",
                            ],
                        ) =>
                {
                    "address"
                }
                UIA_EditControlTypeId | UIA_ComboBoxControlTypeId
                    if matches!(caption.as_str(), "run" | "运行") =>
                {
                    "run"
                }
                UIA_EditControlTypeId | UIA_ComboBoxControlTypeId => "edit",
                UIA_DocumentControlTypeId => "document",
                UIA_ButtonControlTypeId => "button",
                UIA_HyperlinkControlTypeId => "link",
                _ => "other",
            };
            // The omnibox shifts when the search icon and autocomplete panel appear.
            // Its window, process and automation id remain stable while the user types.
            s.field = if s.role == "address" {
                fingerprint((s.window, el.CurrentProcessId()?, s.role, id))
            } else {
                let rect = el.CurrentBoundingRectangle()?;
                fingerprint((
                    s.window,
                    el.CurrentProcessId()?,
                    kind.0,
                    id,
                    rect.left,
                    rect.top,
                ))
            };
            if field && el.CurrentIsEnabled()?.as_bool() && el.CurrentHasKeyboardFocus()?.as_bool()
            {
                if let Ok(pat) =
                    el.GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                {
                    if !pat.CurrentIsReadOnly()?.as_bool() {
                        let value = pat.CurrentValue()?.to_string();
                        s.empty = value.is_empty();
                        s.value = Some(fingerprint(value.as_str()));
                    }
                }
            }
            if s.browser {
                browser_page(api, hwnd, &mut s)?;
            }
            Ok(s)
        })
    }

    /// Write a whole field to the exact inspected UIA element. Never rely on an unobserved Ctrl+A.
    pub fn set_field(expected: &Focus, value: &str, interrupted: impl Fn() -> bool) -> Result<()> {
        with_api(|api| unsafe {
            let target = api.GetFocusedElement()?;
            let current = read()?;
            anyhow::ensure!(
                !current.private
                    && !current.own
                    && current.same_target(expected)
                    && current.value.is_some(),
                "focus changed before field write"
            );
            let field =
                target.GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)?;
            let focused = api.GetFocusedElement()?;
            anyhow::ensure!(
                api.CompareElements(&target, &focused)?.as_bool()
                    && !target.CurrentIsPassword()?.as_bool()
                    && target.CurrentHasKeyboardFocus()?.as_bool()
                    && !field.CurrentIsReadOnly()?.as_bool()
                    && foreground_safe(expected.window)
                    && !interrupted(),
                "target unavailable before field write"
            );
            field.SetValue(&windows::core::BSTR::from(value))?;
            Ok(())
        })
    }
    pub fn hit(x: f64, y: f64) -> Result<Hit> {
        with_api(|api| unsafe {
            let pt = POINT {
                x: x.round() as i32,
                y: y.round() as i32,
            };
            let h = WindowFromPhysicalPoint(pt);
            let element = api.ElementFromPoint(pt)?;
            let name = element.CurrentName()?.to_string().to_lowercase();
            let protected = element.CurrentIsPassword()?.as_bool()
                || contains(
                    &name,
                    &[
                        "password",
                        "密码",
                        "验证码",
                        "one-time code",
                        "sign in",
                        "log in",
                        "登录",
                    ],
                );
            let r = element.CurrentBoundingRectangle()?;
            Ok(Hit {
                window: GetAncestor(h, GA_ROOT).0 as usize,
                own: pid(h) == std::process::id() || title(GetAncestor(h, GA_ROOT)) == "myskydive",
                protected,
                submit: contains(
                    &name,
                    &[
                        "create repository",
                        "创建仓库",
                        "创建存储库",
                        "publish repository",
                        "发布仓库",
                    ],
                ),
                enabled: element.CurrentIsEnabled()?.as_bool(),
                target: fingerprint((
                    element.CurrentProcessId()?,
                    element.CurrentControlType()?.0,
                    name,
                    r.left,
                    r.top,
                )),
                size: (r.right - r.left).min(r.bottom - r.top),
            })
        })
    }
}

#[derive(Clone, Default)]
pub struct Hit {
    pub window: usize,
    pub own: bool,
    pub protected: bool,
    pub submit: bool,
    pub enabled: bool,
    pub target: u64,
    pub size: i32,
}
#[cfg(windows)]
pub use os::*;
#[cfg(not(windows))]
pub fn read() -> Result<Focus> {
    anyhow::bail!("Windows UI Automation required")
}
#[cfg(not(windows))]
pub fn hit(_: f64, _: f64) -> Result<Hit> {
    anyhow::bail!("Windows UI Automation required")
}
#[cfg(not(windows))]
pub fn foreground_safe(_: usize) -> bool {
    false
}
#[cfg(not(windows))]
pub fn return_to_desktop() {}

#[cfg(not(windows))]
pub fn reuse_browser(_: &str) -> bool {
    false
}

#[cfg(not(windows))]
pub fn matches_title(_: usize, required: &str) -> bool {
    required.is_empty()
}

#[cfg(not(windows))]
pub fn set_field(_: &Focus, _: &str, _: impl Fn() -> bool) -> Result<()> {
    anyhow::bail!("requires Windows UI Automation")
}

#[cfg(not(windows))]
pub fn mask_launcher(_: &mut skydive_media::FrameBuffer, _: skydive_protocol::DisplayBounds) {}

/// Run read-only UIA calls off the executor and discard late results.
pub(crate) async fn query<T: Send + 'static>(
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    let task = tokio::task::spawn_blocking(work);
    tokio::time::timeout(std::time::Duration::from_secs(4), task)
        .await
        .map_err(|_| anyhow::anyhow!("窗口或控件检查超时，未执行后续动作"))??
}
