use crate::InputError;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use skydive_protocol::{MouseButton, Platform};
use std::sync::atomic::{AtomicBool, Ordering};

/// All 4 pointer backend modes mirroring Skydive's backend matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointerBackendKind {
    Win32SendInput,
    PointerLockRelative,
    RawHidEmulated,
    Simulated,
}

/// Recorded input action used for audit logs, dry-runs, and deterministic tests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum InputEventRecord {
    MovePointer { x: f64, y: f64 },
    MoveRelative { dx: f64, dy: f64 },
    MouseDown { button: MouseButton },
    MouseUp { button: MouseButton },
    Click { button: MouseButton, count: u32 },
    Scroll { dx: i32, dy: i32 },
    KeyDown { key: String },
    KeyUp { key: String },
    PressKey { key: String },
    TypeChar { ch: char },
    RotateAngle { degrees: f64 },
}

/// Low-level platform input injection interface.
pub trait InputBackend: Send + Sync {
    fn move_pointer(&self, x: f64, y: f64) -> Result<(), InputError>;
    fn move_relative(&self, dx: f64, dy: f64) -> Result<(), InputError>;
    fn mouse_down(&self, button: MouseButton) -> Result<(), InputError>;
    fn mouse_up(&self, button: MouseButton) -> Result<(), InputError>;
    fn click(&self, button: MouseButton, count: u32) -> Result<(), InputError>;
    fn scroll(&self, dx: i32, dy: i32) -> Result<(), InputError>;
    fn key_down(&self, key: &str) -> Result<(), InputError>;
    fn key_up(&self, key: &str) -> Result<(), InputError>;
    fn press_key(&self, key: &str) -> Result<(), InputError>;
    fn type_char(&self, ch: char) -> Result<(), InputError>;
    fn rotate_angle(&self, degrees: f64) -> Result<(), InputError>;
    fn cursor_pos(&self) -> (f64, f64);
    fn is_secure_input_active(&self) -> bool;
    fn backend_kind(&self) -> PointerBackendKind;
}

/// Normalizes a key name for lookup and held-state tracking.
pub fn normalize_key_name(key: &str) -> String {
    match key.trim().to_ascii_lowercase().as_str() {
        "control" | "lctrl" => "ctrl".to_string(),
        "rctrl" => "rctrl".to_string(),
        "menu" | "lalt" => "alt".to_string(),
        "ralt" => "ralt".to_string(),
        "lshift" => "shift".to_string(),
        "rshift" => "rshift".to_string(),
        "super" | "meta" | "lwin" | "windows" | "winkey" => "win".to_string(),
        "rwin" => "rwin".to_string(),
        "return" => "enter".to_string(),
        "esc" => "escape".to_string(),
        "bksp" => "backspace".to_string(),
        "del" => "delete".to_string(),
        "ins" => "insert".to_string(),
        "arrowup" => "up".to_string(),
        "arrowdown" => "down".to_string(),
        "arrowleft" => "left".to_string(),
        "arrowright" => "right".to_string(),
        "pgup" => "pageup".to_string(),
        "pgdn" => "pagedown".to_string(),
        " " => "space".to_string(),
        other => other.to_string(),
    }
}

/// Returns true if a normalized key name is a modifier key.
pub fn is_modifier_key(key: &str) -> bool {
    matches!(
        normalize_key_name(key).as_str(),
        "ctrl" | "rctrl" | "alt" | "ralt" | "option" | "shift" | "rshift" | "win" | "rwin" | "cmd"
    )
}

/// Maps key names to Win32 virtual-key (`VK_*`) codes.
pub fn key_name_to_vk(key: &str) -> Option<u16> {
    let lower = key.trim().to_ascii_lowercase();
    let vk = match lower.as_str() {
        // Modifiers
        "ctrl" | "control" | "lctrl" => 0xA2, // VK_LCONTROL
        "rctrl" => 0xA3,                      // VK_RCONTROL
        "alt" | "option" | "menu" | "lalt" => 0xA4, // VK_LMENU
        "ralt" => 0xA5,                       // VK_RMENU
        "shift" | "lshift" => 0xA0,           // VK_LSHIFT
        "rshift" => 0xA1,                     // VK_RSHIFT
        "win" | "windows" | "winkey" | "cmd" | "super" | "meta" | "lwin" => 0x5B, // VK_LWIN
        "rwin" => 0x5C,                       // VK_RWIN

        // Editing & navigation
        "enter" | "return" => 0x0D,      // VK_RETURN
        "tab" => 0x09,                   // VK_TAB
        "escape" | "esc" => 0x1B,        // VK_ESCAPE
        "backspace" | "bksp" => 0x08,    // VK_BACK
        "delete" | "del" => 0x2E,        // VK_DELETE
        "insert" | "ins" => 0x2D,        // VK_INSERT
        "space" | " " => 0x20,           // VK_SPACE
        "left" | "arrowleft" => 0x25,    // VK_LEFT
        "up" | "arrowup" => 0x26,        // VK_UP
        "right" | "arrowright" => 0x27,  // VK_RIGHT
        "down" | "arrowdown" => 0x28,    // VK_DOWN
        "home" => 0x24,                  // VK_HOME
        "end" => 0x23,                   // VK_END
        "pageup" | "pgup" => 0x21,       // VK_PRIOR
        "pagedown" | "pgdn" => 0x22,     // VK_NEXT
        "capslock" => 0x14,              // VK_CAPITAL
        "numlock" => 0x90,               // VK_NUMLOCK
        "scrolllock" => 0x91,            // VK_SCROLL
        "printscreen" | "prtsc" => 0x2C, // VK_SNAPSHOT
        "pause" => 0x13,                 // VK_PAUSE
        "apps" | "contextmenu" => 0x5D,  // VK_APPS

        // Function keys F1..F20
        "f1" => 0x70,
        "f2" => 0x71,
        "f3" => 0x72,
        "f4" => 0x73,
        "f5" => 0x74,
        "f6" => 0x75,
        "f7" => 0x76,
        "f8" => 0x77,
        "f9" => 0x78,
        "f10" => 0x79,
        "f11" => 0x7A,
        "f12" => 0x7B,
        "f13" => 0x7C,
        "f14" => 0x7D,
        "f15" => 0x7E,
        "f16" => 0x7F,
        "f17" => 0x80,
        "f18" => 0x81,
        "f19" => 0x82,
        "f20" => 0x83,

        // Punctuation aliases
        "minus" | "-" => 0xBD,                           // VK_OEM_MINUS
        "equal" | "equals" | "=" | "plus" | "+" => 0xBB, // VK_OEM_PLUS
        "comma" | "," => 0xBC,                           // VK_OEM_COMMA
        "period" | "." => 0xBE,                          // VK_OEM_PERIOD
        "slash" | "/" => 0xBF,                           // VK_OEM_2
        "backslash" | "\\" => 0xDC,                      // VK_OEM_5
        "semicolon" | ";" => 0xBA,                       // VK_OEM_1
        "quote" | "'" => 0xDE,                           // VK_OEM_7
        "backtick" | "grave" | "`" => 0xC0,              // VK_OEM_3
        "lbracket" | "[" => 0xDB,                        // VK_OEM_4
        "rbracket" | "]" => 0xDD,                        // VK_OEM_6

        // Single ASCII letters and digits
        s if s.len() == 1 => {
            let b = s.as_bytes()[0];
            if b.is_ascii_lowercase() {
                (b.to_ascii_uppercase()) as u16
            } else if b.is_ascii_digit() {
                b as u16
            } else {
                return None;
            }
        }

        _ => return None,
    };
    Some(vk)
}

/// Returns true for virtual keys requiring `KEYEVENTF_EXTENDEDKEY`.
pub fn is_extended_vk(vk: u16) -> bool {
    matches!(
        vk,
        0x21..=0x28 // pageup, pagedown, end, home, arrows
            | 0x2C..=0x2E // printscreen, insert, delete
            | 0x5B..=0x5D // lwin, rwin, apps
            | 0xA3 // rctrl
            | 0xA5 // ralt
    )
}

/// Resolves all 34 Skydive `SYMBOLIC_HOTKEYS` into platform-specific chord key lists.
pub fn resolve_symbolic_hotkey(name: &str, platform: Platform) -> Option<Vec<String>> {
    let key = name.trim().to_ascii_lowercase();
    let chord: &[&str] = match (platform, key.as_str()) {
        // 1. spotlight
        (Platform::Windows, "spotlight") => &["win", "s"],
        (Platform::Macos, "spotlight") => &["cmd", "space"],
        // 2. space_left
        (Platform::Windows, "space_left") => &["ctrl", "win", "left"],
        (Platform::Macos, "space_left") => &["ctrl", "left"],
        // 3. space_right
        (Platform::Windows, "space_right") => &["ctrl", "win", "right"],
        (Platform::Macos, "space_right") => &["ctrl", "right"],
        // 4. mission_control
        (Platform::Windows, "mission_control") => &["win", "tab"],
        (Platform::Macos, "mission_control") => &["ctrl", "up"],
        // 5. app_expose
        (Platform::Windows, "app_expose") => &["win", "tab"],
        (Platform::Macos, "app_expose") => &["ctrl", "down"],
        // 6. show_desktop
        (Platform::Windows, "show_desktop") => &["win", "d"],
        (Platform::Macos, "show_desktop") => &["f11"],
        // 7. launchpad
        (Platform::Windows, "launchpad") => &["win"],
        (Platform::Macos, "launchpad") => &["f4"],
        // 8. screenshot_full
        (Platform::Windows, "screenshot_full") => &["win", "printscreen"],
        (Platform::Macos, "screenshot_full") => &["cmd", "shift", "3"],
        // 9. screenshot_selection
        (Platform::Windows, "screenshot_selection") => &["win", "shift", "s"],
        (Platform::Macos, "screenshot_selection") => &["cmd", "shift", "4"],
        // 10. screenshot_window
        (Platform::Windows, "screenshot_window") => &["alt", "printscreen"],
        (Platform::Macos, "screenshot_window") => &["cmd", "shift", "5"],
        // 11. lock_screen
        (Platform::Windows, "lock_screen") => &["win", "l"],
        (Platform::Macos, "lock_screen") => &["ctrl", "cmd", "q"],
        // 12. force_quit
        (Platform::Windows, "force_quit") => &["ctrl", "shift", "escape"],
        (Platform::Macos, "force_quit") => &["cmd", "option", "escape"],
        // 13. app_switcher
        (Platform::Windows, "app_switcher") => &["alt", "tab"],
        (Platform::Macos, "app_switcher") => &["cmd", "tab"],
        // 14. app_switcher_prev
        (Platform::Windows, "app_switcher_prev") => &["alt", "shift", "tab"],
        (Platform::Macos, "app_switcher_prev") => &["cmd", "shift", "tab"],
        // 15. window_cycle
        (Platform::Windows, "window_cycle") => &["alt", "escape"],
        (Platform::Macos, "window_cycle") => &["cmd", "`"],
        // 16. minimize_window
        (Platform::Windows, "minimize_window") => &["win", "down"],
        (Platform::Macos, "minimize_window") => &["cmd", "m"],
        // 17. close_window
        (Platform::Windows, "close_window") => &["alt", "f4"],
        (Platform::Macos, "close_window") => &["cmd", "w"],
        // 18. quit_app
        (Platform::Windows, "quit_app") => &["alt", "f4"],
        (Platform::Macos, "quit_app") => &["cmd", "q"],
        // 19. hide_app
        (Platform::Windows, "hide_app") => &["win", "down"],
        (Platform::Macos, "hide_app") => &["cmd", "h"],
        // 20. fullscreen_toggle
        (Platform::Windows, "fullscreen_toggle") => &["f11"],
        (Platform::Macos, "fullscreen_toggle") => &["ctrl", "cmd", "f"],
        // 21. new_tab
        (Platform::Windows, "new_tab") => &["ctrl", "t"],
        (Platform::Macos, "new_tab") => &["cmd", "t"],
        // 22. close_tab
        (Platform::Windows, "close_tab") => &["ctrl", "w"],
        (Platform::Macos, "close_tab") => &["cmd", "w"],
        // 23. next_tab
        (Platform::Windows, "next_tab") => &["ctrl", "tab"],
        (Platform::Macos, "next_tab") => &["ctrl", "tab"],
        // 24. prev_tab
        (Platform::Windows, "prev_tab") => &["ctrl", "shift", "tab"],
        (Platform::Macos, "prev_tab") => &["ctrl", "shift", "tab"],
        // 25. reopen_tab
        (Platform::Windows, "reopen_tab") => &["ctrl", "shift", "t"],
        (Platform::Macos, "reopen_tab") => &["cmd", "shift", "t"],
        // 26. copy
        (Platform::Windows, "copy") => &["ctrl", "c"],
        (Platform::Macos, "copy") => &["cmd", "c"],
        // 27. cut
        (Platform::Windows, "cut") => &["ctrl", "x"],
        (Platform::Macos, "cut") => &["cmd", "x"],
        // 28. paste
        (Platform::Windows, "paste") => &["ctrl", "v"],
        (Platform::Macos, "paste") => &["cmd", "v"],
        // 29. undo
        (Platform::Windows, "undo") => &["ctrl", "z"],
        (Platform::Macos, "undo") => &["cmd", "z"],
        // 30. redo
        (Platform::Windows, "redo") => &["ctrl", "shift", "z"],
        (Platform::Macos, "redo") => &["cmd", "shift", "z"],
        // 31. select_all
        (Platform::Windows, "select_all") => &["ctrl", "a"],
        (Platform::Macos, "select_all") => &["cmd", "a"],
        // 32. find
        (Platform::Windows, "find") => &["ctrl", "f"],
        (Platform::Macos, "find") => &["cmd", "f"],
        // 33. zoom_in
        (Platform::Windows, "zoom_in") => &["ctrl", "="],
        (Platform::Macos, "zoom_in") => &["cmd", "="],
        // 34. zoom_out
        (Platform::Windows, "zoom_out") => &["ctrl", "-"],
        (Platform::Macos, "zoom_out") => &["cmd", "-"],
        _ => return None,
    };
    Some(chord.iter().map(|s| (*s).to_string()).collect())
}

/// Resolve the entire key sequence before touching the keyboard.
pub fn resolve_hotkey(name: &str, platform: Platform) -> Option<Vec<String>> {
    if let Some(keys) = resolve_symbolic_hotkey(name, platform) {
        return Some(keys);
    }
    let literal = name.trim();
    let keys: Vec<String> = if literal == "+" {
        vec!["plus".into()]
    } else if let Some(mods) = literal.strip_suffix("++") {
        mods.split('+')
            .map(normalize_key_name)
            .chain(std::iter::once("plus".into()))
            .collect()
    } else {
        literal.split('+').map(normalize_key_name).collect()
    };
    let mut seen = Vec::new();
    for key in &keys {
        let vk = key_name_to_vk(key)?;
        if seen.contains(&vk) {
            return None;
        }
        seen.push(vk);
    }
    Some(keys)
}

/// Real Win32 `SendInput` backend tagging every injected event with `SKYDIVE_INPUT_MAGIC`.
/// Supports `Win32SendInput` (absolute virtual desktop), `PointerLockRelative` (relative
/// `MOUSEEVENTF_MOVE`), and `RawHidEmulated` (uncoalesced relative deltas).
pub struct Win32InputBackend {
    kind: PointerBackendKind,
    angle_deg: Mutex<f64>,
    #[cfg(windows)]
    rel_remainder: Mutex<(f64, f64)>,
    secure_input_override: AtomicBool,
}

impl Default for Win32InputBackend {
    fn default() -> Self {
        Self::new(PointerBackendKind::Win32SendInput)
    }
}

impl Win32InputBackend {
    pub fn new(kind: PointerBackendKind) -> Self {
        Self {
            kind,
            angle_deg: Mutex::new(0.0),
            #[cfg(windows)]
            rel_remainder: Mutex::new((0.0, 0.0)),
            secure_input_override: AtomicBool::new(false),
        }
    }

    /// Allows external secure-field monitors (e.g. UI Automation password detection)
    /// to toggle degraded secure-input routing.
    pub fn set_secure_input_active(&self, active: bool) {
        self.secure_input_override.store(active, Ordering::Release);
    }

    pub fn angle(&self) -> f64 {
        *self.angle_deg.lock()
    }

    #[cfg(windows)]
    fn quantize_relative(&self, dx: f64, dy: f64) -> (i32, i32) {
        let mut rem = self.rel_remainder.lock();
        let tx = dx + rem.0;
        let ty = dy + rem.1;
        let ix = tx.trunc();
        let iy = ty.trunc();
        rem.0 = tx - ix;
        rem.1 = ty - iy;
        (ix as i32, iy as i32)
    }
}

#[cfg(windows)]
mod win32_impl {
    use super::*;
    use skydive_protocol::SKYDIVE_INPUT_MAGIC;
    use std::mem::size_of;
    use windows::Win32::Foundation::POINT;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBDINPUT, KEYBD_EVENT_FLAGS,
        KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, MOUSEEVENTF_ABSOLUTE,
        MOUSEEVENTF_HWHEEL, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEDOWN,
        MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_MOVE, MOUSEEVENTF_MOVE_NOCOALESCE, MOUSEEVENTF_RIGHTDOWN,
        MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_VIRTUALDESK, MOUSEEVENTF_WHEEL, MOUSEINPUT,
        MOUSE_EVENT_FLAGS, VIRTUAL_KEY,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        GetCursorPos, GetForegroundWindow, GetSystemMetrics, SM_CXVIRTUALSCREEN,
        SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
    };

    fn send_inputs(inputs: &[INPUT]) -> Result<(), InputError> {
        if inputs.is_empty() {
            return Ok(());
        }
        let sent = unsafe { SendInput(inputs, size_of::<INPUT>() as i32) };
        if sent as usize != inputs.len() {
            return Err(InputError::BackendError(format!(
                "SendInput sent {sent} of {} events",
                inputs.len()
            )));
        }
        Ok(())
    }

    fn mouse_input(dx: i32, dy: i32, mouse_data: u32, flags: MOUSE_EVENT_FLAGS) -> INPUT {
        INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx,
                    dy,
                    mouseData: mouse_data,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: SKYDIVE_INPUT_MAGIC,
                },
            },
        }
    }

    fn key_input(vk: u16, scan: u16, flags: KEYBD_EVENT_FLAGS) -> INPUT {
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: VIRTUAL_KEY(vk),
                    wScan: scan,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: SKYDIVE_INPUT_MAGIC,
                },
            },
        }
    }

    fn virtual_desktop_normalize(x: f64, y: f64) -> (i32, i32) {
        let vx = unsafe { GetSystemMetrics(SM_XVIRTUALSCREEN) } as f64;
        let vy = unsafe { GetSystemMetrics(SM_YVIRTUALSCREEN) } as f64;
        let vw = unsafe { GetSystemMetrics(SM_CXVIRTUALSCREEN) }.max(1) as f64;
        let vh = unsafe { GetSystemMetrics(SM_CYVIRTUALSCREEN) }.max(1) as f64;

        let nx = (((x - vx) * 65535.0) / (vw - 1.0).max(1.0))
            .round()
            .clamp(0.0, 65535.0) as i32;
        let ny = (((y - vy) * 65535.0) / (vh - 1.0).max(1.0))
            .round()
            .clamp(0.0, 65535.0) as i32;
        (nx, ny)
    }

    fn button_flags(button: MouseButton) -> (MOUSE_EVENT_FLAGS, MOUSE_EVENT_FLAGS) {
        match button {
            MouseButton::Left => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
            MouseButton::Right => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
            MouseButton::Middle => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
        }
    }

    fn vk_flags(vk: u16, key_up: bool) -> KEYBD_EVENT_FLAGS {
        let mut flags = KEYBD_EVENT_FLAGS(0);
        if is_extended_vk(vk) {
            flags |= KEYEVENTF_EXTENDEDKEY;
        }
        if key_up {
            flags |= KEYEVENTF_KEYUP;
        }
        flags
    }

    impl InputBackend for Win32InputBackend {
        fn move_pointer(&self, x: f64, y: f64) -> Result<(), InputError> {
            match self.kind {
                PointerBackendKind::Win32SendInput => {
                    let (nx, ny) = virtual_desktop_normalize(x, y);
                    let input = mouse_input(
                        nx,
                        ny,
                        0,
                        MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                    );
                    send_inputs(&[input])
                }
                PointerBackendKind::PointerLockRelative | PointerBackendKind::RawHidEmulated => {
                    let (cx, cy) = self.cursor_pos();
                    self.move_relative(x - cx, y - cy)
                }
                PointerBackendKind::Simulated => Ok(()),
            }
        }

        fn move_relative(&self, dx: f64, dy: f64) -> Result<(), InputError> {
            if self.kind == PointerBackendKind::Simulated {
                return Ok(());
            }
            let (ix, iy) = self.quantize_relative(dx, dy);
            if ix == 0 && iy == 0 {
                return Ok(());
            }
            let flags = match self.kind {
                PointerBackendKind::RawHidEmulated => {
                    MOUSEEVENTF_MOVE | MOUSEEVENTF_MOVE_NOCOALESCE
                }
                _ => MOUSEEVENTF_MOVE,
            };
            send_inputs(&[mouse_input(ix, iy, 0, flags)])
        }

        fn mouse_down(&self, button: MouseButton) -> Result<(), InputError> {
            if self.kind == PointerBackendKind::Simulated {
                return Ok(());
            }
            let (down, _) = button_flags(button);
            send_inputs(&[mouse_input(0, 0, 0, down)])
        }

        fn mouse_up(&self, button: MouseButton) -> Result<(), InputError> {
            if self.kind == PointerBackendKind::Simulated {
                return Ok(());
            }
            let (_, up) = button_flags(button);
            send_inputs(&[mouse_input(0, 0, 0, up)])
        }

        fn click(&self, button: MouseButton, count: u32) -> Result<(), InputError> {
            if self.kind == PointerBackendKind::Simulated {
                return Ok(());
            }
            let (down, up) = button_flags(button);
            let n = count.max(1) as usize;
            let mut inputs = Vec::with_capacity(n * 2);
            for _ in 0..n {
                inputs.push(mouse_input(0, 0, 0, down));
                inputs.push(mouse_input(0, 0, 0, up));
            }
            send_inputs(&inputs)
        }

        fn scroll(&self, dx: i32, dy: i32) -> Result<(), InputError> {
            if self.kind == PointerBackendKind::Simulated {
                return Ok(());
            }
            let mut inputs = Vec::with_capacity(2);
            if dy != 0 {
                inputs.push(mouse_input(0, 0, dy as u32, MOUSEEVENTF_WHEEL));
            }
            if dx != 0 {
                inputs.push(mouse_input(0, 0, dx as u32, MOUSEEVENTF_HWHEEL));
            }
            send_inputs(&inputs)
        }

        fn key_down(&self, key: &str) -> Result<(), InputError> {
            if self.kind == PointerBackendKind::Simulated {
                return Ok(());
            }
            let vk = key_name_to_vk(key).ok_or_else(|| InputError::UnknownKey(key.to_string()))?;
            send_inputs(&[key_input(vk, 0, vk_flags(vk, false))])
        }

        fn key_up(&self, key: &str) -> Result<(), InputError> {
            if self.kind == PointerBackendKind::Simulated {
                return Ok(());
            }
            let vk = key_name_to_vk(key).ok_or_else(|| InputError::UnknownKey(key.to_string()))?;
            send_inputs(&[key_input(vk, 0, vk_flags(vk, true))])
        }

        fn press_key(&self, key: &str) -> Result<(), InputError> {
            if self.kind == PointerBackendKind::Simulated {
                return Ok(());
            }
            let vk = key_name_to_vk(key).ok_or_else(|| InputError::UnknownKey(key.to_string()))?;
            send_inputs(&[
                key_input(vk, 0, vk_flags(vk, false)),
                key_input(vk, 0, vk_flags(vk, true)),
            ])
        }

        fn type_char(&self, ch: char) -> Result<(), InputError> {
            if self.kind == PointerBackendKind::Simulated {
                return Ok(());
            }
            let mut buf = [0u16; 2];
            let units = ch.encode_utf16(&mut buf);
            let mut inputs = Vec::with_capacity(units.len() * 2);
            for &unit in units.iter() {
                inputs.push(key_input(0, unit, KEYEVENTF_UNICODE));
                inputs.push(key_input(0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP));
            }
            send_inputs(&inputs)
        }

        fn rotate_angle(&self, degrees: f64) -> Result<(), InputError> {
            let delta = {
                let mut current = self.angle_deg.lock();
                let d = degrees - *current;
                *current = degrees;
                d
            };
            if delta.abs() > f64::EPSILON {
                self.move_relative(delta, 0.0)?;
            }
            Ok(())
        }

        fn cursor_pos(&self) -> (f64, f64) {
            let mut pt = POINT::default();
            if unsafe { GetCursorPos(&mut pt) }.is_ok() {
                (pt.x as f64, pt.y as f64)
            } else {
                (0.0, 0.0)
            }
        }

        fn is_secure_input_active(&self) -> bool {
            if self.secure_input_override.load(Ordering::Acquire) {
                return true;
            }
            // On Winlogon / UAC secure desktops, GetForegroundWindow returns NULL.
            let hwnd = unsafe { GetForegroundWindow() };
            hwnd.0.is_null()
        }

        fn backend_kind(&self) -> PointerBackendKind {
            self.kind
        }
    }
}

#[cfg(not(windows))]
mod non_win32_impl {
    use super::*;

    impl InputBackend for Win32InputBackend {
        fn move_pointer(&self, _x: f64, _y: f64) -> Result<(), InputError> {
            Err(InputError::BackendError(
                "Win32InputBackend is only available on Windows".into(),
            ))
        }
        fn move_relative(&self, _dx: f64, _dy: f64) -> Result<(), InputError> {
            Err(InputError::BackendError(
                "Win32InputBackend is only available on Windows".into(),
            ))
        }
        fn mouse_down(&self, _button: MouseButton) -> Result<(), InputError> {
            Err(InputError::BackendError(
                "Win32InputBackend is only available on Windows".into(),
            ))
        }
        fn mouse_up(&self, _button: MouseButton) -> Result<(), InputError> {
            Err(InputError::BackendError(
                "Win32InputBackend is only available on Windows".into(),
            ))
        }
        fn click(&self, _button: MouseButton, _count: u32) -> Result<(), InputError> {
            Err(InputError::BackendError(
                "Win32InputBackend is only available on Windows".into(),
            ))
        }
        fn scroll(&self, _dx: i32, _dy: i32) -> Result<(), InputError> {
            Err(InputError::BackendError(
                "Win32InputBackend is only available on Windows".into(),
            ))
        }
        fn key_down(&self, _key: &str) -> Result<(), InputError> {
            Err(InputError::BackendError(
                "Win32InputBackend is only available on Windows".into(),
            ))
        }
        fn key_up(&self, _key: &str) -> Result<(), InputError> {
            Err(InputError::BackendError(
                "Win32InputBackend is only available on Windows".into(),
            ))
        }
        fn press_key(&self, _key: &str) -> Result<(), InputError> {
            Err(InputError::BackendError(
                "Win32InputBackend is only available on Windows".into(),
            ))
        }
        fn type_char(&self, _ch: char) -> Result<(), InputError> {
            Err(InputError::BackendError(
                "Win32InputBackend is only available on Windows".into(),
            ))
        }
        fn rotate_angle(&self, _degrees: f64) -> Result<(), InputError> {
            Err(InputError::BackendError(
                "Win32InputBackend is only available on Windows".into(),
            ))
        }
        fn cursor_pos(&self) -> (f64, f64) {
            (0.0, 0.0)
        }
        fn is_secure_input_active(&self) -> bool {
            self.secure_input_override.load(Ordering::Acquire)
        }
        fn backend_kind(&self) -> PointerBackendKind {
            self.kind
        }
    }
}

#[derive(Debug, Default)]
struct SimulatedState {
    cursor: (f64, f64),
    angle_deg: f64,
    held_keys: Vec<String>,
    held_buttons: Vec<MouseButton>,
    secure_input: bool,
    events: Vec<InputEventRecord>,
}

/// Thread-safe recording backend for deterministic tests and dry-run mode.
#[derive(Debug, Default)]
pub struct SimulatedInputBackend {
    state: Mutex<SimulatedState>,
}

impl SimulatedInputBackend {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_cursor(x: f64, y: f64) -> Self {
        Self {
            state: Mutex::new(SimulatedState {
                cursor: (x, y),
                ..Default::default()
            }),
        }
    }

    pub fn set_secure_input_active(&self, active: bool) {
        self.state.lock().secure_input = active;
    }

    pub fn events(&self) -> Vec<InputEventRecord> {
        self.state.lock().events.clone()
    }

    pub fn take_events(&self) -> Vec<InputEventRecord> {
        std::mem::take(&mut self.state.lock().events)
    }

    pub fn clear_events(&self) {
        self.state.lock().events.clear();
    }

    pub fn held_keys(&self) -> Vec<String> {
        self.state.lock().held_keys.clone()
    }

    pub fn held_buttons(&self) -> Vec<MouseButton> {
        self.state.lock().held_buttons.clone()
    }

    pub fn angle(&self) -> f64 {
        self.state.lock().angle_deg
    }

    pub fn typed_text(&self) -> String {
        self.state
            .lock()
            .events
            .iter()
            .filter_map(|e| match e {
                InputEventRecord::TypeChar { ch } => Some(*ch),
                _ => None,
            })
            .collect()
    }
}

impl InputBackend for SimulatedInputBackend {
    fn move_pointer(&self, x: f64, y: f64) -> Result<(), InputError> {
        let mut s = self.state.lock();
        s.cursor = (x, y);
        s.events.push(InputEventRecord::MovePointer { x, y });
        Ok(())
    }

    fn move_relative(&self, dx: f64, dy: f64) -> Result<(), InputError> {
        let mut s = self.state.lock();
        s.cursor.0 += dx;
        s.cursor.1 += dy;
        s.events.push(InputEventRecord::MoveRelative { dx, dy });
        Ok(())
    }

    fn mouse_down(&self, button: MouseButton) -> Result<(), InputError> {
        let mut s = self.state.lock();
        if !s.held_buttons.contains(&button) {
            s.held_buttons.push(button);
        }
        s.events.push(InputEventRecord::MouseDown { button });
        Ok(())
    }

    fn mouse_up(&self, button: MouseButton) -> Result<(), InputError> {
        let mut s = self.state.lock();
        s.held_buttons.retain(|b| *b != button);
        s.events.push(InputEventRecord::MouseUp { button });
        Ok(())
    }

    fn click(&self, button: MouseButton, count: u32) -> Result<(), InputError> {
        let mut s = self.state.lock();
        s.events.push(InputEventRecord::Click {
            button,
            count: count.max(1),
        });
        Ok(())
    }

    fn scroll(&self, dx: i32, dy: i32) -> Result<(), InputError> {
        let mut s = self.state.lock();
        s.events.push(InputEventRecord::Scroll { dx, dy });
        Ok(())
    }

    fn key_down(&self, key: &str) -> Result<(), InputError> {
        if key_name_to_vk(key).is_none() {
            return Err(InputError::UnknownKey(key.to_string()));
        }
        let norm = normalize_key_name(key);
        let mut s = self.state.lock();
        if !s.held_keys.contains(&norm) {
            s.held_keys.push(norm.clone());
        }
        s.events.push(InputEventRecord::KeyDown { key: norm });
        Ok(())
    }

    fn key_up(&self, key: &str) -> Result<(), InputError> {
        if key_name_to_vk(key).is_none() {
            return Err(InputError::UnknownKey(key.to_string()));
        }
        let norm = normalize_key_name(key);
        let mut s = self.state.lock();
        s.held_keys.retain(|k| k != &norm);
        s.events.push(InputEventRecord::KeyUp { key: norm });
        Ok(())
    }

    fn press_key(&self, key: &str) -> Result<(), InputError> {
        if key_name_to_vk(key).is_none() {
            return Err(InputError::UnknownKey(key.to_string()));
        }
        let norm = normalize_key_name(key);
        let mut s = self.state.lock();
        s.events.push(InputEventRecord::PressKey { key: norm });
        Ok(())
    }

    fn type_char(&self, ch: char) -> Result<(), InputError> {
        let mut s = self.state.lock();
        s.events.push(InputEventRecord::TypeChar { ch });
        Ok(())
    }

    fn rotate_angle(&self, degrees: f64) -> Result<(), InputError> {
        let mut s = self.state.lock();
        s.angle_deg = degrees;
        s.events.push(InputEventRecord::RotateAngle { degrees });
        Ok(())
    }

    fn cursor_pos(&self) -> (f64, f64) {
        self.state.lock().cursor
    }

    fn is_secure_input_active(&self) -> bool {
        self.state.lock().secure_input
    }

    fn backend_kind(&self) -> PointerBackendKind {
        PointerBackendKind::Simulated
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skydive_protocol::SYMBOLIC_HOTKEYS;

    #[test]
    fn all_34_symbolic_hotkeys_resolve_on_both_platforms() {
        assert_eq!(SYMBOLIC_HOTKEYS.len(), 34);
        for name in SYMBOLIC_HOTKEYS {
            for platform in [Platform::Windows, Platform::Macos] {
                let chord = resolve_symbolic_hotkey(name, platform)
                    .unwrap_or_else(|| panic!("missing hotkey {name} for {platform:?}"));
                assert!(!chord.is_empty(), "empty chord for {name} on {platform:?}");
                for key in &chord {
                    assert!(
                        key_name_to_vk(key).is_some(),
                        "unmapped key '{key}' in hotkey '{name}' on {platform:?}"
                    );
                }
            }
        }
        assert!(resolve_symbolic_hotkey("does_not_exist", Platform::Windows).is_none());
    }

    #[test]
    fn simulated_backend_tracks_state_and_records_events() {
        let backend = SimulatedInputBackend::with_cursor(10.0, 20.0);
        backend.move_pointer(100.0, 200.0).unwrap();
        backend.move_relative(-5.0, 15.0).unwrap();
        assert_eq!(backend.cursor_pos(), (95.0, 215.0));

        backend.mouse_down(MouseButton::Right).unwrap();
        backend.key_down("Ctrl").unwrap();
        assert_eq!(backend.held_buttons(), vec![MouseButton::Right]);
        assert_eq!(backend.held_keys(), vec!["ctrl"]);

        backend.mouse_up(MouseButton::Right).unwrap();
        backend.key_up("ctrl").unwrap();
        assert!(backend.held_buttons().is_empty());
        assert!(backend.held_keys().is_empty());

        backend.type_char('a').unwrap();
        backend.type_char('b').unwrap();
        assert_eq!(backend.typed_text(), "ab");

        assert!(!backend.is_secure_input_active());
        backend.set_secure_input_active(true);
        assert!(backend.is_secure_input_active());
    }

    #[test]
    fn vk_table_covers_function_keys_modifiers_and_punctuation() {
        for i in 1..=20 {
            let name = format!("f{i}");
            assert!(key_name_to_vk(&name).is_some(), "missing {name}");
        }
        for key in [
            "ctrl",
            "alt",
            "shift",
            "win",
            "cmd",
            "enter",
            "tab",
            "escape",
            "backspace",
            "delete",
            "up",
            "down",
            "left",
            "right",
            "home",
            "end",
            "pageup",
            "pagedown",
        ] {
            assert!(key_name_to_vk(key).is_some(), "missing {key}");
        }
        assert!(key_name_to_vk("unknown_key_xyz").is_none());
    }
}
