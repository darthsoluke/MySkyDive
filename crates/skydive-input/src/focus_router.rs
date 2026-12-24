use crate::backend::InputBackend;
use crate::interruption::is_agent_event;
use serde::{Deserialize, Serialize};
use skydive_protocol::{ClientEvent, InputSource};
use uuid::Uuid;

/// Focus routing operating mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocusMode {
    /// Normal mode: real OS focus remains on the target app while human physical
    /// keystrokes are intercepted into the non-activated virtual composer buffer.
    ReverseVirtual,
    /// Degraded mode when OS secure input / password entry is active: keyboard hooks
    /// stand down so sensitive input is never intercepted, falling back to targeted
    /// PID/window routing.
    BorrowedForSecureInput,
}

/// Target window metadata for fallback PID/window routing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetWindow {
    pub pid: u32,
    pub hwnd: Option<isize>,
    pub title: Option<String>,
}

/// Logical key actions supported by the virtual non-activated composer buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComposerKey {
    Char(char),
    Backspace,
    Delete,
    Left,
    Right,
    Home,
    End,
    Submit,
    Cancel,
}

/// UTF-8 safe editing buffer backing Skydive's non-activated virtual composer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ComposerBuffer {
    text: String,
    cursor_chars: usize,
}

impl ComposerBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn cursor(&self) -> usize {
        self.cursor_chars
    }

    pub fn char_len(&self) -> usize {
        self.text.chars().count()
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    fn byte_index_at(&self, char_idx: usize) -> usize {
        self.text
            .char_indices()
            .nth(char_idx)
            .map(|(idx, _)| idx)
            .unwrap_or(self.text.len())
    }

    pub fn insert_char(&mut self, ch: char) {
        let byte_idx = self.byte_index_at(self.cursor_chars);
        self.text.insert(byte_idx, ch);
        self.cursor_chars += 1;
    }

    pub fn insert_str(&mut self, s: &str) {
        for ch in s.chars() {
            self.insert_char(ch);
        }
    }

    pub fn backspace(&mut self) -> Option<char> {
        if self.cursor_chars == 0 {
            return None;
        }
        self.cursor_chars -= 1;
        let byte_idx = self.byte_index_at(self.cursor_chars);
        Some(self.text.remove(byte_idx))
    }

    pub fn delete(&mut self) -> Option<char> {
        if self.cursor_chars >= self.char_len() {
            return None;
        }
        let byte_idx = self.byte_index_at(self.cursor_chars);
        Some(self.text.remove(byte_idx))
    }

    pub fn move_left(&mut self) -> bool {
        if self.cursor_chars == 0 {
            return false;
        }
        self.cursor_chars -= 1;
        true
    }

    pub fn move_right(&mut self) -> bool {
        if self.cursor_chars >= self.char_len() {
            return false;
        }
        self.cursor_chars += 1;
        true
    }

    pub fn move_home(&mut self) {
        self.cursor_chars = 0;
    }

    pub fn move_end(&mut self) {
        self.cursor_chars = self.char_len();
    }

    pub fn submit(&mut self) -> String {
        self.cursor_chars = 0;
        std::mem::take(&mut self.text)
    }

    pub fn cancel(&mut self) -> String {
        self.cursor_chars = 0;
        std::mem::take(&mut self.text)
    }
}

/// Outcome of routing a physical keyboard event through `ReverseVirtualFocusRouter`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FocusRouteOutcome {
    RoutedToComposer { key: ComposerKey },
    Submitted(String),
    Cancelled(String),
    PassedThroughToTarget {
        target_pid: Option<u32>,
        target_hwnd: Option<isize>,
    },
    IgnoredAgentEvent,
}

/// Implements Skydive's reverse virtual focus routing with automatic secure-input fallback.
#[derive(Debug, Clone)]
pub struct ReverseVirtualFocusRouter {
    target: Option<TargetWindow>,
    secure_input_active: bool,
    mode: FocusMode,
    composer: ComposerBuffer,
}

impl Default for ReverseVirtualFocusRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl ReverseVirtualFocusRouter {
    pub fn new() -> Self {
        Self {
            target: None,
            secure_input_active: false,
            mode: FocusMode::ReverseVirtual,
            composer: ComposerBuffer::new(),
        }
    }

    pub fn set_target(&mut self, target: Option<TargetWindow>) {
        self.target = target;
    }

    pub fn target(&self) -> Option<&TargetWindow> {
        self.target.as_ref()
    }

    pub fn mode(&self) -> FocusMode {
        self.mode
    }

    pub fn is_secure_input_active(&self) -> bool {
        self.secure_input_active
    }

    /// True only when safe to intercept human physical keystrokes into the virtual composer.
    pub fn should_intercept_physical_keyboard(&self) -> bool {
        self.mode == FocusMode::ReverseVirtual
    }

    /// Updates secure-input state, cleanly transitioning between `ReverseVirtual`
    /// and `BorrowedForSecureInput`.
    pub fn set_secure_input_active(&mut self, active: bool) -> FocusMode {
        self.secure_input_active = active;
        self.mode = if active {
            FocusMode::BorrowedForSecureInput
        } else {
            FocusMode::ReverseVirtual
        };
        self.mode
    }

    /// Synchronizes secure-input state from the active `InputBackend`.
    pub fn sync_from_backend(&mut self, backend: &dyn InputBackend) -> FocusMode {
        self.set_secure_input_active(backend.is_secure_input_active())
    }

    pub fn composer(&self) -> &ComposerBuffer {
        &self.composer
    }

    pub fn composer_mut(&mut self) -> &mut ComposerBuffer {
        &mut self.composer
    }

    /// Routes an incoming key event:
    /// - Agent-tagged events are always ignored so AI typing never enters the composer.
    /// - Under `BorrowedForSecureInput`, events pass directly to the target PID/window.
    /// - Under `ReverseVirtual`, events edit/submit/cancel the virtual composer buffer.
    pub fn route_physical_key(
        &mut self,
        key: ComposerKey,
        dw_extra_info: usize,
    ) -> FocusRouteOutcome {
        if is_agent_event(dw_extra_info) {
            return FocusRouteOutcome::IgnoredAgentEvent;
        }

        if self.mode == FocusMode::BorrowedForSecureInput {
            return FocusRouteOutcome::PassedThroughToTarget {
                target_pid: self.target.as_ref().map(|t| t.pid),
                target_hwnd: self.target.as_ref().and_then(|t| t.hwnd),
            };
        }

        match key {
            ComposerKey::Char(ch) => {
                self.composer.insert_char(ch);
                FocusRouteOutcome::RoutedToComposer {
                    key: ComposerKey::Char(ch),
                }
            }
            ComposerKey::Backspace => {
                self.composer.backspace();
                FocusRouteOutcome::RoutedToComposer {
                    key: ComposerKey::Backspace,
                }
            }
            ComposerKey::Delete => {
                self.composer.delete();
                FocusRouteOutcome::RoutedToComposer {
                    key: ComposerKey::Delete,
                }
            }
            ComposerKey::Left => {
                self.composer.move_left();
                FocusRouteOutcome::RoutedToComposer {
                    key: ComposerKey::Left,
                }
            }
            ComposerKey::Right => {
                self.composer.move_right();
                FocusRouteOutcome::RoutedToComposer {
                    key: ComposerKey::Right,
                }
            }
            ComposerKey::Home => {
                self.composer.move_home();
                FocusRouteOutcome::RoutedToComposer {
                    key: ComposerKey::Home,
                }
            }
            ComposerKey::End => {
                self.composer.move_end();
                FocusRouteOutcome::RoutedToComposer {
                    key: ComposerKey::End,
                }
            }
            ComposerKey::Submit => FocusRouteOutcome::Submitted(self.composer.submit()),
            ComposerKey::Cancel => FocusRouteOutcome::Cancelled(self.composer.cancel()),
        }
    }

    /// Helper converting submitted composer text into a wire `input.text.append` event.
    pub fn build_text_append_event(text: String, submission_id: Option<String>) -> ClientEvent {
        ClientEvent::InputTextAppend {
            event_id: format!("in_{}", Uuid::new_v4().simple()),
            text,
            source: InputSource::Typed,
            submission_id,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::SimulatedInputBackend;
    use skydive_protocol::SKYDIVE_INPUT_MAGIC;

    #[test]
    fn composer_buffer_supports_full_editing_and_utf8() {
        let mut buf = ComposerBuffer::new();
        buf.insert_str("hllo");
        buf.move_left();
        buf.move_left();
        buf.move_left();
        buf.insert_char('é');
        assert_eq!(buf.text(), "héllo");
        buf.move_end();
        buf.insert_char('!');
        assert_eq!(buf.backspace(), Some('!'));
        buf.move_home();
        assert_eq!(buf.delete(), Some('h'));
        assert_eq!(buf.text(), "éllo");
        assert_eq!(buf.submit(), "éllo");
        assert!(buf.is_empty());
        assert_eq!(buf.cursor(), 0);

        buf.insert_str("abort");
        assert_eq!(buf.cancel(), "abort");
        assert!(buf.is_empty());
    }

    #[test]
    fn router_intercepts_in_normal_mode_and_passes_through_during_secure_input() {
        let backend = SimulatedInputBackend::new();
        let mut router = ReverseVirtualFocusRouter::new();
        router.set_target(Some(TargetWindow {
            pid: 4242,
            hwnd: Some(0x1234),
            title: Some("Browser".into()),
        }));

        assert_eq!(router.sync_from_backend(&backend), FocusMode::ReverseVirtual);
        assert!(router.should_intercept_physical_keyboard());

        // Agent-injected events never pollute the composer buffer.
        assert_eq!(
            router.route_physical_key(ComposerKey::Char('X'), SKYDIVE_INPUT_MAGIC),
            FocusRouteOutcome::IgnoredAgentEvent
        );
        assert!(router.composer().is_empty());

        // Human keystrokes go to virtual composer while real OS focus stays on target app.
        for ch in ['h', 'i'] {
            assert_eq!(
                router.route_physical_key(ComposerKey::Char(ch), 0),
                FocusRouteOutcome::RoutedToComposer {
                    key: ComposerKey::Char(ch)
                }
            );
        }
        assert_eq!(
            router.route_physical_key(ComposerKey::Submit, 0),
            FocusRouteOutcome::Submitted("hi".into())
        );

        // Secure input flips to BorrowedForSecureInput and never intercepts passwords.
        backend.set_secure_input_active(true);
        assert_eq!(
            router.sync_from_backend(&backend),
            FocusMode::BorrowedForSecureInput
        );
        assert!(!router.should_intercept_physical_keyboard());
        assert_eq!(
            router.route_physical_key(ComposerKey::Char('p'), 0),
            FocusRouteOutcome::PassedThroughToTarget {
                target_pid: Some(4242),
                target_hwnd: Some(0x1234),
            }
        );
        assert!(router.composer().is_empty());
    }
}
