//! Observe input on a dedicated message pump. Never suppress input or collect key contents.
use crate::{is_agent_event, InputError, InterruptChannel};
use std::{cell::RefCell, sync::mpsc, thread};
use windows::Win32::{
    Foundation::{LPARAM, LRESULT, WPARAM},
    System::Threading::GetCurrentThreadId,
    UI::WindowsAndMessaging::*,
};

type Listener = Box<dyn Fn(InterruptChannel, bool) + Send>;
thread_local! { static LISTENER: RefCell<Option<Listener>> = RefCell::new(None); }

unsafe extern "system" fn mouse(code: i32, w: WPARAM, l: LPARAM) -> LRESULT {
    if code == HC_ACTION as i32 && !is_agent_event((*(l.0 as *const MSLLHOOKSTRUCT)).dwExtraInfo) {
        let channel = if w.0 as u32 == WM_MOUSEMOVE {
            InterruptChannel::Pointer
        } else {
            InterruptChannel::Click
        };
        LISTENER.with_borrow(|f| {
            if let Some(f) = f {
                f(channel, false)
            }
        });
    }
    CallNextHookEx(None, code, w, l)
}

unsafe extern "system" fn keyboard(code: i32, w: WPARAM, l: LPARAM) -> LRESULT {
    if code == HC_ACTION as i32 && matches!(w.0 as u32, WM_KEYDOWN | WM_SYSKEYDOWN) {
        let event = &*(l.0 as *const KBDLLHOOKSTRUCT);
        if !is_agent_event(event.dwExtraInfo) {
            LISTENER.with_borrow(|f| {
                if let Some(f) = f {
                    f(InterruptChannel::Keyboard, event.vkCode == 27)
                }
            });
        }
    }
    CallNextHookEx(None, code, w, l)
}

pub struct Takeover {
    id: u32,
    worker: Option<thread::JoinHandle<()>>,
}

impl Takeover {
    pub fn install(
        listener: impl Fn(InterruptChannel, bool) + Send + 'static,
    ) -> Result<Self, InputError> {
        let (ready, wait) = mpsc::sync_channel(1);
        let worker = thread::spawn(move || unsafe {
            LISTENER.set(Some(Box::new(listener)));
            let mut msg = MSG::default();
            let _ = PeekMessageW(&mut msg, None, 0, 0, PM_NOREMOVE);
            let hooks = (
                SetWindowsHookExW(WH_MOUSE_LL, Some(mouse), None, 0),
                SetWindowsHookExW(WH_KEYBOARD_LL, Some(keyboard), None, 0),
            );
            match hooks {
                (Ok(m), Ok(k)) => {
                    if ready.send(Ok(GetCurrentThreadId())).is_ok() {
                        while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
                            DispatchMessageW(&msg);
                        }
                    }
                    let _ = UnhookWindowsHookEx(k);
                    let _ = UnhookWindowsHookEx(m);
                }
                (m, k) => {
                    let _ = ready.send(Err(InputError::BackendError(format!(
                        "input monitor: {m:?}, {k:?}"
                    ))));
                    for h in [m, k].into_iter().flatten() {
                        let _ = UnhookWindowsHookEx(h);
                    }
                }
            }
        });
        let id = wait
            .recv()
            .map_err(|e| InputError::BackendError(e.to_string()))??;
        Ok(Self {
            id,
            worker: Some(worker),
        })
    }
}

impl Drop for Takeover {
    fn drop(&mut self) {
        unsafe {
            let _ = PostThreadMessageW(self.id, WM_QUIT, WPARAM(0), LPARAM(0));
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
