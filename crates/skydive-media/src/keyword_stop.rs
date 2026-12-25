//! Local stop latch. No network or voice activity decision on the stop path.
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::thread::{self, JoinHandle};

pub fn is_stop(text: &str) -> bool {
    let normalized = text.trim_matches(|c: char| c.is_whitespace() || ".,!。！,，".contains(c));
    matches!(normalized, "停止" | "停下" | "紧急停止")
        || normalized.eq_ignore_ascii_case("stop")
        || normalized.eq_ignore_ascii_case("emergency stop")
}

/// Embed a local acoustic keyword spotter. Input is signed mono PCM16.
/// Implementations must finish each callback promptly and keep state across packets.
pub trait KeywordDetector: Send + 'static {
    fn detect(&mut self, samples: &[i16], rate: u32) -> bool;
}

#[derive(Default)]
struct State {
    ended: AtomicBool,
    latched: AtomicBool,
    frames: Mutex<VecDeque<Vec<i16>>>,
    ready: Condvar,
}

pub struct StopWorker {
    state: Arc<State>,
    thread: Option<JoinHandle<()>>,
}

impl StopWorker {
    pub fn new(rate: u32, mut detector: Box<dyn KeywordDetector>) -> std::io::Result<Self> {
        let state = Arc::new(State::default());
        let shared = state.clone();
        let thread = thread::Builder::new()
            .name("lab-local-stop".into())
            .spawn(move || loop {
                let samples = {
                    let mut queue = shared.frames.lock();
                    while queue.is_empty() && !shared.ended.load(Ordering::Acquire) {
                        shared.ready.wait(&mut queue);
                    }
                    if shared.ended.load(Ordering::Acquire) {
                        return;
                    }
                    queue.pop_front().unwrap()
                };
                if detector.detect(&samples, rate) {
                    shared.latched.store(true, Ordering::Release);
                    return;
                }
            })?;
        Ok(Self {
            state,
            thread: Some(thread),
        })
    }

    pub fn feed(&self, samples: &[i16]) {
        if self.stopped() || samples.is_empty() {
            return;
        }
        let mut queue = self.state.frames.lock();
        if queue.len() == 8 {
            queue.pop_front();
        }
        queue.push_back(samples.to_vec());
        self.state.ready.notify_one();
    }

    pub fn stopped(&self) -> bool {
        self.state.latched.load(Ordering::Acquire)
    }
}

impl Drop for StopWorker {
    fn drop(&mut self) {
        self.state.ended.store(true, Ordering::Release);
        self.state.frames.lock().clear();
        self.state.ready.notify_one();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_intents_only() {
        for word in ["停止", "停下", "紧急停止！", "Stop", "Emergency stop."] {
            assert!(is_stop(word));
        }
        for word in ["不要停止", "unstoppable", "speech_started", ""] {
            assert!(!is_stop(word));
        }
    }

    #[test]
    fn acoustic_plugin_latches_until_shutdown() {
        struct Detector;
        impl KeywordDetector for Detector {
            fn detect(&mut self, samples: &[i16], rate: u32) -> bool {
                rate == 16000 && samples == [42, 7]
            }
        }
        let stop = StopWorker::new(16000, Box::new(Detector)).unwrap();
        stop.feed(&[i16::MAX; 320]);
        assert!(!stop.stopped());
        stop.feed(&[42, 7]);
        for _ in 0..100 {
            if stop.stopped() {
                break;
            }
            thread::sleep(std::time::Duration::from_millis(2));
        }
        stop.feed(&[0; 320]);
        assert!(stop.stopped());
    }
}
