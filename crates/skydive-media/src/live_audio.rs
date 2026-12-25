//! Device mode for the laboratory bridge. Off and pipe never create CPAL streams.
use crate::audio::CpalMicCapture;
use crate::keyword_stop::{KeywordDetector, StopWorker};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const OUTPUT: u32 = 24_000;

/// Track the portion of source audio reaching the device playback timestamp.
/// Empty speaker callbacks and buffered but unheard samples never advance the clock.
struct Playback {
    pcm: VecDeque<f32>,
    rate: u32,
    phase: u32,
    heard: u64,
    preceding: usize,
    pending: VecDeque<(Instant, u64)>,
    level: f32,
}

impl Playback {
    fn new(rate: u32) -> Self {
        Self {
            pcm: VecDeque::with_capacity(rate as usize * 3),
            rate,
            phase: 0,
            heard: 0,
            preceding: 0,
            pending: VecDeque::with_capacity(64),
            level: 0.,
        }
    }

    fn enqueue(&mut self, bytes: &[u8]) {
        let cap = self.rate as usize * 3;
        for sample in bytes.chunks_exact(2) {
            let x = i16::from_le_bytes([sample[0], sample[1]]) as f32 / 32768.;
            self.phase += self.rate;
            while self.phase >= OUTPUT {
                self.phase -= OUTPUT;
                if self.pcm.len() == cap {
                    self.pcm.pop_front();
                    self.preceding = self.preceding.saturating_sub(1);
                }
                self.pcm.push_back(x);
            }
        }
    }

    fn advance(&mut self, now: Instant) {
        while let Some(&(start, count)) = self.pending.front() {
            if now < start {
                break;
            }
            let elapsed = now.duration_since(start).as_secs_f64() * self.rate as f64;
            if elapsed < count as f64 {
                break;
            }
            self.heard += count;
            self.pending.pop_front();
        }
    }

    fn render<T: cpal::SizedSample + cpal::FromSample<f32>>(
        &mut self,
        samples: &mut [T],
        channels: usize,
        now: Instant,
        latency: Duration,
    ) {
        let n = self.pcm.len().min(samples.len() / channels);
        let old = self.preceding.min(n);
        self.preceding -= old;
        let mut energy = 0.;
        for frame in samples.chunks_mut(channels) {
            let x = self.pcm.pop_front().unwrap_or_default();
            energy += x * x;
            frame.fill(T::from_sample(x));
        }
        self.level = (self.level * 0.9).max((energy / n.max(1) as f32).sqrt());
        self.advance(now);
        if n > old {
            if self.pending.len() == 64 {
                self.pending.pop_front();
            }
            let offset = Duration::from_secs_f64(old as f64 / self.rate as f64);
            self.pending
                .push_back((now + latency + offset, (n - old) as u64));
        }
    }

    fn interrupt(&mut self, now: Instant) -> u64 {
        self.advance(now);
        let partial = self.pending.front().map_or(0, |(t, n)| {
            ((now.saturating_duration_since(*t).as_secs_f64() * self.rate as f64) as u64).min(*n)
        });
        let ms = (self.heard + partial) * 1000 / self.rate as u64;
        self.pcm.clear();
        self.reset();
        self.phase = 0;
        ms
    }

    fn reset(&mut self) {
        // A following item can start streaming before the previous one drains.
        self.preceding = self.pcm.len();
        self.pending.clear();
        self.heard = 0;
    }
}

fn speaker<T: cpal::SizedSample + cpal::FromSample<f32>>(
    device: &cpal::Device,
    cfg: &cpal::StreamConfig,
    playback: Arc<Mutex<Playback>>,
) -> Result<cpal::Stream, cpal::BuildStreamError> {
    let channels = cfg.channels as usize;
    device.build_output_stream(
        cfg,
        move |samples: &mut [T], info| {
            let ts = info.timestamp();
            let latency = ts.playback.duration_since(&ts.callback).unwrap_or_default();
            playback
                .lock()
                .render(samples, channels, Instant::now(), latency);
        },
        |err| tracing::warn!(%err, "lab speaker error"),
        None,
    )
}

#[derive(Default)]
struct Input {
    raw: Vec<f32>,
    pcm: VecDeque<i16>,
    voice: bool,
}

impl Input {
    fn ingest(
        &mut self,
        stereo: &[f32],
        rate: u32,
        speaker_level: f32,
        detector: Option<&StopWorker>,
    ) {
        self.raw.extend_from_slice(stereo);
        // CPAL captures 48 kHz stereo. Average whole frames across callback boundaries.
        let stride = 96_000 / rate as usize;
        let mut mono: Vec<i16> = self
            .raw
            .chunks_exact(stride)
            .map(|frame| {
                ((frame.iter().sum::<f32>() / stride as f32).clamp(-1., 1.) * 32767.).round() as i16
            })
            .collect();
        self.raw.drain(..mono.len() * stride);
        if mono.is_empty() {
            return;
        }
        let rms = (mono
            .iter()
            .map(|&x| (x as f32 / 32768.).powi(2))
            .sum::<f32>()
            / mono.len() as f32)
            .sqrt();
        // Gate low-energy leakage only. Near-end talk remains audible during playback.
        let echo = speaker_level > 0.01 && rms < speaker_level * 0.16;
        self.voice = !echo && rms > 0.012;
        if echo {
            mono.fill(0);
        }
        if let Some(worker) = detector {
            worker.feed(&mono);
        }
        self.pcm.extend(mono);
        let excess = self.pcm.len().saturating_sub(rate as usize / 4);
        self.pcm.drain(..excess);
    }
}

struct Shared {
    input: Mutex<Input>,
    playback: Arc<Mutex<Playback>>,
    detector: Option<StopWorker>,
    done: AtomicBool,
}

pub struct LiveAudio {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl LiveAudio {
    pub fn open(rate: u32) -> Result<Self, String> {
        Self::start(rate, None)
    }

    pub fn open_with_detector(
        rate: u32,
        detector: Box<dyn KeywordDetector>,
    ) -> Result<Self, String> {
        Self::start(rate, Some(detector))
    }

    fn start(rate: u32, detector: Option<Box<dyn KeywordDetector>>) -> Result<Self, String> {
        if !matches!(rate, 16000 | 24000) {
            return Err("unsupported PCM rate".into());
        }
        let (tx, rx) = mpsc::sync_channel(1);
        let thread = thread::Builder::new()
            .name("lab-device".into())
            .spawn(move || match Self::devices(rate, detector) {
                Err(err) => {
                    let _ = tx.send(Err(err));
                }
                Ok((mic, _speaker, shared)) => {
                    if tx.send(Ok(shared.clone())).is_err() {
                        return;
                    }
                    while !shared.done.load(Ordering::Acquire) {
                        let level = shared.playback.lock().level;
                        shared.input.lock().ingest(
                            &mic.drain_samples(),
                            rate,
                            level,
                            shared.detector.as_ref(),
                        );
                        thread::park_timeout(Duration::from_millis(10));
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        let shared = rx.recv().map_err(|e| e.to_string())??;
        Ok(Self {
            shared,
            thread: Some(thread),
        })
    }

    fn devices(
        rate: u32,
        detector: Option<Box<dyn KeywordDetector>>,
    ) -> Result<(CpalMicCapture, cpal::Stream, Arc<Shared>), String> {
        let device = cpal::default_host()
            .default_output_device()
            .ok_or("missing default speaker")?;
        let supported = device.default_output_config().map_err(|e| e.to_string())?;
        let cfg = supported.config();
        let playback = Arc::new(Mutex::new(Playback::new(cfg.sample_rate.0)));
        let stream = match supported.sample_format() {
            cpal::SampleFormat::F32 => speaker::<f32>(&device, &cfg, playback.clone()),
            cpal::SampleFormat::I16 => speaker::<i16>(&device, &cfg, playback.clone()),
            cpal::SampleFormat::U16 => speaker::<u16>(&device, &cfg, playback.clone()),
            other => return Err(format!("unsupported speaker format {other:?}")),
        }
        .map_err(|e| e.to_string())?;
        stream.play().map_err(|e| e.to_string())?;
        let mic = CpalMicCapture::open().map_err(|e| e.to_string())?;
        let detector = detector
            .map(|d| StopWorker::new(rate, d))
            .transpose()
            .map_err(|e| e.to_string())?;
        Ok((
            mic,
            stream,
            Arc::new(Shared {
                input: Mutex::default(),
                playback,
                detector,
                done: AtomicBool::new(false),
            }),
        ))
    }

    pub fn drain(&self) -> Vec<u8> {
        self.shared
            .input
            .lock()
            .pcm
            .drain(..)
            .flat_map(i16::to_le_bytes)
            .collect()
    }
    pub fn play(&self, data: &[u8]) {
        self.shared.playback.lock().enqueue(data);
    }
    pub fn interrupt(&self) -> u64 {
        self.shared.playback.lock().interrupt(Instant::now())
    }
    pub fn reset_clock(&self) {
        self.shared.playback.lock().reset();
    }
    pub fn stopped(&self) -> bool {
        self.shared
            .detector
            .as_ref()
            .is_some_and(StopWorker::stopped)
    }
    pub fn speaking(&self) -> bool {
        self.shared.input.lock().voice
    }
}

impl Drop for LiveAudio {
    fn drop(&mut self) {
        self.shared.done.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_item_clock_excludes_queued_previous_item() {
        let mut p = Playback::new(24000);
        let now = Instant::now();
        p.enqueue(&[0; 480]);
        p.reset();
        p.enqueue(&[0; 480]);
        p.render(&mut [0f32; 480], 1, now, Duration::ZERO);
        assert_eq!(p.interrupt(now + Duration::from_millis(15)), 5);
    }

    #[test]
    fn interruption_counts_only_rendered_source_and_clears_audio() {
        let mut p = Playback::new(48000);
        let now = Instant::now();
        p.enqueue(&[1; 4800]);
        p.render(&mut [0f32; 1920], 2, now, Duration::from_millis(3));
        assert_eq!(p.interrupt(now + Duration::from_millis(15)), 12);
        assert!(p.pcm.is_empty());
        assert_eq!(p.interrupt(now + Duration::from_secs(1)), 0);
        p.enqueue(&vec![0; 24000 * 8]);
        assert_eq!(p.pcm.len(), 48000 * 3);
    }

    #[test]
    fn mono_rate_vad_and_echo_gate() {
        for rate in [16000, 24000] {
            let mut mic = Input::default();
            mic.ingest(&[0.2; 971], rate, 0., None);
            mic.ingest(&[0.2; 949], rate, 0., None);
            assert_eq!(mic.pcm.len(), rate as usize / 50);
            assert!(mic.voice);
            mic.ingest(&[0.02; 1920], rate, 0.3, None);
            assert!(!mic.voice);
            assert_eq!(mic.pcm.back(), Some(&0));
            mic.ingest(&vec![0.1; 96000], rate, 0.1, None);
            assert_eq!(mic.pcm.len(), rate as usize / 4);
            assert!(mic.voice);
        }
    }
}
