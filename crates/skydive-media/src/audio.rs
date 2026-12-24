use crate::capture::monotonic_us;
use crate::MediaError;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use skydive_protocol::{
    ClientEvent, AUDIO_BACKLOG_ALARM_SECS, AUDIO_BUFFER_MS, AUDIO_CHANNELS,
    AUDIO_MAX_SINGLE_BUFFER_FRAMES, AUDIO_SAMPLE_RATE_HZ,
};
use std::collections::VecDeque;
use std::f32::consts::PI;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Number of interleaved frames per standard 10 ms chunk at 48 kHz (`480`).
pub const AUDIO_CHUNK_FRAMES: usize =
    (AUDIO_SAMPLE_RATE_HZ as usize * AUDIO_BUFFER_MS as usize) / 1000;

/// Number of interleaved `f32` samples per standard 10 ms stereo chunk (`960`).
pub const AUDIO_CHUNK_SAMPLES: usize = AUDIO_CHUNK_FRAMES * AUDIO_CHANNELS as usize;

/// Number of frequency energy bands computed in `AudioEnvelope`.
pub const ENVELOPE_BANDS: usize = 8;

/// Log-spaced center frequencies (Hz) for the 8-band Goertzel energy envelope.
const BAND_CENTERS_HZ: [f32; ENVELOPE_BANDS] =
    [100.0, 220.0, 440.0, 880.0, 1760.0, 3520.0, 6400.0, 10_000.0];

/// Microphone state machine states.
///
/// The uplink audio pipeline intentionally has **no playout path** so it avoids
/// activating `VoiceProcessingIO` or triggering Bluetooth HFP profile downgrades.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MicState {
    Off,
    Starting,
    Listening,
    Muted,
    PausedMuted,
    PausedUnmuted,
    Unavailable,
}

/// Input events driving validated `MicFsm` state transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MicEvent {
    Start,
    Ready,
    Stop,
    Mute,
    Unmute,
    Pause,
    Resume,
    DeviceUnavailable,
    DeviceAvailable,
}

/// Outcome of a validated `MicFsm` transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MicTransition {
    pub from: MicState,
    pub to: MicState,
    /// When `true`, caller should emit `ClientEvent::AudioClear {}`.
    pub emit_audio_clear: bool,
}

/// Validated microphone state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MicFsm {
    state: MicState,
}

impl Default for MicFsm {
    fn default() -> Self {
        Self::new()
    }
}

impl MicFsm {
    pub fn new() -> Self {
        Self {
            state: MicState::Off,
        }
    }

    pub fn with_state(state: MicState) -> Self {
        Self { state }
    }

    pub fn state(&self) -> MicState {
        self.state
    }

    pub fn transition(&mut self, event: MicEvent) -> Result<MicTransition, MediaError> {
        use MicEvent::*;
        use MicState::*;

        let from = self.state;
        let (to, emit_audio_clear) = match (from, event) {
            (Off, Start) => (Starting, false),
            (Off, DeviceUnavailable) => (Unavailable, false),

            (Starting, Ready) => (Listening, false),
            (Starting, Mute) => (Muted, true),
            (Starting, Pause) => (PausedUnmuted, true),
            (Starting, Stop) => (Off, true),
            (Starting, DeviceUnavailable) => (Unavailable, true),

            (Listening, Mute) => (Muted, true),
            (Listening, Pause) => (PausedUnmuted, true),
            (Listening, Stop) => (Off, true),
            (Listening, DeviceUnavailable) => (Unavailable, true),

            (Muted, Unmute) => (Listening, false),
            (Muted, Pause) => (PausedMuted, true),
            (Muted, Stop) => (Off, true),
            (Muted, DeviceUnavailable) => (Unavailable, false),

            (PausedMuted, Resume) => (Muted, false),
            (PausedMuted, Unmute) => (PausedUnmuted, false),
            (PausedMuted, Stop) => (Off, false),
            (PausedMuted, DeviceUnavailable) => (Unavailable, false),

            (PausedUnmuted, Resume) => (Listening, false),
            (PausedUnmuted, Mute) => (PausedMuted, true),
            (PausedUnmuted, Stop) => (Off, true),
            (PausedUnmuted, DeviceUnavailable) => (Unavailable, false),

            (Unavailable, DeviceAvailable) => (Off, false),
            (Unavailable, Stop) => (Off, false),

            _ => return Err(MediaError::InvalidMicTransition { from, event }),
        };

        self.state = to;
        Ok(MicTransition {
            from,
            to,
            emit_audio_clear,
        })
    }
}

/// RMS, peak, and 8-band frequency energy envelope for reactive HUD visualizers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AudioEnvelope {
    pub rms: f32,
    pub peak: f32,
    pub bands: [f32; ENVELOPE_BANDS],
}

impl Default for AudioEnvelope {
    fn default() -> Self {
        Self {
            rms: 0.0,
            peak: 0.0,
            bands: [0.0; ENVELOPE_BANDS],
        }
    }
}

impl AudioEnvelope {
    /// Computes RMS, peak, and an 8-band Goertzel energy envelope from interleaved stereo PCM.
    pub fn from_stereo_pcm(samples: &[f32], sample_rate_hz: u32) -> Self {
        let frames = samples.len() / 2;
        if frames == 0 {
            return Self::default();
        }

        let mut mono = Vec::with_capacity(frames);
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f32;

        for pair in samples.chunks_exact(2) {
            let m = 0.5 * (pair[0] + pair[1]);
            mono.push(m);
            sum_sq += (m as f64) * (m as f64);
            let ap = pair[0].abs().max(pair[1].abs());
            if ap > peak {
                peak = ap;
            }
        }

        let rms = ((sum_sq / frames as f64).sqrt() as f32).clamp(0.0, 1.0);
        let peak = peak.clamp(0.0, 1.0);

        let sr = sample_rate_hz.max(1) as f32;
        let mut bands = [0.0f32; ENVELOPE_BANDS];
        for (idx, &freq) in BAND_CENTERS_HZ.iter().enumerate() {
            if freq >= sr * 0.5 {
                continue;
            }
            let omega = 2.0 * PI * freq / sr;
            let coeff = 2.0 * omega.cos();
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            for &x in &mono {
                let s0 = x + coeff * s1 - s2;
                s2 = s1;
                s1 = s0;
            }
            let power = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
            let mag = (2.0 * power.sqrt() / frames as f32).clamp(0.0, 1.0);
            bands[idx] = mag;
        }

        Self { rms, peak, bands }
    }
}

/// Pure-uplink 48 kHz stereo PCM chunk with precomputed visualizer envelope.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioChunk {
    pub samples: Vec<f32>,
    pub frames: usize,
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub capture_mono_us: u64,
    pub envelope: AudioEnvelope,
}

impl AudioChunk {
    pub fn to_i16_pcm(&self) -> Vec<i16> {
        self.samples
            .iter()
            .map(|&s| (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16)
            .collect()
    }
}

/// Result of checking the unconsumed uplink backlog watchdog (`30 s` default).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchdogStatus {
    Ok {
        backlog_age: Duration,
        queued_chunks: usize,
    },
    BacklogAlarm {
        backlog_age: Duration,
        limit: Duration,
        queued_chunks: usize,
    },
}

impl WatchdogStatus {
    pub fn is_alarm(self) -> bool {
        matches!(self, Self::BacklogAlarm { .. })
    }
}

/// Pure-uplink `48 kHz` stereo PCM pipeline with NO playout path.
///
/// Mixes optional system loopback + microphone input, computes RMS + 8-band energy
/// envelopes, rejects oversized single buffers (`> 9600` frames), tracks the `30 s`
/// unconsumed backlog watchdog, and triggers `ClientEvent::AudioClear {}` on mute/pause.
pub struct AudioUplinkPipeline {
    fsm: MicFsm,
    backlog: VecDeque<(Instant, AudioChunk)>,
    pending_audio_clear: bool,
    watchdog_limit: Duration,
    mic_gain: f32,
    loopback_gain: f32,
}

impl Default for AudioUplinkPipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioUplinkPipeline {
    pub fn new() -> Self {
        Self {
            fsm: MicFsm::new(),
            backlog: VecDeque::new(),
            pending_audio_clear: false,
            watchdog_limit: Duration::from_secs(AUDIO_BACKLOG_ALARM_SECS),
            mic_gain: 1.0,
            loopback_gain: 1.0,
        }
    }

    pub fn with_watchdog_limit(mut self, limit: Duration) -> Self {
        self.watchdog_limit = limit;
        self
    }

    pub fn with_gains(mut self, mic_gain: f32, loopback_gain: f32) -> Self {
        self.mic_gain = mic_gain.max(0.0);
        self.loopback_gain = loopback_gain.max(0.0);
        self
    }

    pub fn mic_state(&self) -> MicState {
        self.fsm.state()
    }

    pub fn transition_mic(&mut self, event: MicEvent) -> Result<MicTransition, MediaError> {
        let transition = self.fsm.transition(event)?;
        if transition.emit_audio_clear {
            self.pending_audio_clear = true;
            self.backlog.clear();
        }
        Ok(transition)
    }

    /// Consumes a pending `audio_clear` trigger emitted by mute/pause/stop transitions.
    pub fn take_audio_clear_event(&mut self) -> Option<ClientEvent> {
        if self.pending_audio_clear {
            self.pending_audio_clear = false;
            Some(ClientEvent::AudioClear {})
        } else {
            None
        }
    }

    /// Mixes optional microphone + loopback stereo 48 kHz PCM buffers, computes the
    /// visualizer envelope, and enqueues the chunk onto the uplink backlog.
    pub fn push_pcm(
        &mut self,
        mic_stereo: &[f32],
        loopback_stereo: Option<&[f32]>,
        now: Instant,
    ) -> Result<Option<AudioChunk>, MediaError> {
        if mic_stereo.len() % 2 != 0 {
            return Err(MediaError::InvalidBufferSize {
                expected: mic_stereo.len() + 1,
                actual: mic_stereo.len(),
            });
        }
        let mic_frames = mic_stereo.len() / 2;
        if mic_frames > AUDIO_MAX_SINGLE_BUFFER_FRAMES {
            return Err(MediaError::AudioBufferTooLarge {
                frames: mic_frames,
                max_frames: AUDIO_MAX_SINGLE_BUFFER_FRAMES,
            });
        }

        let lb_frames = if let Some(lb) = loopback_stereo {
            if lb.len() % 2 != 0 {
                return Err(MediaError::InvalidBufferSize {
                    expected: lb.len() + 1,
                    actual: lb.len(),
                });
            }
            let frames = lb.len() / 2;
            if frames > AUDIO_MAX_SINGLE_BUFFER_FRAMES {
                return Err(MediaError::AudioBufferTooLarge {
                    frames,
                    max_frames: AUDIO_MAX_SINGLE_BUFFER_FRAMES,
                });
            }
            frames
        } else {
            0
        };

        let include_mic = self.fsm.state() == MicState::Listening;
        let include_loopback =
            matches!(self.fsm.state(), MicState::Listening | MicState::Muted) && lb_frames > 0;

        if !include_mic && !include_loopback {
            return Ok(None);
        }

        let out_frames = match (include_mic, include_loopback) {
            (true, true) => mic_frames.max(lb_frames),
            (true, false) => mic_frames,
            (false, true) => lb_frames,
            (false, false) => 0,
        };
        if out_frames == 0 {
            return Ok(None);
        }

        let mut mixed = vec![0.0f32; out_frames * 2];
        if include_mic {
            for (i, &s) in mic_stereo.iter().enumerate() {
                mixed[i] += s * self.mic_gain;
            }
        }
        if include_loopback {
            if let Some(lb) = loopback_stereo {
                for (i, &s) in lb.iter().enumerate() {
                    mixed[i] += s * self.loopback_gain;
                }
            }
        }
        for s in &mut mixed {
            *s = s.clamp(-1.0, 1.0);
        }

        let envelope = AudioEnvelope::from_stereo_pcm(&mixed, AUDIO_SAMPLE_RATE_HZ);
        let chunk = AudioChunk {
            samples: mixed,
            frames: out_frames,
            sample_rate_hz: AUDIO_SAMPLE_RATE_HZ,
            channels: AUDIO_CHANNELS,
            capture_mono_us: monotonic_us(),
            envelope,
        };
        self.backlog.push_back((now, chunk.clone()));
        Ok(Some(chunk))
    }

    pub fn pop_chunk(&mut self) -> Option<AudioChunk> {
        self.backlog.pop_front().map(|(_, chunk)| chunk)
    }

    pub fn backlog_len(&self) -> usize {
        self.backlog.len()
    }

    pub fn backlog_frames(&self) -> usize {
        self.backlog.iter().map(|(_, c)| c.frames).sum()
    }

    /// Enforces the `30 s` unconsumed uplink backlog watchdog.
    pub fn check_watchdog(&self, now: Instant) -> WatchdogStatus {
        let queued_chunks = self.backlog.len();
        let Some((oldest_at, _)) = self.backlog.front() else {
            return WatchdogStatus::Ok {
                backlog_age: Duration::ZERO,
                queued_chunks: 0,
            };
        };
        let backlog_age = now.saturating_duration_since(*oldest_at);
        if backlog_age >= self.watchdog_limit {
            WatchdogStatus::BacklogAlarm {
                backlog_age,
                limit: self.watchdog_limit,
                queued_chunks,
            }
        } else {
            WatchdogStatus::Ok {
                backlog_age,
                queued_chunks,
            }
        }
    }
}

/// Converts interleaved input audio of arbitrary sample rate / channel count into
/// interleaved `48 kHz` stereo `f32` PCM via linear resampling.
pub fn resample_to_48k_stereo(input: &[f32], src_rate_hz: u32, src_channels: usize) -> Vec<f32> {
    if input.is_empty() || src_rate_hz == 0 || src_channels == 0 {
        return Vec::new();
    }
    let src_frames = input.len() / src_channels;
    if src_frames == 0 {
        return Vec::new();
    }

    let frame_to_stereo = |idx: usize| -> (f32, f32) {
        let base = idx * src_channels;
        if src_channels == 1 {
            let m = input[base];
            (m, m)
        } else {
            (input[base], input[base + 1])
        }
    };

    if src_rate_hz == AUDIO_SAMPLE_RATE_HZ {
        let mut out = Vec::with_capacity(src_frames * 2);
        for i in 0..src_frames {
            let (l, r) = frame_to_stereo(i);
            out.push(l);
            out.push(r);
        }
        return out;
    }

    let dst_frames =
        ((src_frames as f64 * AUDIO_SAMPLE_RATE_HZ as f64) / src_rate_hz as f64).round() as usize;
    let dst_frames = dst_frames.max(1);
    let ratio = src_rate_hz as f64 / AUDIO_SAMPLE_RATE_HZ as f64;
    let mut out = Vec::with_capacity(dst_frames * 2);

    for i in 0..dst_frames {
        let pos = i as f64 * ratio;
        let idx0 = (pos.floor() as usize).min(src_frames - 1);
        let idx1 = (idx0 + 1).min(src_frames - 1);
        let frac = (pos - idx0 as f64) as f32;
        let (l0, r0) = frame_to_stereo(idx0);
        let (l1, r1) = frame_to_stereo(idx1);
        out.push(l0 + (l1 - l0) * frac);
        out.push(r0 + (r1 - r0) * frac);
    }
    out
}

/// Real `cpal` 0.15 pure-input microphone capturer (WASAPI on Windows).
///
/// Opens **only** an input stream — never an output/playout device — and converts
/// captured samples to `48 kHz` stereo `f32` PCM. Gracefully returns
/// `MediaError::AudioUnavailable` when no input device exists.
pub struct CpalMicCapture {
    _stream: cpal::Stream,
    device_name: String,
    native_sample_rate_hz: u32,
    native_channels: u16,
    buffer: Arc<Mutex<Vec<f32>>>,
}

impl CpalMicCapture {
    pub fn open() -> Result<Self, MediaError> {
        let host = cpal::default_host();
        let device = host.default_input_device().ok_or_else(|| {
            MediaError::AudioUnavailable("no default input microphone device".into())
        })?;
        let device_name = device.name().unwrap_or_else(|_| "unknown-input".into());
        let supported = device.default_input_config().map_err(|e| {
            MediaError::AudioUnavailable(format!("default_input_config failed: {e}"))
        })?;

        let sample_format = supported.sample_format();
        let config: cpal::StreamConfig = supported.into();
        let src_rate = config.sample_rate.0;
        let src_channels = config.channels as usize;
        let buffer = Arc::new(Mutex::new(Vec::<f32>::new()));
        let buf_cb = Arc::clone(&buffer);

        let err_fn = |err| {
            tracing::warn!(error = %err, "cpal input stream error");
        };

        let push_converted = move |samples: &[f32]| {
            let converted = resample_to_48k_stereo(samples, src_rate, src_channels);
            if converted.is_empty() {
                return;
            }
            let mut guard = buf_cb.lock();
            // Cap internal capture staging buffer to ~2 seconds to prevent unbounded growth.
            const MAX_STAGING_SAMPLES: usize = AUDIO_SAMPLE_RATE_HZ as usize * 2 * 2;
            if guard.len() + converted.len() > MAX_STAGING_SAMPLES {
                let drop_count =
                    (guard.len() + converted.len() - MAX_STAGING_SAMPLES).min(guard.len());
                guard.drain(..drop_count);
            }
            guard.extend_from_slice(&converted);
        };

        let stream = match sample_format {
            cpal::SampleFormat::F32 => {
                let cb = push_converted;
                device.build_input_stream(&config, move |data: &[f32], _| cb(data), err_fn, None)
            }
            cpal::SampleFormat::I16 => {
                let cb = push_converted;
                device.build_input_stream(
                    &config,
                    move |data: &[i16], _| {
                        let tmp: Vec<f32> =
                            data.iter().map(|&s| s as f32 / i16::MAX as f32).collect();
                        cb(&tmp);
                    },
                    err_fn,
                    None,
                )
            }
            cpal::SampleFormat::U16 => {
                let cb = push_converted;
                device.build_input_stream(
                    &config,
                    move |data: &[u16], _| {
                        let tmp: Vec<f32> = data
                            .iter()
                            .map(|&s| (s as f32 - 32_768.0) / 32_768.0)
                            .collect();
                        cb(&tmp);
                    },
                    err_fn,
                    None,
                )
            }
            other => {
                return Err(MediaError::AudioUnavailable(format!(
                    "unsupported input sample format: {other:?}"
                )));
            }
        }
        .map_err(|e| MediaError::AudioUnavailable(format!("build_input_stream failed: {e}")))?;

        stream
            .play()
            .map_err(|e| MediaError::AudioUnavailable(format!("stream.play failed: {e}")))?;

        Ok(Self {
            _stream: stream,
            device_name,
            native_sample_rate_hz: src_rate,
            native_channels: src_channels as u16,
            buffer,
        })
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn native_sample_rate_hz(&self) -> u32 {
        self.native_sample_rate_hz
    }

    pub fn native_channels(&self) -> u16 {
        self.native_channels
    }

    /// Drains all buffered `48 kHz` stereo `f32` samples captured so far.
    pub fn drain_samples(&self) -> Vec<f32> {
        let mut guard = self.buffer.lock();
        std::mem::take(&mut *guard)
    }
}

/// The two CPAL streams stay on their owner thread. Only PCM crosses thread boundaries.
pub struct VoiceDevice {
    mic: CpalMicCapture,
    _speaker: cpal::Stream,
    queue: Arc<Mutex<VecDeque<f32>>>,
    rate: u32,
}

impl VoiceDevice {
    pub fn open() -> Result<Self, MediaError> {
        let device = cpal::default_host()
            .default_output_device()
            .ok_or_else(|| MediaError::AudioUnavailable("no default speaker".into()))?;
        let supported = device
            .default_output_config()
            .map_err(|e| MediaError::AudioUnavailable(e.to_string()))?;
        let config = supported.config();
        let queue = Arc::new(Mutex::new(VecDeque::new()));
        let speaker = match supported.sample_format() {
            cpal::SampleFormat::F32 => speaker::<f32>(&device, &config, queue.clone()),
            cpal::SampleFormat::I16 => speaker::<i16>(&device, &config, queue.clone()),
            cpal::SampleFormat::U16 => speaker::<u16>(&device, &config, queue.clone()),
            fmt => {
                return Err(MediaError::AudioUnavailable(format!(
                    "speaker format {fmt:?}"
                )))
            }
        }
        .map_err(|e| MediaError::AudioUnavailable(e.to_string()))?;
        speaker
            .play()
            .map_err(|e| MediaError::AudioUnavailable(e.to_string()))?;
        Ok(Self {
            mic: CpalMicCapture::open()?,
            _speaker: speaker,
            queue,
            rate: config.sample_rate.0,
        })
    }

    pub fn microphone(&self) -> impl Fn() -> Vec<u8> + Send + Sync + 'static {
        let buffer = self.mic.buffer.clone();
        move || {
            let mut pcm = buffer.lock();
            let n = pcm.len() / 6 * 6;
            let out = downsample_mono(&pcm[..n]);
            pcm.drain(..n);
            out
        }
    }

    pub fn playback(&self) -> impl Fn(&[u8]) + Send + Sync + 'static {
        let queue = self.queue.clone();
        let rate = self.rate as usize;
        move |bytes| {
            let mut q = queue.lock();
            if bytes.is_empty() {
                q.clear();
                return;
            }
            let count = bytes.len() / 2;
            for i in 0..count * rate / 24000 {
                let j = (i * 24000 / rate) * 2;
                q.push_back(i16::from_le_bytes([bytes[j], bytes[j + 1]]) as f32 / 32768.);
            }
            let excess = q.len().saturating_sub(rate * 3);
            q.drain(..excess);
        }
    }
    pub fn playing(&self) -> bool {
        !self.queue.lock().is_empty()
    }
}

fn downsample_mono(pcm: &[f32]) -> Vec<u8> {
    pcm.chunks_exact(6)
        .flat_map(|chunk| {
            (((chunk.iter().sum::<f32>() / 6.).clamp(-1., 1.) * 32767.0).round() as i16)
                .to_le_bytes()
        })
        .collect()
}

fn speaker<T: cpal::SizedSample + cpal::FromSample<f32>>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    queue: Arc<Mutex<VecDeque<f32>>>,
) -> Result<cpal::Stream, cpal::BuildStreamError> {
    let channels = config.channels as usize;
    device.build_output_stream(
        config,
        move |samples: &mut [T], _| {
            let mut q = queue.lock();
            for frame in samples.chunks_mut(channels) {
                frame.fill(T::from_sample(q.pop_front().unwrap_or(0.)));
            }
        },
        |err| tracing::error!(%err,"voice playback failed"),
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn microphone_20ms_at_16khz() {
        let bytes = downsample_mono(&vec![1.; 1920]);
        assert_eq!(bytes.len(), 640);
        assert!(bytes.chunks_exact(2).all(|b| b == i16::MAX.to_le_bytes()));
    }

    fn sine_stereo(freq_hz: f32, amp: f32, frames: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f32 / AUDIO_SAMPLE_RATE_HZ as f32;
            let s = (2.0 * PI * freq_hz * t).sin() * amp;
            out.push(s);
            out.push(s);
        }
        out
    }

    #[test]
    fn mic_fsm_covers_all_states_and_rejects_invalid_transitions() {
        let mut fsm = MicFsm::new();
        assert_eq!(fsm.state(), MicState::Off);

        // Invalid from Off
        assert!(fsm.transition(MicEvent::Mute).is_err());
        assert!(fsm.transition(MicEvent::Ready).is_err());

        // Off -> Starting -> Listening
        assert!(!fsm.transition(MicEvent::Start).unwrap().emit_audio_clear);
        assert_eq!(fsm.state(), MicState::Starting);
        assert!(!fsm.transition(MicEvent::Ready).unwrap().emit_audio_clear);
        assert_eq!(fsm.state(), MicState::Listening);

        // Listening -> Muted (emits audio_clear)
        assert!(fsm.transition(MicEvent::Mute).unwrap().emit_audio_clear);
        assert_eq!(fsm.state(), MicState::Muted);

        // Muted -> PausedMuted (emits audio_clear)
        assert!(fsm.transition(MicEvent::Pause).unwrap().emit_audio_clear);
        assert_eq!(fsm.state(), MicState::PausedMuted);

        // PausedMuted -> Unmute -> PausedUnmuted -> Resume -> Listening
        fsm.transition(MicEvent::Unmute).unwrap();
        assert_eq!(fsm.state(), MicState::PausedUnmuted);
        fsm.transition(MicEvent::Resume).unwrap();
        assert_eq!(fsm.state(), MicState::Listening);

        // Listening -> Pause -> PausedUnmuted -> Mute -> PausedMuted -> Resume -> Muted
        assert!(fsm.transition(MicEvent::Pause).unwrap().emit_audio_clear);
        assert_eq!(fsm.state(), MicState::PausedUnmuted);
        assert!(fsm.transition(MicEvent::Mute).unwrap().emit_audio_clear);
        assert_eq!(fsm.state(), MicState::PausedMuted);
        fsm.transition(MicEvent::Resume).unwrap();
        assert_eq!(fsm.state(), MicState::Muted);

        // Muted -> DeviceUnavailable -> Unavailable -> DeviceAvailable -> Off
        fsm.transition(MicEvent::DeviceUnavailable).unwrap();
        assert_eq!(fsm.state(), MicState::Unavailable);
        assert!(fsm.transition(MicEvent::Start).is_err());
        fsm.transition(MicEvent::DeviceAvailable).unwrap();
        assert_eq!(fsm.state(), MicState::Off);
    }

    #[test]
    fn pipeline_mixes_computes_envelope_rejects_oversize_and_watchdog_fires() {
        let mut pipe = AudioUplinkPipeline::new();
        pipe.transition_mic(MicEvent::Start).unwrap();
        pipe.transition_mic(MicEvent::Ready).unwrap();

        let t0 = Instant::now();
        let mic = sine_stereo(440.0, 0.5, AUDIO_CHUNK_FRAMES);
        let lb = sine_stereo(3520.0, 0.25, AUDIO_CHUNK_FRAMES);
        let chunk = pipe.push_pcm(&mic, Some(&lb), t0).unwrap().unwrap();
        assert_eq!(chunk.frames, AUDIO_CHUNK_FRAMES);
        assert_eq!(chunk.samples.len(), AUDIO_CHUNK_SAMPLES);
        assert_eq!(chunk.sample_rate_hz, 48_000);
        assert_eq!(chunk.channels, 2);
        assert!(chunk.envelope.rms > 0.2);
        // Band 2 (440 Hz) and band 5 (3520 Hz) should stand out.
        assert!(chunk.envelope.bands[2] > chunk.envelope.bands[0] * 3.0);
        assert!(chunk.envelope.bands[5] > chunk.envelope.bands[0] * 2.0);

        // Oversized buffer > 9600 frames is rejected.
        let huge = vec![0.0f32; (AUDIO_MAX_SINGLE_BUFFER_FRAMES + 1) * 2];
        assert!(matches!(
            pipe.push_pcm(&huge, None, t0),
            Err(MediaError::AudioBufferTooLarge { .. })
        ));

        // Watchdog OK before 30 s, alarm at 30 s.
        assert!(!pipe.check_watchdog(t0 + Duration::from_secs(29)).is_alarm());
        assert!(pipe.check_watchdog(t0 + Duration::from_secs(30)).is_alarm());

        // Mute clears backlog and emits ClientEvent::AudioClear.
        pipe.transition_mic(MicEvent::Mute).unwrap();
        assert_eq!(pipe.backlog_len(), 0);
        assert_eq!(
            pipe.take_audio_clear_event(),
            Some(ClientEvent::AudioClear {})
        );
        assert_eq!(pipe.take_audio_clear_event(), None);
        // Mic-only push while muted produces no chunk.
        assert!(pipe.push_pcm(&mic, None, t0).unwrap().is_none());
    }

    #[test]
    fn resampler_converts_mono_16k_to_stereo_48k() {
        let mono_16k = vec![0.0f32, 0.5, 1.0, 0.5];
        let stereo_48k = resample_to_48k_stereo(&mono_16k, 16_000, 1);
        assert_eq!(stereo_48k.len(), 4 * 3 * 2);
        assert_eq!(stereo_48k[0], stereo_48k[1]);
    }
}
