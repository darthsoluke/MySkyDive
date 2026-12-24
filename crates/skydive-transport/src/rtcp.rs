use crate::config::DEFAULT_RTP_HISTORY_SIZE;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::json;
use skydive_protocol::TelemetryRecord;
use std::collections::VecDeque;

const DEFAULT_VIDEO_CLOCK_RATE_HZ: u32 = 90_000;
const DEFAULT_STATS_WINDOW: usize = 64;

/// RTCP Sender Report `(ntp_sec, ntp_frac, rtp_timestamp)` anchor sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SenderReportSample {
    pub ntp_sec: u32,
    pub ntp_frac: u32,
    pub rtp_timestamp: u32,
    pub ntp_ms: u64,
}

impl SenderReportSample {
    pub fn new(ntp_sec: u32, ntp_frac: u32, rtp_timestamp: u32) -> Self {
        Self {
            ntp_sec,
            ntp_frac,
            rtp_timestamp,
            ntp_ms: ntp_to_ms(ntp_sec, ntp_frac),
        }
    }
}

/// Converts a 64-bit NTP timestamp split into `(ntp_sec, ntp_frac)` to integer NTP milliseconds
/// with half-up rounding.
pub fn ntp_to_ms(ntp_sec: u32, ntp_frac: u32) -> u64 {
    let frac_ms = ((ntp_frac as u64) * 1_000 + (1u64 << 31)) >> 32;
    (ntp_sec as u64) * 1_000 + frac_ms
}

/// Aggregated moving-window RTCP RTT and jitter statistics for `telemetry.report`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct RtcpStats {
    pub rtt_ms_avg: Option<f64>,
    pub rtt_ms_min: Option<f64>,
    pub rtt_ms_max: Option<f64>,
    pub rtt_ms_latest: Option<f64>,
    pub jitter_ms_avg: Option<f64>,
    pub jitter_ms_latest: Option<f64>,
    pub rtt_samples: usize,
    pub jitter_samples: usize,
    pub last_sr_ntp_ms: Option<u64>,
    pub last_sr_rtp_timestamp: Option<u32>,
}

/// Maps RTP timestamps to NTP milliseconds using RTCP Sender Reports and maintains
/// moving-window RTT and jitter telemetry.
#[derive(Debug, Clone)]
pub struct NtpClockMapper {
    clock_rate_hz: u32,
    window_size: usize,
    anchor: Option<SenderReportSample>,
    rtt_window: VecDeque<f64>,
    jitter_window: VecDeque<f64>,
}

impl Default for NtpClockMapper {
    fn default() -> Self {
        Self::new(DEFAULT_VIDEO_CLOCK_RATE_HZ, DEFAULT_STATS_WINDOW)
    }
}

impl NtpClockMapper {
    pub fn new(clock_rate_hz: u32, window_size: usize) -> Self {
        Self {
            clock_rate_hz: clock_rate_hz.max(1),
            window_size: window_size.max(1),
            anchor: None,
            rtt_window: VecDeque::new(),
            jitter_window: VecDeque::new(),
        }
    }

    pub fn record_sender_report(&mut self, ntp_sec: u32, ntp_frac: u32, rtp_timestamp: u32) {
        self.anchor = Some(SenderReportSample::new(ntp_sec, ntp_frac, rtp_timestamp));
    }

    pub fn last_sender_report(&self) -> Option<SenderReportSample> {
        self.anchor
    }

    /// Derives `input_video_capture_ntp_ms` from an RTP timestamp relative to the latest SR.
    /// Correctly handles 32-bit RTP timestamp wraparound via signed wrapping delta.
    pub fn rtp_to_ntp_ms(&self, rtp_timestamp: u32) -> Option<u64> {
        let anchor = self.anchor?;
        let delta_ticks = rtp_timestamp.wrapping_sub(anchor.rtp_timestamp) as i32;
        let delta_ms = ((delta_ticks as f64) * 1_000.0 / (self.clock_rate_hz as f64)).round() as i64;
        if delta_ms >= 0 {
            Some(anchor.ntp_ms.saturating_add(delta_ms as u64))
        } else {
            Some(anchor.ntp_ms.saturating_sub(delta_ms.unsigned_abs()))
        }
    }

    pub fn record_rtt_ms(&mut self, rtt_ms: f64) {
        if !rtt_ms.is_finite() || rtt_ms < 0.0 {
            return;
        }
        if self.rtt_window.len() >= self.window_size {
            self.rtt_window.pop_front();
        }
        self.rtt_window.push_back(rtt_ms);
    }

    pub fn record_jitter_ms(&mut self, jitter_ms: f64) {
        if !jitter_ms.is_finite() || jitter_ms < 0.0 {
            return;
        }
        if self.jitter_window.len() >= self.window_size {
            self.jitter_window.pop_front();
        }
        self.jitter_window.push_back(jitter_ms);
    }

    pub fn stats(&self) -> RtcpStats {
        let rtt_samples = self.rtt_window.len();
        let (rtt_ms_avg, rtt_ms_min, rtt_ms_max, rtt_ms_latest) = if rtt_samples > 0 {
            let mut sum = 0.0;
            let mut min = f64::INFINITY;
            let mut max = f64::NEG_INFINITY;
            for &v in &self.rtt_window {
                sum += v;
                if v < min {
                    min = v;
                }
                if v > max {
                    max = v;
                }
            }
            (
                Some(sum / rtt_samples as f64),
                Some(min),
                Some(max),
                self.rtt_window.back().copied(),
            )
        } else {
            (None, None, None, None)
        };

        let jitter_samples = self.jitter_window.len();
        let (jitter_ms_avg, jitter_ms_latest) = if jitter_samples > 0 {
            let sum: f64 = self.jitter_window.iter().copied().sum();
            (
                Some(sum / jitter_samples as f64),
                self.jitter_window.back().copied(),
            )
        } else {
            (None, None)
        };

        RtcpStats {
            rtt_ms_avg,
            rtt_ms_min,
            rtt_ms_max,
            rtt_ms_latest,
            jitter_ms_avg,
            jitter_ms_latest,
            rtt_samples,
            jitter_samples,
            last_sr_ntp_ms: self.anchor.map(|a| a.ntp_ms),
            last_sr_rtp_timestamp: self.anchor.map(|a| a.rtp_timestamp),
        }
    }

    /// Formats the current moving-window RTCP stats as a Skydive `TelemetryRecord`.
    pub fn to_telemetry_record(&self, observed_at_ntp_ms: u64) -> TelemetryRecord {
        let stats = self.stats();
        TelemetryRecord {
            record_type: "webrtc.rtcp_stats".to_string(),
            observed_at_ntp_ms,
            data: json!(stats),
        }
    }
}

/// Stored RTP packet metadata and payload for NACK retransmission lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RtpPacketRecord {
    pub seq: u16,
    pub rtp_timestamp: u32,
    pub ntp_ms: u64,
    pub ssrc: u32,
    pub payload: Bytes,
}

/// Fixed-capacity ring buffer (default 1,024 packets) for O(1) NACK retransmission lookup.
#[derive(Debug, Clone)]
pub struct RtpHistoryRing {
    slots: Vec<Option<RtpPacketRecord>>,
    occupied: usize,
    evictions: u64,
}

impl Default for RtpHistoryRing {
    fn default() -> Self {
        Self::new(DEFAULT_RTP_HISTORY_SIZE)
    }
}

impl RtpHistoryRing {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            slots: vec![None; cap],
            occupied: 0,
            evictions: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn len(&self) -> usize {
        self.occupied
    }

    pub fn is_empty(&self) -> bool {
        self.occupied == 0
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn insert(&mut self, packet: RtpPacketRecord) {
        let idx = (packet.seq as usize) % self.slots.len();
        if self.slots[idx].is_some() {
            self.evictions += 1;
        } else {
            self.occupied += 1;
        }
        self.slots[idx] = Some(packet);
    }

    pub fn get(&self, seq: u16) -> Option<&RtpPacketRecord> {
        let idx = (seq as usize) % self.slots.len();
        self.slots[idx].as_ref().filter(|pkt| pkt.seq == seq)
    }

    pub fn get_many(&self, seqs: &[u16]) -> Vec<RtpPacketRecord> {
        seqs.iter()
            .filter_map(|&seq| self.get(seq).cloned())
            .collect()
    }

    pub fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
        self.occupied = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ntp_sr_conversion_and_rtp_wraparound() {
        let mut mapper = NtpClockMapper::new(90_000, 4);
        assert_eq!(mapper.rtp_to_ntp_ms(12345), None);

        // 0x8000_0000 fractional NTP == 500 ms.
        mapper.record_sender_report(3_900_000_000, 0x8000_0000, u32::MAX - 45_000 + 1);
        let anchor_ms = 3_900_000_000u64 * 1_000 + 500;
        assert_eq!(mapper.last_sender_report().unwrap().ntp_ms, anchor_ms);

        // +90,000 ticks crosses u32 wraparound -> +1,000 ms.
        let wrapped_rtp = 45_000u32;
        assert_eq!(mapper.rtp_to_ntp_ms(wrapped_rtp), Some(anchor_ms + 1_000));

        // -90,000 ticks -> -1,000 ms.
        let earlier_rtp = (u32::MAX - 45_000 + 1).wrapping_sub(90_000);
        assert_eq!(mapper.rtp_to_ntp_ms(earlier_rtp), Some(anchor_ms - 1_000));
    }

    #[test]
    fn moving_window_rtt_and_jitter_stats() {
        let mut mapper = NtpClockMapper::new(90_000, 3);
        mapper.record_rtt_ms(10.0);
        mapper.record_rtt_ms(20.0);
        mapper.record_rtt_ms(30.0);
        mapper.record_rtt_ms(40.0); // evicts 10.0 -> [20, 30, 40]
        mapper.record_jitter_ms(2.0);
        mapper.record_jitter_ms(4.0);

        let stats = mapper.stats();
        assert_eq!(stats.rtt_samples, 3);
        assert_eq!(stats.rtt_ms_min, Some(20.0));
        assert_eq!(stats.rtt_ms_max, Some(40.0));
        assert_eq!(stats.rtt_ms_avg, Some(30.0));
        assert_eq!(stats.rtt_ms_latest, Some(40.0));
        assert_eq!(stats.jitter_samples, 2);
        assert_eq!(stats.jitter_ms_avg, Some(3.0));
        assert_eq!(stats.jitter_ms_latest, Some(4.0));

        let rec = mapper.to_telemetry_record(123_456);
        assert_eq!(rec.record_type, "webrtc.rtcp_stats");
        assert_eq!(rec.observed_at_ntp_ms, 123_456);
    }

    #[test]
    fn rtp_history_ring_tracks_1024_packets_and_evicts() {
        let mut ring = RtpHistoryRing::default();
        assert_eq!(ring.capacity(), 1_024);

        for seq in 0u16..1_024 {
            ring.insert(RtpPacketRecord {
                seq,
                rtp_timestamp: seq as u32 * 3_000,
                ntp_ms: 1_000 + seq as u64,
                ssrc: 0xDEAD_BEEF,
                payload: Bytes::from_static(b"pkt"),
            });
        }
        assert_eq!(ring.len(), 1_024);
        assert_eq!(ring.evictions(), 0);
        assert!(ring.get(0).is_some());
        assert!(ring.get(1_023).is_some());

        // Overwrites slot 0 with seq 1024.
        ring.insert(RtpPacketRecord {
            seq: 1_024,
            rtp_timestamp: 1_024 * 3_000,
            ntp_ms: 2_024,
            ssrc: 0xDEAD_BEEF,
            payload: Bytes::from_static(b"new"),
        });
        assert_eq!(ring.evictions(), 1);
        assert!(ring.get(0).is_none());
        assert_eq!(ring.get(1_024).unwrap().payload, Bytes::from_static(b"new"));
        assert_eq!(ring.get_many(&[0, 5, 1_024]).len(), 2);
    }
}
