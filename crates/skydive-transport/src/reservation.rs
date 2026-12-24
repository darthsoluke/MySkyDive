use crate::TransportError;
use chrono::{DateTime, Utc};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use skydive_protocol::SignalingAnswerResponse;
use std::collections::VecDeque;
use std::time::Duration;

pub const CACHE_EXPIRES_AT_HEADER: &str = "OpenAI-Cache-Expires-At";

/// Pre-reserved 0-RTT SDP answer and session metadata cached from `POST /realtime/sd`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RtcReservation {
    pub session_id: String,
    pub answer: SignalingAnswerResponse,
    pub created_at: DateTime<Utc>,
    pub expires_at: DateTime<Utc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_header_raw: Option<String>,
}

impl RtcReservation {
    pub fn new(
        answer: SignalingAnswerResponse,
        expires_at: DateTime<Utc>,
        cache_header_raw: Option<String>,
    ) -> Self {
        Self::new_at(answer, Utc::now(), expires_at, cache_header_raw)
    }

    pub fn new_at(
        answer: SignalingAnswerResponse,
        created_at: DateTime<Utc>,
        expires_at: DateTime<Utc>,
        cache_header_raw: Option<String>,
    ) -> Self {
        Self {
            session_id: answer.session.id.clone(),
            answer,
            created_at,
            expires_at,
            cache_header_raw,
        }
    }

    /// Attempts to construct a reservation from a signaling answer and optional
    /// `OpenAI-Cache-Expires-At` HTTP header value.
    pub fn from_response(
        answer: SignalingAnswerResponse,
        cache_expires_header: Option<&str>,
    ) -> Option<Self> {
        let raw = cache_expires_header?.trim();
        if raw.is_empty() {
            return None;
        }
        let expires_at = parse_cache_expires_at(raw).ok()?;
        Some(Self::new(answer, expires_at, Some(raw.to_string())))
    }

    pub fn is_fresh(&self) -> bool {
        self.is_fresh_at(Utc::now())
    }

    pub fn is_fresh_at(&self, now: DateTime<Utc>) -> bool {
        now < self.expires_at
    }

    pub fn remaining_ttl_at(&self, now: DateTime<Utc>) -> Duration {
        let delta = self.expires_at - now;
        delta.to_std().unwrap_or(Duration::ZERO)
    }
}

/// Parses an `OpenAI-Cache-Expires-At` header supporting RFC 3339, RFC 2822 / HTTP-date,
/// and Unix epoch timestamps (seconds or milliseconds).
pub fn parse_cache_expires_at(raw: &str) -> Result<DateTime<Utc>, TransportError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(TransportError::InvalidHeader(format!(
            "{CACHE_EXPIRES_AT_HEADER} is empty"
        )));
    }

    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Ok(dt.with_timezone(&Utc));
    }

    if let Ok(dt) = DateTime::parse_from_rfc2822(trimmed) {
        return Ok(dt.with_timezone(&Utc));
    }

    if let Ok(num) = trimmed.parse::<i64>() {
        // Distinguish millisecond timestamps (>= ~2001-09-09 in ms) from second timestamps.
        let dt = if num.abs() >= 1_000_000_000_000 {
            DateTime::from_timestamp_millis(num)
        } else {
            DateTime::from_timestamp(num, 0)
        };
        if let Some(parsed) = dt {
            return Ok(parsed);
        }
    }

    Err(TransportError::InvalidHeader(format!(
        "unrecognized {CACHE_EXPIRES_AT_HEADER} value: '{trimmed}'"
    )))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ReservationMetrics {
    pub stores: u64,
    pub hits: u64,
    pub misses: u64,
    pub expired: u64,
    pub stun_fallbacks: u64,
}

struct PoolState {
    queue: VecDeque<RtcReservation>,
    metrics: ReservationMetrics,
}

/// Thread-safe single-slot or multi-slot pool for 0-RTT pre-reserved RTC answers.
pub struct ReservationPool {
    max_capacity: usize,
    state: Mutex<PoolState>,
}

impl Default for ReservationPool {
    fn default() -> Self {
        Self::new()
    }
}

impl ReservationPool {
    /// Creates a single-slot reservation pool.
    pub fn new() -> Self {
        Self::with_capacity(1)
    }

    /// Creates a reservation pool holding up to `max_capacity` entries (minimum 1).
    pub fn with_capacity(max_capacity: usize) -> Self {
        Self {
            max_capacity: max_capacity.max(1),
            state: Mutex::new(PoolState {
                queue: VecDeque::new(),
                metrics: ReservationMetrics::default(),
            }),
        }
    }

    pub fn store(&self, reservation: RtcReservation) {
        let mut state = self.state.lock();
        while state.queue.len() >= self.max_capacity {
            state.queue.pop_front();
        }
        state.queue.push_back(reservation);
        state.metrics.stores += 1;
    }

    pub fn take_fresh(&self) -> Option<RtcReservation> {
        self.take_fresh_at(Utc::now())
    }

    pub fn take_fresh_at(&self, now: DateTime<Utc>) -> Option<RtcReservation> {
        let mut state = self.state.lock();
        while let Some(candidate) = state.queue.pop_front() {
            if candidate.is_fresh_at(now) {
                state.metrics.hits += 1;
                return Some(candidate);
            }
            state.metrics.expired += 1;
        }
        state.metrics.misses += 1;
        None
    }

    /// Invalidates cached reservations after a STUN/ICE rejection and records a fallback.
    /// When `session_id` is `Some`, only matching entries are dropped; otherwise all are cleared.
    pub fn invalidate_on_stun_reject(&self, session_id: Option<&str>) -> usize {
        let mut state = self.state.lock();
        let removed = match session_id {
            Some(target) => {
                let before = state.queue.len();
                state.queue.retain(|item| item.session_id != target);
                before - state.queue.len()
            }
            None => {
                let count = state.queue.len();
                state.queue.clear();
                count
            }
        };
        state.metrics.stun_fallbacks += 1;
        removed
    }

    pub fn metrics(&self) -> ReservationMetrics {
        self.state.lock().metrics
    }

    pub fn len(&self) -> usize {
        self.state.lock().queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        self.state.lock().queue.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration as ChronoDuration;
    use skydive_protocol::{SignalingSessionId, TransportAnswer};

    fn sample_answer(id: &str) -> SignalingAnswerResponse {
        SignalingAnswerResponse {
            session: SignalingSessionId { id: id.to_string() },
            transport: TransportAnswer {
                transport_type: "webrtc".to_string(),
                sdp: "v=0\r\n".to_string(),
            },
        }
    }

    #[test]
    fn parses_cache_expires_at_formats() {
        let rfc3339 = parse_cache_expires_at("2026-12-23T12:00:00Z").unwrap();
        assert_eq!(rfc3339.timestamp(), 1_798_027_200);

        let rfc2822 = parse_cache_expires_at("Wed, 23 Dec 2026 12:00:00 +0000").unwrap();
        assert_eq!(rfc2822, rfc3339);

        let unix_secs = parse_cache_expires_at("1798027200").unwrap();
        assert_eq!(unix_secs, rfc3339);

        let unix_ms = parse_cache_expires_at("1798027200000").unwrap();
        assert_eq!(unix_ms, rfc3339);
    }

    #[test]
    fn pool_handles_hit_expiry_and_stun_fallback() {
        let pool = ReservationPool::with_capacity(2);
        let now = DateTime::from_timestamp(1_798_027_200, 0).unwrap();

        // Empty miss
        assert!(pool.take_fresh_at(now).is_none());
        assert_eq!(pool.metrics().misses, 1);

        // Fresh hit
        let fresh = RtcReservation::new_at(
            sample_answer("ses_fresh"),
            now,
            now + ChronoDuration::seconds(30),
            None,
        );
        pool.store(fresh);
        let got = pool.take_fresh_at(now + ChronoDuration::seconds(5)).unwrap();
        assert_eq!(got.session_id, "ses_fresh");
        assert_eq!(pool.metrics().hits, 1);

        // Expired skipped -> miss
        let expired = RtcReservation::new_at(
            sample_answer("ses_old"),
            now - ChronoDuration::seconds(20),
            now - ChronoDuration::seconds(1),
            None,
        );
        pool.store(expired);
        assert!(pool.take_fresh_at(now).is_none());
        assert_eq!(pool.metrics().expired, 1);
        assert_eq!(pool.metrics().misses, 2);

        // STUN reject invalidation
        let r1 = RtcReservation::new_at(
            sample_answer("ses_reject"),
            now,
            now + ChronoDuration::seconds(60),
            None,
        );
        let r2 = RtcReservation::new_at(
            sample_answer("ses_keep"),
            now,
            now + ChronoDuration::seconds(60),
            None,
        );
        pool.store(r1);
        pool.store(r2);
        assert_eq!(pool.invalidate_on_stun_reject(Some("ses_reject")), 1);
        assert_eq!(pool.metrics().stun_fallbacks, 1);
        assert_eq!(pool.take_fresh_at(now).unwrap().session_id, "ses_keep");
    }
}
