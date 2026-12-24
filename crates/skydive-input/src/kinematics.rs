use skydive_protocol::{
    CursorSpeedPreset, MouseButton, Point2D, CURSOR_BALANCED_PTS_PER_SEC,
    CURSOR_DELIBERATE_PTS_PER_SEC, CURSOR_LOG_REF_DISTANCE_PTS,
};
use std::time::Duration;

/// A single interpolated cursor waypoint relative to the start of a move or drag.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionStep {
    pub x: f64,
    pub y: f64,
    pub offset: Duration,
}

/// Planned drag trajectory preserving the mouse button and waypoints.
#[derive(Debug, Clone, PartialEq)]
pub struct DragPlan {
    pub button: MouseButton,
    pub from: Point2D,
    pub to: Point2D,
    pub steps: Vec<MotionStep>,
}

impl DragPlan {
    pub fn total_duration(&self) -> Duration {
        self.steps
            .last()
            .map(|step| step.offset)
            .unwrap_or(Duration::ZERO)
    }
}

/// Pointer acceleration curve compensation for 3D apps and games.
#[derive(Debug, Clone, PartialEq)]
pub enum AccelerationCurve {
    /// Constant gain multiplier applied uniformly to all relative deltas.
    Linear { gain: f64 },
    /// Piecewise-linear lookup table mapping `(delta_magnitude, gain)`.
    /// Points are sorted by magnitude internally when evaluated; endpoints clamp.
    Table { points: Vec<(f64, f64)> },
    /// Parametric threshold/power curve:
    /// `gain = base_gain` when `mag <= threshold`, otherwise scaled by `(mag / threshold)^exponent`
    /// and clamped to `max_gain`.
    Parametric {
        base_gain: f64,
        exponent: f64,
        threshold: f64,
        max_gain: f64,
    },
}

impl Default for AccelerationCurve {
    fn default() -> Self {
        Self::Linear { gain: 1.0 }
    }
}

impl AccelerationCurve {
    /// Evaluates the forward gain multiplier for an input raw delta magnitude.
    pub fn gain_at(&self, magnitude: f64) -> f64 {
        let mag = if magnitude.is_finite() {
            magnitude.abs()
        } else {
            0.0
        };
        match self {
            AccelerationCurve::Linear { gain } => sanitize_gain(*gain),
            AccelerationCurve::Table { points } => {
                if points.is_empty() {
                    return 1.0;
                }
                let mut sorted: Vec<(f64, f64)> = points
                    .iter()
                    .copied()
                    .filter(|(x, y)| x.is_finite() && y.is_finite())
                    .collect();
                if sorted.is_empty() {
                    return 1.0;
                }
                sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
                if mag <= sorted[0].0 {
                    return sanitize_gain(sorted[0].1);
                }
                if let Some(last) = sorted.last() {
                    if mag >= last.0 {
                        return sanitize_gain(last.1);
                    }
                }
                for window in sorted.windows(2) {
                    let (x0, g0) = window[0];
                    let (x1, g1) = window[1];
                    if mag >= x0 && mag <= x1 {
                        let span = x1 - x0;
                        if span <= f64::EPSILON {
                            return sanitize_gain(g1);
                        }
                        let t = (mag - x0) / span;
                        return sanitize_gain(g0 + t * (g1 - g0));
                    }
                }
                sanitize_gain(sorted.last().map(|p| p.1).unwrap_or(1.0))
            }
            AccelerationCurve::Parametric {
                base_gain,
                exponent,
                threshold,
                max_gain,
            } => {
                let base = sanitize_gain(*base_gain);
                let cap = sanitize_gain(*max_gain).max(base);
                let thresh = threshold.max(f64::EPSILON);
                if mag <= thresh {
                    base
                } else {
                    let factor = (mag / thresh).powf(exponent.max(0.0));
                    (base * factor).clamp(base, cap)
                }
            }
        }
    }

    /// Forward model: maps a raw OS input delta to the effective accelerated delta.
    pub fn apply(&self, raw_dx: f64, raw_dy: f64) -> (f64, f64) {
        let mag = raw_dx.hypot(raw_dy);
        if mag <= f64::EPSILON {
            return (0.0, 0.0);
        }
        let gain = self.gain_at(mag);
        (raw_dx * gain, raw_dy * gain)
    }

    /// Inverse model: computes the raw delta to inject so that after acceleration
    /// the resulting delta matches `(desired_dx, desired_dy)`.
    pub fn compensate(&self, desired_dx: f64, desired_dy: f64) -> (f64, f64) {
        let desired_mag = desired_dx.hypot(desired_dy);
        if desired_mag <= f64::EPSILON || !desired_mag.is_finite() {
            return (0.0, 0.0);
        }

        let raw_mag = match self {
            AccelerationCurve::Linear { gain } => desired_mag / sanitize_gain(*gain),
            AccelerationCurve::Table { .. } | AccelerationCurve::Parametric { .. } => {
                solve_inverse_magnitude(self, desired_mag)
            }
        };

        let scale = raw_mag / desired_mag;
        (desired_dx * scale, desired_dy * scale)
    }
}

fn sanitize_gain(gain: f64) -> f64 {
    if gain.is_finite() && gain > f64::EPSILON {
        gain
    } else {
        1.0
    }
}

fn solve_inverse_magnitude(curve: &AccelerationCurve, desired_mag: f64) -> f64 {
    let mut lo = 0.0_f64;
    let mut hi = desired_mag.max(1.0);
    // Expand upper bound until apply(hi) >= desired_mag (bounded loop for safety).
    for _ in 0..64 {
        if hi * curve.gain_at(hi) >= desired_mag {
            break;
        }
        hi *= 2.0;
    }

    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        let out = mid * curve.gain_at(mid);
        if (out - desired_mag).abs() <= 1e-9 * desired_mag.max(1.0) {
            return mid;
        }
        if out < desired_mag {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Cursor motion planner implementing Skydive's logarithmic calibration,
/// explicit linear SPEED overrides, and acceleration curve compensation.
#[derive(Debug, Clone, PartialEq)]
pub struct CursorKinematics {
    pub deliberate_pts_per_sec: f64,
    pub balanced_pts_per_sec: f64,
    pub log_ref_distance_pts: f64,
    pub step_interval_ms: f64,
    pub max_steps: usize,
    pub acceleration: AccelerationCurve,
}

impl Default for CursorKinematics {
    fn default() -> Self {
        Self {
            deliberate_pts_per_sec: CURSOR_DELIBERATE_PTS_PER_SEC,
            balanced_pts_per_sec: CURSOR_BALANCED_PTS_PER_SEC,
            log_ref_distance_pts: CURSOR_LOG_REF_DISTANCE_PTS,
            step_interval_ms: 8.0,
            max_steps: 240,
            acceleration: AccelerationCurve::default(),
        }
    }
}

impl CursorKinematics {
    pub fn with_acceleration(mut self, curve: AccelerationCurve) -> Self {
        self.acceleration = curve;
        self
    }

    /// Returns the calibrated rate in pt/s for the preset, or `None` for immediate `Fast`.
    pub fn rate_for_preset(&self, preset: CursorSpeedPreset) -> Option<f64> {
        match preset {
            CursorSpeedPreset::Deliberate => Some(self.deliberate_pts_per_sec),
            CursorSpeedPreset::Balanced => Some(self.balanced_pts_per_sec),
            CursorSpeedPreset::Fast => None,
        }
    }

    /// Computes total move duration:
    /// - Explicit `speed`: linear `distance / speed`; any speed `> 5200 pt/s` teleports immediately.
    /// - Preset `Fast`: immediate teleport (`Duration::ZERO`).
    /// - Preset `Balanced` / `Deliberate`: logarithmic curve calibrated at `600 pt` so that
    ///   at `distance == 600 pt`, duration equals exactly `600 / rate`.
    pub fn duration_for_move(
        &self,
        distance: f64,
        preset: CursorSpeedPreset,
        explicit_speed: Option<f64>,
    ) -> Duration {
        if !distance.is_finite() || distance <= f64::EPSILON {
            return Duration::ZERO;
        }

        if let Some(speed) = explicit_speed {
            if !speed.is_finite() || speed <= 0.0 || speed > self.balanced_pts_per_sec {
                return Duration::ZERO;
            }
            return Duration::from_secs_f64(distance / speed);
        }

        let Some(rate) = self.rate_for_preset(preset) else {
            return Duration::ZERO;
        };
        if !rate.is_finite() || rate <= f64::EPSILON {
            return Duration::ZERO;
        }

        let d_ref = self.log_ref_distance_pts.max(f64::EPSILON);
        let ref_secs = d_ref / rate;
        let log_scale = (1.0 + distance / d_ref).ln() / std::f64::consts::LN_2;
        Duration::from_secs_f64((ref_secs * log_scale).max(0.0))
    }

    /// Plans interpolated waypoints from `from` to `to` with relative `Duration` offsets.
    /// Immediate moves (`Fast`, zero distance, or explicit speed `> 5200 pt/s`) emit a single
    /// step directly at `to` with `Duration::ZERO`.
    pub fn plan_move_path(
        &self,
        from: Point2D,
        to: Point2D,
        preset: CursorSpeedPreset,
        explicit_speed: Option<f64>,
    ) -> Vec<MotionStep> {
        let dx = to[0] - from[0];
        let dy = to[1] - from[1];
        let distance = dx.hypot(dy);
        let total = self.duration_for_move(distance, preset, explicit_speed);

        if total.is_zero() {
            return vec![MotionStep {
                x: to[0],
                y: to[1],
                offset: Duration::ZERO,
            }];
        }

        let interval_ms = self.step_interval_ms.max(1.0);
        let raw_steps = (total.as_secs_f64() * 1000.0 / interval_ms).ceil() as usize;
        let steps = raw_steps.clamp(2, self.max_steps.max(2));

        let mut path = Vec::with_capacity(steps);
        let total_secs = total.as_secs_f64();
        for i in 1..=steps {
            let t = i as f64 / steps as f64;
            // Minimum-jerk reach with zero velocity and acceleration at each endpoint.
            let eased = t * t * t * (10.0 + t * (-15.0 + 6.0 * t));
            let (x, y) = if i == steps {
                (to[0], to[1])
            } else {
                (from[0] + dx * eased, from[1] + dy * eased)
            };
            let offset = if i == steps {
                total
            } else {
                Duration::from_secs_f64(total_secs * t)
            };
            path.push(MotionStep { x, y, offset });
        }
        path
    }

    /// Plans a drag trajectory from `from` to `to` for `button`.
    /// When `speed` is omitted, defaults to `CursorSpeedPreset::Balanced` logarithmic timing.
    pub fn plan_drag_path(
        &self,
        from: Point2D,
        to: Point2D,
        button: MouseButton,
        speed: Option<f64>,
    ) -> DragPlan {
        let dx = to[0] - from[0];
        let dy = to[1] - from[1];
        let distance = dx.hypot(dy);
        let total = self.duration_for_move(distance, CursorSpeedPreset::Balanced, speed);

        let steps = if total.is_zero() {
            vec![MotionStep {
                x: to[0],
                y: to[1],
                offset: Duration::ZERO,
            }]
        } else {
            let interval_ms = self.step_interval_ms.max(1.0);
            let raw_steps = (total.as_secs_f64() * 1000.0 / interval_ms).ceil() as usize;
            let count = raw_steps.clamp(2, self.max_steps.max(2));
            let total_secs = total.as_secs_f64();
            let mut v = Vec::with_capacity(count);
            for i in 1..=count {
                let t = i as f64 / count as f64;
                // Linear interpolation keeps drag selection/drawing uniform.
                let (x, y) = if i == count {
                    (to[0], to[1])
                } else {
                    (from[0] + dx * t, from[1] + dy * t)
                };
                let offset = if i == count {
                    total
                } else {
                    Duration::from_secs_f64(total_secs * t)
                };
                v.push(MotionStep { x, y, offset });
            }
            v
        };

        DragPlan {
            button,
            from,
            to,
            steps,
        }
    }

    /// Computes raw relative delta compensating for the configured pointer acceleration curve.
    pub fn compensate_relative_delta(&self, desired_dx: f64, desired_dy: f64) -> (f64, f64) {
        self.acceleration.compensate(desired_dx, desired_dy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_preset_teleports_immediately() {
        let kin = CursorKinematics::default();
        let path = kin.plan_move_path([0.0, 0.0], [1200.0, 500.0], CursorSpeedPreset::Fast, None);
        assert_eq!(path.len(), 1);
        assert_eq!(path[0].x, 1200.0);
        assert_eq!(path[0].y, 500.0);
        assert_eq!(path[0].offset, Duration::ZERO);
    }

    #[test]
    fn logarithmic_calibration_matches_rates_at_600pt() {
        let kin = CursorKinematics::default();
        let balanced = kin.duration_for_move(600.0, CursorSpeedPreset::Balanced, None);
        let deliberate = kin.duration_for_move(600.0, CursorSpeedPreset::Deliberate, None);
        let expected_balanced = 600.0 / 5200.0;
        let expected_deliberate = 600.0 / 2600.0;

        assert!((balanced.as_secs_f64() - expected_balanced).abs() < 1e-6);
        assert!((deliberate.as_secs_f64() - expected_deliberate).abs() < 1e-6);
        assert!((deliberate.as_secs_f64() / balanced.as_secs_f64() - 2.0).abs() < 1e-6);

        // At 1200 pt (2x reference), logarithmic growth is strictly sub-linear (< 2x duration).
        let balanced_1200 = kin.duration_for_move(1200.0, CursorSpeedPreset::Balanced, None);
        assert!(balanced_1200.as_secs_f64() > balanced.as_secs_f64());
        assert!(balanced_1200.as_secs_f64() < 2.0 * balanced.as_secs_f64());
    }

    #[test]
    fn explicit_speed_uses_linear_timing_and_above_5200_teleports() {
        let kin = CursorKinematics::default();
        let d = kin.duration_for_move(1000.0, CursorSpeedPreset::Deliberate, Some(2000.0));
        assert!((d.as_secs_f64() - 0.5).abs() < 1e-6);

        let instant = kin.plan_move_path(
            [10.0, 20.0],
            [1010.0, 20.0],
            CursorSpeedPreset::Deliberate,
            Some(5200.1),
        );
        assert_eq!(instant.len(), 1);
        assert_eq!(instant[0].offset, Duration::ZERO);
        assert_eq!((instant[0].x, instant[0].y), (1010.0, 20.0));

        // Exactly 5200 pt/s is still linear timed.
        let boundary = kin.duration_for_move(5200.0, CursorSpeedPreset::Fast, Some(5200.0));
        assert!((boundary.as_secs_f64() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn move_and_drag_paths_are_monotonic_and_land_exactly() {
        let kin = CursorKinematics::default();
        let path = kin.plan_move_path(
            [100.0, 100.0],
            [700.0, 100.0],
            CursorSpeedPreset::Balanced,
            None,
        );
        assert!(path.len() >= 2);
        for w in path.windows(2) {
            assert!(w[1].offset > w[0].offset);
            assert!(w[1].x >= w[0].x);
        }
        let last = path.last().unwrap();
        assert_eq!((last.x, last.y), (700.0, 100.0));

        let drag = kin.plan_drag_path([0.0, 0.0], [400.0, 300.0], MouseButton::Left, Some(1000.0));
        assert_eq!(drag.button, MouseButton::Left);
        assert!((drag.total_duration().as_secs_f64() - 0.5).abs() < 1e-6);
        let dlast = drag.steps.last().unwrap();
        assert_eq!((dlast.x, dlast.y), (400.0, 300.0));
    }

    #[test]
    fn acceleration_curves_invert_accurately() {
        let linear = AccelerationCurve::Linear { gain: 2.5 };
        let (rx, ry) = linear.compensate(50.0, -25.0);
        let (ax, ay) = linear.apply(rx, ry);
        assert!((ax - 50.0).abs() < 1e-6);
        assert!((ay + 25.0).abs() < 1e-6);

        let table = AccelerationCurve::Table {
            points: vec![(0.0, 1.0), (10.0, 1.5), (50.0, 3.0), (100.0, 4.0)],
        };
        let (rx, ry) = table.compensate(120.0, 90.0);
        let (ax, ay) = table.apply(rx, ry);
        assert!((ax - 120.0).abs() < 1e-4);
        assert!((ay - 90.0).abs() < 1e-4);

        let parametric = AccelerationCurve::Parametric {
            base_gain: 1.0,
            exponent: 0.5,
            threshold: 8.0,
            max_gain: 4.0,
        };
        let (rx, ry) = parametric.compensate(80.0, -60.0);
        let (ax, ay) = parametric.apply(rx, ry);
        assert!((ax - 80.0).abs() < 1e-4);
        assert!((ay + 60.0).abs() < 1e-4);
    }
}
