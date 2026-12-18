//! `NormalisableRange`, ported from `juce_NormalisableRange.h`.
//!
//! A range maps a "real" parameter value (say -24..24 dB) to and from the 0..1
//! value that hosts automate. Skew bends that mapping so more of the knob's
//! travel goes to one end of the range.

use crate::{jlimit, Float};
use std::sync::Arc;

type MapFn = Arc<dyn Fn(f32, f32, f32) -> f32 + Send + Sync>;

#[derive(Clone)]
pub struct NormalisableRange {
    pub start: f32,
    pub end: f32,
    pub interval: f32,
    pub skew: f32,
    pub symmetric_skew: bool,
    from_0_to_1: Option<MapFn>,
    to_0_to_1: Option<MapFn>,
    snap: Option<MapFn>,
}

impl std::fmt::Debug for NormalisableRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NormalisableRange")
            .field("start", &self.start)
            .field("end", &self.end)
            .field("interval", &self.interval)
            .field("skew", &self.skew)
            .field("symmetric_skew", &self.symmetric_skew)
            .finish()
    }
}

impl NormalisableRange {
    /// A continuous linear range.
    pub fn new(start: f32, end: f32) -> Self {
        Self::with_interval_and_skew(start, end, 0.0, 1.0, false)
    }

    /// A linear range that snaps to multiples of `interval` above `start`.
    pub fn with_interval(start: f32, end: f32, interval: f32) -> Self {
        Self::with_interval_and_skew(start, end, interval, 1.0, false)
    }

    pub fn with_interval_and_skew(start: f32, end: f32, interval: f32, skew: f32, symmetric_skew: bool) -> Self {
        let r = Self {
            start,
            end,
            interval,
            skew,
            symmetric_skew,
            from_0_to_1: None,
            to_0_to_1: None,
            snap: None,
        };
        r.check_invariants();
        r
    }

    /// A range with custom mapping functions, like JUCE's lambda constructor.
    /// Each function receives `(start, end, value)`.
    pub fn with_functions(
        start: f32,
        end: f32,
        from_0_to_1: impl Fn(f32, f32, f32) -> f32 + Send + Sync + 'static,
        to_0_to_1: impl Fn(f32, f32, f32) -> f32 + Send + Sync + 'static,
        snap: Option<Box<dyn Fn(f32, f32, f32) -> f32 + Send + Sync>>,
    ) -> Self {
        Self {
            start,
            end,
            interval: 0.0,
            skew: 1.0,
            symmetric_skew: false,
            from_0_to_1: Some(Arc::new(from_0_to_1)),
            to_0_to_1: Some(Arc::new(to_0_to_1)),
            snap: snap.map(|f| Arc::from(f) as MapFn),
        }
    }

    /// Picks a skew so that `centre` sits at the knob's halfway point.
    pub fn set_skew_for_centre(&mut self, centre: f32) {
        debug_assert!(centre > self.start && centre < self.end);
        self.symmetric_skew = false;
        self.skew = (0.5f32).ln() / ((centre - self.start) / (self.end - self.start)).ln();
        self.check_invariants();
    }

    pub fn length(&self) -> f32 {
        self.end - self.start
    }

    fn clamp01(v: f32) -> f32 {
        jlimit(0.0, 1.0, v)
    }

    /// Real value -> 0..1.
    pub fn convert_to_0_to_1(&self, v: f32) -> f32 {
        if let Some(f) = &self.to_0_to_1 {
            return Self::clamp01(f(self.start, self.end, v));
        }
        let proportion = Self::clamp01((v - self.start) / (self.end - self.start));
        if self.skew == 1.0 {
            return proportion;
        }
        if !self.symmetric_skew {
            return proportion.powf(self.skew);
        }
        let distance_from_middle = 2.0 * proportion - 1.0;
        (1.0 + distance_from_middle.abs().powf(self.skew) * if distance_from_middle < 0.0 { -1.0 } else { 1.0 }) / 2.0
    }

    /// 0..1 -> real value.
    pub fn convert_from_0_to_1(&self, proportion: f32) -> f32 {
        let mut proportion = Self::clamp01(proportion);
        if let Some(f) = &self.from_0_to_1 {
            return f(self.start, self.end, proportion);
        }
        if !self.symmetric_skew {
            if self.skew != 1.0 && proportion > 0.0 {
                proportion = (proportion.ln() / self.skew).exp();
            }
            return self.start + (self.end - self.start) * proportion;
        }
        let mut distance_from_middle = 2.0 * proportion - 1.0;
        if self.skew != 1.0 && distance_from_middle != 0.0 {
            distance_from_middle = (distance_from_middle.abs().ln() / self.skew).exp()
                * if distance_from_middle < 0.0 { -1.0 } else { 1.0 };
        }
        self.start + (self.end - self.start) / 2.0 * (1.0 + distance_from_middle)
    }

    /// Snaps a real value to the range's interval and clamps it.
    pub fn snap_to_legal_value(&self, v: f32) -> f32 {
        if let Some(f) = &self.snap {
            return f(self.start, self.end, v);
        }
        let mut v = v;
        if self.interval > 0.0 {
            v = self.start + self.interval * ((v - self.start) / self.interval + 0.5).floor();
        }
        if v <= self.start || self.end <= self.start {
            self.start
        } else if v >= self.end {
            self.end
        } else {
            v
        }
    }

    fn check_invariants(&self) {
        debug_assert!(self.end > self.start, "range end must be above start");
        debug_assert!(self.interval >= 0.0);
        debug_assert!(self.skew > 0.0);
    }
}

/// Generic helper used by DSP code that wants the same mapping in `f64`.
pub fn map_to_log10<T: Float>(value_0_to_1: T, log_min: T, log_max: T) -> T {
    let lmin = log_min.log10();
    let lmax = log_max.log10();
    T::from_f64(10.0).powf(value_0_to_1 * (lmax - lmin) + lmin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear() {
        let r = NormalisableRange::new(-24.0, 24.0);
        assert_eq!(r.convert_to_0_to_1(0.0), 0.5);
        assert_eq!(r.convert_from_0_to_1(0.25), -12.0);
    }

    #[test]
    fn skew_for_centre_puts_centre_at_half() {
        let mut r = NormalisableRange::new(20.0, 20000.0);
        r.set_skew_for_centre(1000.0);
        assert!((r.convert_to_0_to_1(1000.0) - 0.5).abs() < 1e-5);
        assert!((r.convert_from_0_to_1(0.5) - 1000.0).abs() < 0.05);
        for i in 0..=10 {
            let p = i as f32 / 10.0;
            assert!((r.convert_to_0_to_1(r.convert_from_0_to_1(p)) - p).abs() < 1e-4);
        }
    }

    #[test]
    fn symmetric_skew_round_trip() {
        let r = NormalisableRange::with_interval_and_skew(-1.0, 1.0, 0.0, 0.5, true);
        assert_eq!(r.convert_from_0_to_1(0.5), 0.0);
        for i in 0..=10 {
            let p = i as f32 / 10.0;
            assert!((r.convert_to_0_to_1(r.convert_from_0_to_1(p)) - p).abs() < 1e-5);
        }
    }

    #[test]
    fn snapping() {
        let r = NormalisableRange::with_interval(0.0, 10.0, 0.5);
        assert_eq!(r.snap_to_legal_value(3.3), 3.5);
        assert_eq!(r.snap_to_legal_value(-1.0), 0.0);
        assert_eq!(r.snap_to_legal_value(11.0), 10.0);
    }
}
