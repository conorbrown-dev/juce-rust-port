//! `SmoothedValue`, ported from `juce_SmoothedValue.h`.
//!
//! Used to ramp a parameter towards a new value over a number of samples so
//! changes don't click. Linear ramps add a fixed step each sample;
//! multiplicative ramps multiply by a fixed ratio (better for gains and
//! frequencies, but can't cross zero).

use crate::{approximately_equal, Float};
use std::marker::PhantomData;

pub trait SmoothingType: Default + Clone + Copy + Send + 'static {
    fn step_size<T: Float>(current: T, target: T, countdown: i32) -> T;
    fn next<T: Float>(current: T, step: T) -> T;
    fn skip<T: Float>(current: T, step: T, num_samples: i32) -> T;
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Linear;

#[derive(Default, Clone, Copy, Debug)]
pub struct Multiplicative;

impl SmoothingType for Linear {
    #[inline]
    fn step_size<T: Float>(current: T, target: T, countdown: i32) -> T {
        (target - current) / T::from_f64(countdown as f64)
    }
    #[inline]
    fn next<T: Float>(current: T, step: T) -> T {
        current + step
    }
    #[inline]
    fn skip<T: Float>(current: T, step: T, num_samples: i32) -> T {
        current + step * T::from_f64(num_samples as f64)
    }
}

impl SmoothingType for Multiplicative {
    #[inline]
    fn step_size<T: Float>(current: T, target: T, countdown: i32) -> T {
        ((target.abs().ln() - current.abs().ln()) / T::from_f64(countdown as f64)).exp()
    }
    #[inline]
    fn next<T: Float>(current: T, step: T) -> T {
        current * step
    }
    #[inline]
    fn skip<T: Float>(current: T, step: T, num_samples: i32) -> T {
        current * step.powi(num_samples)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SmoothedValue<T: Float, S: SmoothingType = Linear> {
    current: T,
    target: T,
    countdown: i32,
    step: T,
    steps_to_target: i32,
    _s: PhantomData<S>,
}

impl<T: Float, S: SmoothingType> Default for SmoothedValue<T, S> {
    fn default() -> Self {
        let init = if std::any::TypeId::of::<S>() == std::any::TypeId::of::<Multiplicative>() {
            T::ONE
        } else {
            T::ZERO
        };
        Self::new(init)
    }
}

impl<T: Float, S: SmoothingType> SmoothedValue<T, S> {
    pub fn new(initial: T) -> Self {
        Self {
            current: initial,
            target: initial,
            countdown: 0,
            step: T::ZERO,
            steps_to_target: 0,
            _s: PhantomData,
        }
    }

    /// Sets the ramp length from a sample rate and a time in seconds.
    pub fn reset(&mut self, sample_rate: f64, ramp_length_seconds: f64) {
        debug_assert!(sample_rate > 0.0 && ramp_length_seconds >= 0.0);
        self.reset_steps((ramp_length_seconds * sample_rate).floor() as i32);
    }

    /// Sets the ramp length in samples and jumps to the current target.
    pub fn reset_steps(&mut self, num_steps: i32) {
        self.steps_to_target = num_steps;
        self.set_current_and_target_value(self.target);
    }

    pub fn set_current_and_target_value(&mut self, value: T) {
        self.target = value;
        self.current = value;
        self.countdown = 0;
    }

    pub fn set_target_value(&mut self, value: T) {
        if approximately_equal(value, self.target) {
            return;
        }
        if self.steps_to_target <= 0 {
            self.set_current_and_target_value(value);
            return;
        }
        self.target = value;
        self.countdown = self.steps_to_target;
        self.step = S::step_size(self.current, self.target, self.countdown);
    }

    #[inline]
    pub fn is_smoothing(&self) -> bool {
        self.countdown > 0
    }

    #[inline]
    pub fn current_value(&self) -> T {
        self.current
    }

    #[inline]
    pub fn target_value(&self) -> T {
        self.target
    }

    pub fn num_samples_to_reach_target(&self) -> i32 {
        self.countdown
    }

    #[inline]
    pub fn next_value(&mut self) -> T {
        if !self.is_smoothing() {
            return self.target;
        }
        self.countdown -= 1;
        if self.is_smoothing() {
            self.current = S::next(self.current, self.step);
        } else {
            self.current = self.target;
        }
        self.current
    }

    pub fn skip(&mut self, num_samples: i32) -> T {
        if num_samples >= self.countdown {
            self.set_current_and_target_value(self.target);
            return self.target;
        }
        self.current = S::skip(self.current, self.step, num_samples);
        self.countdown -= num_samples;
        self.current
    }

    /// Multiplies each sample by the smoothed value.
    pub fn apply_gain(&mut self, samples: &mut [T]) {
        if self.is_smoothing() {
            for s in samples {
                *s *= self.next_value();
            }
        } else {
            let g = self.target;
            for s in samples {
                *s *= g;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_ramp_reaches_target_in_steps() {
        let mut sv = SmoothedValue::<f32, Linear>::new(0.0);
        sv.reset_steps(4);
        sv.set_target_value(1.0);
        let vals: Vec<f32> = (0..5).map(|_| sv.next_value()).collect();
        assert_eq!(vals, vec![0.25, 0.5, 0.75, 1.0, 1.0]);
        assert!(!sv.is_smoothing());
    }

    #[test]
    fn multiplicative_ramp() {
        let mut sv = SmoothedValue::<f64, Multiplicative>::new(1.0);
        sv.reset_steps(2);
        sv.set_target_value(4.0);
        assert!((sv.next_value() - 2.0).abs() < 1e-12);
        assert_eq!(sv.next_value(), 4.0);
    }

    #[test]
    fn reset_from_seconds() {
        let mut sv = SmoothedValue::<f32>::new(0.0);
        sv.reset(48000.0, 0.02);
        sv.set_target_value(1.0);
        assert_eq!(sv.num_samples_to_reach_target(), 960);
        assert_eq!(sv.skip(1000), 1.0);
    }
}
