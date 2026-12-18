//! Compressor, noise gate and limiter, from JUCE's `juce_Compressor`,
//! `juce_NoiseGate` and `juce_Limiter`.

use crate::ballistics::{BallisticsFilter, LevelCalculationType};
use crate::block::AudioBlock;
use crate::spec::ProcessSpec;
use ferrite_core::{Decibels, Float, SmoothedValue};

/// A feed-forward compressor with a hard knee.
#[derive(Debug, Clone)]
pub struct Compressor<T: Float> {
    envelope: BallisticsFilter<T>,
    sample_rate: f64,
    threshold_db: T,
    threshold: T,
    threshold_inverse: T,
    ratio: T,
    ratio_inverse: T,
    attack_ms: T,
    release_ms: T,
}

impl<T: Float> Default for Compressor<T> {
    fn default() -> Self {
        let mut c = Self {
            envelope: BallisticsFilter::new(),
            sample_rate: 44100.0,
            threshold_db: T::ZERO,
            threshold: T::ONE,
            threshold_inverse: T::ONE,
            ratio: T::ONE,
            ratio_inverse: T::ONE,
            attack_ms: T::ONE,
            release_ms: T::from_f64(100.0),
        };
        c.update();
        c
    }
}

impl<T: Float> Compressor<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_threshold(&mut self, db: T) {
        self.threshold_db = db;
        self.update();
    }

    /// Ratio, 1 or more. 4 means 4 dB over the threshold comes out as 1 dB.
    pub fn set_ratio(&mut self, ratio: T) {
        assert!(ratio >= T::ONE);
        self.ratio = ratio;
        self.update();
    }

    pub fn set_attack(&mut self, ms: T) {
        self.attack_ms = ms;
        self.update();
    }

    pub fn set_release(&mut self, ms: T) {
        self.release_ms = ms;
        self.update();
    }

    pub fn prepare(&mut self, spec: &ProcessSpec) {
        assert!(spec.sample_rate > 0.0 && spec.num_channels > 0);
        self.sample_rate = spec.sample_rate;
        self.envelope.prepare(spec);
        self.update();
        self.reset();
    }

    pub fn reset(&mut self) {
        self.envelope.reset();
    }

    #[inline]
    pub fn process_sample(&mut self, channel: usize, input: T) -> T {
        let env = self.envelope.process_sample(channel, input);
        let gain = if env < self.threshold {
            T::ONE
        } else {
            (env * self.threshold_inverse).powf(self.ratio_inverse - T::ONE)
        };
        gain * input
    }

    pub fn process(&mut self, block: &mut AudioBlock<'_, T>) {
        for ch in 0..block.num_channels() {
            for x in block.channel_mut(ch) {
                *x = self.process_sample(ch, *x);
            }
        }
    }

    fn update(&mut self) {
        self.threshold = Decibels::decibels_to_gain_with_floor(self.threshold_db, T::from_f64(-200.0));
        self.threshold_inverse = T::ONE / self.threshold;
        self.ratio_inverse = T::ONE / self.ratio;
        self.envelope.set_attack_time(self.attack_ms);
        self.envelope.set_release_time(self.release_ms);
    }
}

/// A downward expander that turns quiet signals further down.
#[derive(Debug, Clone)]
pub struct NoiseGate<T: Float> {
    rms: BallisticsFilter<T>,
    envelope: BallisticsFilter<T>,
    sample_rate: f64,
    threshold_db: T,
    threshold: T,
    threshold_inverse: T,
    ratio: T,
    current_ratio: T,
    attack_ms: T,
    release_ms: T,
}

impl<T: Float> Default for NoiseGate<T> {
    fn default() -> Self {
        let mut g = Self {
            rms: BallisticsFilter::new(),
            envelope: BallisticsFilter::new(),
            sample_rate: 44100.0,
            threshold_db: T::from_f64(-100.0),
            threshold: T::ZERO,
            threshold_inverse: T::ZERO,
            ratio: T::from_f64(10.0),
            current_ratio: T::ZERO,
            attack_ms: T::ONE,
            release_ms: T::from_f64(100.0),
        };
        g.update();
        g
    }
}

impl<T: Float> NoiseGate<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_threshold(&mut self, db: T) {
        self.threshold_db = db;
        self.update();
    }

    pub fn set_ratio(&mut self, ratio: T) {
        assert!(ratio >= T::ONE);
        self.ratio = ratio;
        self.update();
    }

    pub fn set_attack(&mut self, ms: T) {
        self.attack_ms = ms;
        self.update();
    }

    pub fn set_release(&mut self, ms: T) {
        self.release_ms = ms;
        self.update();
    }

    pub fn prepare(&mut self, spec: &ProcessSpec) {
        assert!(spec.sample_rate > 0.0 && spec.num_channels > 0);
        self.sample_rate = spec.sample_rate;
        self.rms.prepare(spec);
        self.envelope.prepare(spec);
        self.update();
        self.reset();
    }

    pub fn reset(&mut self) {
        self.rms.reset();
        self.envelope.reset();
    }

    #[inline]
    pub fn process_sample(&mut self, channel: usize, input: T) -> T {
        let rms = self.rms.process_sample(channel, input);
        let env = self.envelope.process_sample(channel, rms);
        let gain = if env > self.threshold {
            T::ONE
        } else {
            (env * self.threshold_inverse).powf(self.current_ratio)
        };
        gain * input
    }

    pub fn process(&mut self, block: &mut AudioBlock<'_, T>) {
        for ch in 0..block.num_channels() {
            for x in block.channel_mut(ch) {
                *x = self.process_sample(ch, *x);
            }
        }
    }

    fn update(&mut self) {
        self.threshold = Decibels::decibels_to_gain_with_floor(self.threshold_db, T::from_f64(-200.0));
        self.threshold_inverse = T::ONE / self.threshold;
        self.current_ratio = self.ratio - T::ONE;
        self.rms.set_level_calculation_type(LevelCalculationType::Rms);
        self.rms.set_attack_time(T::ZERO);
        self.rms.set_release_time(T::from_f64(50.0));
        self.envelope.set_attack_time(self.attack_ms);
        self.envelope.set_release_time(self.release_ms);
    }
}

/// A two-stage limiter: a gentle compressor, then a brick-wall stage, with
/// make-up gain and a final clip to ±1.
#[derive(Debug, Clone)]
pub struct Limiter<T: Float> {
    first: Compressor<T>,
    second: Compressor<T>,
    output_volume: SmoothedValue<T>,
    sample_rate: f64,
    threshold_db: T,
    release_ms: T,
}

impl<T: Float> Default for Limiter<T> {
    fn default() -> Self {
        let mut l = Self {
            first: Compressor::new(),
            second: Compressor::new(),
            output_volume: SmoothedValue::new(T::ONE),
            sample_rate: 44100.0,
            threshold_db: T::from_f64(-10.0),
            release_ms: T::from_f64(100.0),
        };
        l.update();
        l
    }
}

impl<T: Float> Limiter<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_threshold(&mut self, db: T) {
        self.threshold_db = db;
        self.update();
    }

    pub fn set_release(&mut self, ms: T) {
        self.release_ms = ms;
        self.update();
    }

    pub fn prepare(&mut self, spec: &ProcessSpec) {
        assert!(spec.sample_rate > 0.0 && spec.num_channels > 0);
        self.sample_rate = spec.sample_rate;
        self.first.prepare(spec);
        self.second.prepare(spec);
        self.update();
        self.reset();
    }

    pub fn reset(&mut self) {
        self.first.reset();
        self.second.reset();
        self.output_volume.reset(self.sample_rate, 0.001);
    }

    pub fn process(&mut self, block: &mut AudioBlock<'_, T>) {
        self.first.process(block);
        self.second.process(block);
        let n = block.num_samples();
        if self.output_volume.is_smoothing() {
            block.multiply_by_smoothed(&mut self.output_volume);
        } else {
            block.multiply_by(self.output_volume.current_value());
        }
        for ch in 0..block.num_channels() {
            for x in &mut block.channel_mut(ch)[..n] {
                *x = x.max(-T::ONE).min(T::ONE);
            }
        }
    }

    fn update(&mut self) {
        self.first.set_threshold(T::from_f64(-10.0));
        self.first.set_ratio(T::from_f64(4.0));
        self.first.set_attack(T::from_f64(2.0));
        self.first.set_release(T::from_f64(200.0));
        self.second.set_threshold(self.threshold_db);
        self.second.set_ratio(T::from_f64(1000.0));
        self.second.set_attack(T::from_f64(0.001));
        self.second.set_release(self.release_ms);

        let makeup = 10f64.powf(10.0 * (1.0 - 1.0 / 4.0) / 40.0);
        let target = T::from_f64(makeup)
            * Decibels::decibels_to_gain_with_floor(-self.threshold_db, T::from_f64(-100.0));
        self.output_volume.set_target_value(target);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compressor_reduces_loud_signal() {
        let mut c = Compressor::<f64>::new();
        c.prepare(&ProcessSpec::new(48000.0, 64, 1));
        c.set_threshold(-20.0);
        c.set_ratio(4.0);
        let mut y = 0.0;
        for _ in 0..4800 {
            y = c.process_sample(0, 1.0);
        }
        // 20 dB over the threshold at 4:1 leaves 5 dB over, so -15 dB.
        let db = 20.0 * y.log10();
        assert!((db + 15.0).abs() < 0.2, "{db}");
    }

    #[test]
    fn gate_closes_on_quiet_signal() {
        let mut g = NoiseGate::<f64>::new();
        g.prepare(&ProcessSpec::new(48000.0, 64, 1));
        g.set_threshold(-40.0);
        g.set_ratio(10.0);
        let mut y = 0.0;
        for _ in 0..48000 {
            y = g.process_sample(0, 0.001);
        }
        assert!(y < 1e-6, "{y}");
        let mut z = 0.0;
        for _ in 0..48000 {
            z = g.process_sample(0, 0.5);
        }
        assert!((z - 0.5).abs() < 1e-9, "{z}");
    }
}
