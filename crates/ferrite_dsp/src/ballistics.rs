//! Envelope follower, from `juce_BallisticsFilter`. Tracks the level of a
//! signal with separate attack and release times.

use crate::block::AudioBlock;
use crate::spec::ProcessSpec;
use crate::util::snap_to_zero;
use ferrite_core::Float;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LevelCalculationType {
    /// Follows the absolute value of each sample.
    #[default]
    Peak,
    /// Follows the root-mean-square level, which tracks loudness more closely.
    Rms,
}

#[derive(Debug, Clone)]
pub struct BallisticsFilter<T: Float> {
    yold: Vec<T>,
    sample_rate: f64,
    exp_factor: f64,
    attack_time: T,
    release_time: T,
    cte_at: T,
    cte_rl: T,
    level_type: LevelCalculationType,
}

impl<T: Float> Default for BallisticsFilter<T> {
    fn default() -> Self {
        let mut b = Self {
            yold: vec![T::ZERO; 2],
            sample_rate: 44100.0,
            exp_factor: -0.142,
            attack_time: T::ONE,
            release_time: T::from_f64(100.0),
            cte_at: T::ZERO,
            cte_rl: T::ZERO,
            level_type: LevelCalculationType::Peak,
        };
        b.set_attack_time(T::ONE);
        b.set_release_time(T::from_f64(100.0));
        b
    }
}

impl<T: Float> BallisticsFilter<T> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Attack time in milliseconds.
    pub fn set_attack_time(&mut self, ms: T) {
        self.attack_time = ms;
        self.cte_at = self.calculate_limited_cte(ms);
    }

    /// Release time in milliseconds.
    pub fn set_release_time(&mut self, ms: T) {
        self.release_time = ms;
        self.cte_rl = self.calculate_limited_cte(ms);
    }

    pub fn set_level_calculation_type(&mut self, t: LevelCalculationType) {
        self.level_type = t;
        self.reset();
    }

    pub fn prepare(&mut self, spec: &ProcessSpec) {
        assert!(spec.sample_rate > 0.0 && spec.num_channels > 0);
        self.sample_rate = spec.sample_rate;
        self.exp_factor = -2.0 * std::f64::consts::PI * 1000.0 / self.sample_rate;
        self.set_attack_time(self.attack_time);
        self.set_release_time(self.release_time);
        self.yold = vec![T::ZERO; spec.num_channels];
        self.reset();
    }

    pub fn reset(&mut self) {
        self.reset_to(T::ZERO);
    }

    pub fn reset_to(&mut self, initial: T) {
        self.yold.fill(initial);
    }

    #[inline]
    pub fn process_sample(&mut self, channel: usize, input: T) -> T {
        let x = match self.level_type {
            LevelCalculationType::Rms => input * input,
            LevelCalculationType::Peak => input.abs(),
        };
        let yold = &mut self.yold[channel];
        let cte = if x > *yold { self.cte_at } else { self.cte_rl };
        let result = x + cte * (*yold - x);
        *yold = result;
        match self.level_type {
            LevelCalculationType::Rms => result.sqrt(),
            LevelCalculationType::Peak => result,
        }
    }

    /// Replaces each sample with its envelope.
    pub fn process(&mut self, block: &mut AudioBlock<'_, T>) {
        let chans = block.num_channels().min(self.yold.len());
        for ch in 0..chans {
            for x in block.channel_mut(ch) {
                *x = self.process_sample(ch, *x);
            }
        }
        self.snap_to_zero();
    }

    pub fn snap_to_zero(&mut self) {
        for y in &mut self.yold {
            snap_to_zero(y);
        }
    }

    fn calculate_limited_cte(&self, time_ms: T) -> T {
        if time_ms.to_f64() < 1.0e-3 {
            T::ZERO
        } else {
            T::from_f64((self.exp_factor / time_ms.to_f64()).exp())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rises_quickly_and_falls_slowly() {
        let mut b = BallisticsFilter::<f64>::new();
        b.prepare(&ProcessSpec::new(48000.0, 64, 1));
        b.set_attack_time(1.0);
        b.set_release_time(100.0);
        let mut y = 0.0;
        for _ in 0..480 {
            y = b.process_sample(0, 1.0);
        }
        assert!(y > 0.99, "after 10 ms of signal: {y}");
        for _ in 0..480 {
            y = b.process_sample(0, 0.0);
        }
        // JUCE's times are 2*pi time constants: 10 ms into a 100 ms release
        // the level is e^(-2*pi*10/100) of where it started.
        let want = (-std::f64::consts::TAU * 10.0 / 100.0).exp();
        assert!((y - want).abs() < 0.01, "10 ms into a 100 ms release: {y}, want {want}");
    }
}
