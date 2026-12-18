//! Smoothed gain stage, from `juce_Gain`.

use crate::block::AudioBlock;
use crate::spec::ProcessSpec;
use ferrite_core::{Decibels, Float, SmoothedValue};

#[derive(Debug, Clone)]
pub struct Gain<T: Float> {
    gain: SmoothedValue<T>,
    sample_rate: f64,
    ramp_seconds: f64,
}

impl<T: Float> Default for Gain<T> {
    fn default() -> Self {
        Self { gain: SmoothedValue::new(T::ONE), sample_rate: 0.0, ramp_seconds: 0.0 }
    }
}

impl<T: Float> Gain<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_gain_linear(&mut self, gain: T) {
        self.gain.set_target_value(gain);
    }

    pub fn set_gain_decibels(&mut self, db: T) {
        self.set_gain_linear(Decibels::decibels_to_gain(db));
    }

    pub fn gain_linear(&self) -> T {
        self.gain.target_value()
    }

    pub fn gain_decibels(&self) -> T {
        Decibels::gain_to_decibels(self.gain_linear())
    }

    /// How long a gain change takes to glide to its new value.
    pub fn set_ramp_duration_seconds(&mut self, seconds: f64) {
        if self.ramp_seconds != seconds {
            self.ramp_seconds = seconds;
            self.reset();
        }
    }

    pub fn is_smoothing(&self) -> bool {
        self.gain.is_smoothing()
    }

    pub fn prepare(&mut self, spec: &ProcessSpec) {
        self.sample_rate = spec.sample_rate;
        self.reset();
    }

    pub fn reset(&mut self) {
        if self.sample_rate > 0.0 {
            self.gain.reset(self.sample_rate, self.ramp_seconds);
        }
    }

    /// One sample. The gain moves one step per call, so call it once per
    /// sample frame, not once per channel.
    #[inline]
    pub fn process_sample(&mut self, s: T) -> T {
        s * self.gain.next_value()
    }

    pub fn process(&mut self, block: &mut AudioBlock<'_, T>) {
        block.multiply_by_smoothed(&mut self.gain);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrite_audio_basics::AudioBuffer;

    #[test]
    fn ramps_to_new_gain() {
        let mut g = Gain::<f32>::new();
        g.set_ramp_duration_seconds(0.001);
        g.prepare(&ProcessSpec::new(10000.0, 64, 1));
        g.set_gain_decibels(-6.0);
        let mut buf = AudioBuffer::<f32>::new(1, 20);
        buf.channel_mut(0).fill(1.0);
        let mut block = AudioBlock::from_buffer(&mut buf);
        g.process(&mut block);
        let ch = buf.channel(0);
        assert!(ch[0] < 1.0 && ch[0] > 0.9);
        assert!((ch[19] - 0.501187).abs() < 1e-4);
    }
}
