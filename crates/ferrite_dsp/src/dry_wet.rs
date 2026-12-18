//! Dry/wet mixer, from `juce_DryWetMixer`. Keeps a copy of the dry signal,
//! delays it to line up with a wet path that has latency, and blends.

use crate::block::AudioBlock;
use crate::delay_line::{DelayInterpolation, DelayLine};
use crate::spec::ProcessSpec;
use ferrite_audio_basics::AudioBuffer;
use ferrite_core::{Float, SmoothedValue};

/// How the mix control maps to dry and wet volumes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MixingRule {
    /// Dry = 1 - mix, wet = mix.
    #[default]
    Linear,
    /// Both at full volume in the middle.
    Balanced,
    /// Sine law, -3 dB in the middle.
    Sin3dB,
    Sin4p5dB,
    Sin6dB,
    /// Square-root law, -3 dB in the middle.
    SquareRoot3dB,
    SquareRoot4p5dB,
}

#[derive(Debug)]
pub struct DryWetMixer<T: Float> {
    dry_volume: SmoothedValue<T>,
    wet_volume: SmoothedValue<T>,
    dry_delay_line: DelayLine<T>,
    buffer_dry: AudioBuffer<T>,
    /// FIFO of dry samples: start index and count, as in JUCE's
    /// `SingleThreadedAbstractFifo` over `bufferDry`.
    fifo_read: usize,
    fifo_len: usize,
    mix: T,
    rule: MixingRule,
    max_block_size: usize,
    wet_latency: T,
    sample_rate: f64,
}

impl<T: Float> DryWetMixer<T> {
    /// `maximum_wet_latency_in_samples` is the most latency the wet path can
    /// have; the dry signal is delayed by `set_wet_latency` to match.
    pub fn new(maximum_wet_latency_in_samples: usize) -> Self {
        let mut m = Self {
            dry_volume: SmoothedValue::new(T::ZERO),
            wet_volume: SmoothedValue::new(T::ONE),
            dry_delay_line: DelayLine::new(maximum_wet_latency_in_samples, DelayInterpolation::Linear),
            buffer_dry: AudioBuffer::new(0, 0),
            fifo_read: 0,
            fifo_len: 0,
            mix: T::ONE,
            rule: MixingRule::Linear,
            max_block_size: 512,
            wet_latency: T::ZERO,
            sample_rate: 44100.0,
        };
        m.dry_delay_line.set_delay(T::ZERO);
        m.update();
        m
    }

    pub fn set_mixing_rule(&mut self, rule: MixingRule) {
        self.rule = rule;
        self.update();
    }

    /// Wet proportion, 0 to 1.
    pub fn set_wet_mix_proportion(&mut self, mix: T) {
        debug_assert!(mix >= T::ZERO && mix <= T::ONE);
        self.mix = mix.max(T::ZERO).min(T::ONE);
        self.update();
    }

    pub fn set_wet_latency(&mut self, samples: T) {
        if self.dry_delay_line.delay() != samples {
            self.dry_delay_line.set_delay(samples);
        }
        self.wet_latency = samples;
    }

    pub fn prepare(&mut self, spec: &ProcessSpec) {
        assert!(spec.sample_rate > 0.0 && spec.num_channels > 0);
        self.sample_rate = spec.sample_rate;
        self.max_block_size = spec.maximum_block_size;
        self.dry_delay_line.prepare(spec);
        self.buffer_dry.set_size(spec.num_channels, spec.maximum_block_size * 3, false, true);
        self.update();
        self.reset();
    }

    pub fn reset(&mut self) {
        self.dry_volume.reset(self.sample_rate, 0.05);
        self.wet_volume.reset(self.sample_rate, 0.05);
        self.dry_delay_line.reset();
        self.fifo_read = 0;
        self.fifo_len = 0;
        self.buffer_dry.clear();
    }

    /// Stores the dry signal. Call before processing the wet path.
    pub fn push_dry_samples(&mut self, dry: &AudioBlock<'_, T>) {
        let n = dry.num_samples();
        let cap = self.buffer_dry.num_samples();
        let chans = dry.num_channels().min(self.buffer_dry.num_channels());
        debug_assert!(n + self.fifo_len <= cap, "pushed more dry samples than fit");
        let n = n.min(cap - self.fifo_len);
        let write_start = (self.fifo_read + self.fifo_len) % cap;
        for ch in 0..chans {
            let src = dry.channel(ch);
            for i in 0..n {
                let mut x = src[i];
                if self.wet_latency != T::ZERO {
                    self.dry_delay_line.push_sample(ch, x);
                    x = self.dry_delay_line.pop_sample(ch, None, true);
                }
                let idx = (write_start + i) % cap;
                self.buffer_dry.channel_mut(ch)[idx] = x;
            }
        }
        self.fifo_len += n;
    }

    /// Blends the stored dry signal into the wet block, in place.
    pub fn mix_wet_samples(&mut self, wet: &mut AudioBlock<'_, T>) {
        wet.multiply_by_smoothed(&mut self.wet_volume);
        let n = wet.num_samples().min(self.fifo_len);
        let cap = self.buffer_dry.num_samples();
        let chans = wet.num_channels().min(self.buffer_dry.num_channels());

        // Gains for each sample frame, shared by every channel.
        let start = self.fifo_read;
        for i in 0..n {
            let g = self.dry_volume.next_value();
            let idx = (start + i) % cap;
            for ch in 0..chans {
                let d = self.buffer_dry.channel(ch)[idx];
                wet.channel_mut(ch)[i] += d * g;
            }
        }
        self.fifo_read = (self.fifo_read + n) % cap.max(1);
        self.fifo_len -= n;
    }

    fn update(&mut self) {
        let m = self.mix.to_f64();
        let half_pi = std::f64::consts::FRAC_PI_2;
        let (dry, wet) = match self.rule {
            MixingRule::Linear => (1.0 - m, m),
            MixingRule::Balanced => (2.0 * (0.5f64).min(1.0 - m), 2.0 * (0.5f64).min(m)),
            MixingRule::Sin3dB => ((half_pi * (1.0 - m)).sin(), (half_pi * m).sin()),
            MixingRule::Sin4p5dB => ((half_pi * (1.0 - m)).sin().powf(1.5), (half_pi * m).sin().powf(1.5)),
            MixingRule::Sin6dB => ((half_pi * (1.0 - m)).sin().powi(2), (half_pi * m).sin().powi(2)),
            MixingRule::SquareRoot3dB => ((1.0 - m).sqrt(), m.sqrt()),
            MixingRule::SquareRoot4p5dB => ((1.0 - m).sqrt().powf(1.5), m.sqrt().powf(1.5)),
        };
        self.dry_volume.set_target_value(T::from_f64(dry));
        self.wet_volume.set_target_value(T::from_f64(wet));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_mix_linear() {
        let mut m = DryWetMixer::<f32>::new(64);
        m.prepare(&ProcessSpec::new(48000.0, 16, 1));
        m.set_wet_mix_proportion(0.5);
        m.reset();
        // Let the volume ramps settle.
        let mut dry = AudioBuffer::<f32>::new(1, 16);
        let mut wet = AudioBuffer::<f32>::new(1, 16);
        for _ in 0..400 {
            dry.channel_mut(0).fill(1.0);
            wet.channel_mut(0).fill(0.0);
            m.push_dry_samples(&AudioBlock::from_buffer(&mut dry));
            m.mix_wet_samples(&mut AudioBlock::from_buffer(&mut wet));
        }
        assert!((wet.channel(0)[15] - 0.5).abs() < 1e-4, "{}", wet.channel(0)[15]);
    }
}
