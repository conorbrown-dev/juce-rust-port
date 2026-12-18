//! Fractional delay line, from `juce_DelayLine`.

use crate::block::AudioBlock;
use crate::spec::ProcessSpec;
use ferrite_core::Float;

/// How samples between whole-sample positions are worked out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DelayInterpolation {
    /// Whole samples only.
    None,
    /// Straight line between neighbours. Cheap, dulls the top end a little.
    #[default]
    Linear,
    /// Third-order Lagrange. Flatter response, good for modulated delays.
    Lagrange3rd,
    /// Thiran all-pass. Flat magnitude, but not for fast modulation.
    Thiran,
}

#[derive(Debug, Clone)]
pub struct DelayLine<T: Float> {
    interpolation: DelayInterpolation,
    buffer: Vec<Vec<T>>,
    v: Vec<T>,
    write_pos: Vec<usize>,
    read_pos: Vec<usize>,
    delay: T,
    delay_frac: T,
    delay_int: usize,
    total_size: usize,
    alpha: T,
    sample_rate: f64,
}

impl<T: Float> DelayLine<T> {
    /// A delay line that can hold up to `max_delay_in_samples` of delay.
    pub fn new(max_delay_in_samples: usize, interpolation: DelayInterpolation) -> Self {
        let mut d = Self {
            interpolation,
            buffer: Vec::new(),
            v: Vec::new(),
            write_pos: Vec::new(),
            read_pos: Vec::new(),
            delay: T::ZERO,
            delay_frac: T::ZERO,
            delay_int: 0,
            total_size: 4,
            alpha: T::ZERO,
            sample_rate: 44100.0,
        };
        d.set_maximum_delay_in_samples(max_delay_in_samples);
        d
    }

    pub fn set_delay(&mut self, delay_in_samples: T) {
        let upper = T::from_usize(self.maximum_delay_in_samples());
        debug_assert!(delay_in_samples >= T::ZERO && delay_in_samples <= upper);
        self.delay = delay_in_samples.max(T::ZERO).min(upper);
        self.delay_int = self.delay.floor().to_f64() as usize;
        self.delay_frac = self.delay - T::from_usize(self.delay_int);
        self.update_internal_variables();
    }

    pub fn delay(&self) -> T {
        self.delay
    }

    pub fn maximum_delay_in_samples(&self) -> usize {
        self.total_size - 2
    }

    pub fn set_maximum_delay_in_samples(&mut self, max: usize) {
        self.total_size = (max + 2).max(4);
        let chans = self.buffer.len();
        self.buffer = vec![vec![T::ZERO; self.total_size]; chans];
        self.reset();
    }

    pub fn prepare(&mut self, spec: &ProcessSpec) {
        assert!(spec.num_channels > 0);
        self.buffer = vec![vec![T::ZERO; self.total_size]; spec.num_channels];
        self.write_pos = vec![0; spec.num_channels];
        self.read_pos = vec![0; spec.num_channels];
        self.v = vec![T::ZERO; spec.num_channels];
        self.sample_rate = spec.sample_rate;
        self.reset();
    }

    pub fn reset(&mut self) {
        self.write_pos.fill(0);
        self.read_pos.fill(0);
        self.v.fill(T::ZERO);
        for b in &mut self.buffer {
            b.fill(T::ZERO);
        }
    }

    #[inline]
    pub fn push_sample(&mut self, channel: usize, sample: T) {
        let wp = &mut self.write_pos[channel];
        self.buffer[channel][*wp] = sample;
        *wp = (*wp + self.total_size - 1) % self.total_size;
    }

    /// Reads one sample. Pass `Some(delay)` to change the delay first (for
    /// modulation). `update_read_pointer` is false for extra taps.
    #[inline]
    pub fn pop_sample(&mut self, channel: usize, delay_in_samples: Option<T>, update_read_pointer: bool) -> T {
        if let Some(d) = delay_in_samples {
            self.set_delay(d);
        }
        let result = self.interpolate_sample(channel);
        if update_read_pointer {
            let rp = &mut self.read_pos[channel];
            *rp = (*rp + self.total_size - 1) % self.total_size;
        }
        result
    }

    /// Delays the block in place by the current delay.
    pub fn process(&mut self, block: &mut AudioBlock<'_, T>) {
        let chans = block.num_channels().min(self.write_pos.len());
        for ch in 0..chans {
            for x in block.channel_mut(ch) {
                self.push_sample(ch, *x);
                *x = self.pop_sample(ch, None, true);
            }
        }
    }

    fn interpolate_sample(&mut self, channel: usize) -> T {
        let ts = self.total_size;
        let buf = &self.buffer[channel];
        let rp = self.read_pos[channel];
        match self.interpolation {
            DelayInterpolation::None => buf[(rp + self.delay_int) % ts],
            DelayInterpolation::Linear => {
                let mut i1 = rp + self.delay_int;
                let mut i2 = i1 + 1;
                if i2 >= ts {
                    i1 %= ts;
                    i2 %= ts;
                }
                let (v1, v2) = (buf[i1], buf[i2]);
                v1 + self.delay_frac * (v2 - v1)
            }
            DelayInterpolation::Lagrange3rd => {
                let mut i1 = rp + self.delay_int;
                let (mut i2, mut i3, mut i4) = (i1 + 1, i1 + 2, i1 + 3);
                if i4 >= ts {
                    i1 %= ts;
                    i2 %= ts;
                    i3 %= ts;
                    i4 %= ts;
                }
                let (v1, v2, v3, v4) = (buf[i1], buf[i2], buf[i3], buf[i4]);
                let f = self.delay_frac;
                let d1 = f - T::ONE;
                let d2 = f - T::TWO;
                let d3 = f - T::from_f64(3.0);
                let six = T::from_f64(6.0);
                let c1 = -d1 * d2 * d3 / six;
                let c2 = d2 * d3 * T::HALF;
                let c3 = -d1 * d3 * T::HALF;
                let c4 = d1 * d2 / six;
                v1 * c1 + f * (v2 * c2 + v3 * c3 + v4 * c4)
            }
            DelayInterpolation::Thiran => {
                let mut i1 = rp + self.delay_int;
                let mut i2 = i1 + 1;
                if i2 >= ts {
                    i1 %= ts;
                    i2 %= ts;
                }
                let (v1, v2) = (buf[i1], buf[i2]);
                let out = if ferrite_core::approximately_equal(self.delay_frac.to_f64(), 0.0) {
                    v1
                } else {
                    v2 + self.alpha * (v1 - self.v[channel])
                };
                self.v[channel] = out;
                out
            }
        }
    }

    fn update_internal_variables(&mut self) {
        match self.interpolation {
            DelayInterpolation::Lagrange3rd => {
                if self.delay_frac < T::TWO && self.delay_int >= 1 {
                    self.delay_frac += T::ONE;
                    self.delay_int -= 1;
                }
            }
            DelayInterpolation::Thiran => {
                if self.delay_frac < T::from_f64(0.618) && self.delay_int >= 1 {
                    self.delay_frac += T::ONE;
                    self.delay_int -= 1;
                }
                self.alpha = (T::ONE - self.delay_frac) / (T::ONE + self.delay_frac);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_sample_delay() {
        for interp in [DelayInterpolation::None, DelayInterpolation::Linear, DelayInterpolation::Lagrange3rd] {
            let mut d = DelayLine::<f32>::new(16, interp);
            d.prepare(&ProcessSpec::new(48000.0, 64, 1));
            d.set_delay(5.0);
            let out: Vec<f32> = (0..10)
                .map(|i| {
                    d.push_sample(0, if i == 0 { 1.0 } else { 0.0 });
                    d.pop_sample(0, None, true)
                })
                .collect();
            for (i, y) in out.iter().enumerate() {
                let want = if i == 5 { 1.0 } else { 0.0 };
                assert!((y - want).abs() < 1e-6, "{interp:?} at {i}: {y}");
            }
        }
    }

    #[test]
    fn linear_half_sample() {
        let mut d = DelayLine::<f32>::new(8, DelayInterpolation::Linear);
        d.prepare(&ProcessSpec::new(48000.0, 64, 1));
        d.set_delay(1.5);
        let out: Vec<f32> = (0..4)
            .map(|i| {
                d.push_sample(0, if i == 0 { 1.0 } else { 0.0 });
                d.pop_sample(0, None, true)
            })
            .collect();
        assert_eq!(out, vec![0.0, 0.5, 0.5, 0.0]);
    }
}
