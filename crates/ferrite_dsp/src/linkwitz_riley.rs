//! Linkwitz-Riley crossover filter, from `juce_LinkwitzRileyFilter`. The low
//! and high outputs add back up to an all-pass, so a band split is flat.

use crate::block::AudioBlock;
use crate::spec::ProcessSpec;
use crate::util::snap_to_zero;
use ferrite_core::Float;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LinkwitzRileyType {
    #[default]
    LowPass,
    HighPass,
    AllPass,
}

#[derive(Debug, Clone)]
pub struct LinkwitzRileyFilter<T: Float> {
    g: T,
    r2: T,
    h: T,
    s1: Vec<T>,
    s2: Vec<T>,
    s3: Vec<T>,
    s4: Vec<T>,
    sample_rate: f64,
    cutoff: T,
    filter_type: LinkwitzRileyType,
}

impl<T: Float> Default for LinkwitzRileyFilter<T> {
    fn default() -> Self {
        let mut f = Self {
            g: T::ZERO,
            r2: T::ZERO,
            h: T::ZERO,
            s1: vec![T::ZERO; 2],
            s2: vec![T::ZERO; 2],
            s3: vec![T::ZERO; 2],
            s4: vec![T::ZERO; 2],
            sample_rate: 44100.0,
            cutoff: T::from_f64(2000.0),
            filter_type: LinkwitzRileyType::LowPass,
        };
        f.update();
        f
    }
}

impl<T: Float> LinkwitzRileyFilter<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_type(&mut self, t: LinkwitzRileyType) {
        self.filter_type = t;
    }

    pub fn set_cutoff_frequency(&mut self, hz: T) {
        debug_assert!(hz > T::ZERO && hz.to_f64() < self.sample_rate * 0.5);
        self.cutoff = hz;
        self.update();
    }

    pub fn prepare(&mut self, spec: &ProcessSpec) {
        self.sample_rate = spec.sample_rate;
        self.update();
        for s in [&mut self.s1, &mut self.s2, &mut self.s3, &mut self.s4] {
            *s = vec![T::ZERO; spec.num_channels];
        }
        self.reset();
    }

    pub fn reset(&mut self) {
        for s in [&mut self.s1, &mut self.s2, &mut self.s3, &mut self.s4] {
            s.fill(T::ZERO);
        }
    }

    #[inline]
    pub fn process_sample(&mut self, ch: usize, input: T) -> T {
        let (g, r2, h) = (self.g, self.r2, self.h);
        let y_h = (input - (r2 + g) * self.s1[ch] - self.s2[ch]) * h;
        let y_b = g * y_h + self.s1[ch];
        self.s1[ch] = g * y_h + y_b;
        let y_l = g * y_b + self.s2[ch];
        self.s2[ch] = g * y_b + y_l;

        if self.filter_type == LinkwitzRileyType::AllPass {
            return y_l - r2 * y_b + y_h;
        }

        let first = if self.filter_type == LinkwitzRileyType::LowPass { y_l } else { y_h };
        let y_h2 = (first - (r2 + g) * self.s3[ch] - self.s4[ch]) * h;
        let y_b2 = g * y_h2 + self.s3[ch];
        self.s3[ch] = g * y_h2 + y_b2;
        let y_l2 = g * y_b2 + self.s4[ch];
        self.s4[ch] = g * y_b2 + y_l2;

        if self.filter_type == LinkwitzRileyType::LowPass {
            y_l2
        } else {
            y_h2
        }
    }

    /// Splits one sample into `(low, high)` bands.
    #[inline]
    pub fn process_sample_split(&mut self, ch: usize, input: T) -> (T, T) {
        let (g, r2, h) = (self.g, self.r2, self.h);
        let y_h = (input - (r2 + g) * self.s1[ch] - self.s2[ch]) * h;
        let y_b = g * y_h + self.s1[ch];
        self.s1[ch] = g * y_h + y_b;
        let y_l = g * y_b + self.s2[ch];
        self.s2[ch] = g * y_b + y_l;

        let y_h2 = (y_l - (r2 + g) * self.s3[ch] - self.s4[ch]) * h;
        let y_b2 = g * y_h2 + self.s3[ch];
        self.s3[ch] = g * y_h2 + y_b2;
        let y_l2 = g * y_b2 + self.s4[ch];
        self.s4[ch] = g * y_b2 + y_l2;

        (y_l2, y_l - r2 * y_b + y_h - y_l2)
    }

    pub fn process(&mut self, block: &mut AudioBlock<'_, T>) {
        let chans = block.num_channels().min(self.s1.len());
        for ch in 0..chans {
            for x in block.channel_mut(ch) {
                *x = self.process_sample(ch, *x);
            }
        }
        self.snap_to_zero();
    }

    pub fn snap_to_zero(&mut self) {
        for s in self.s1.iter_mut().chain(&mut self.s2).chain(&mut self.s3).chain(&mut self.s4) {
            snap_to_zero(s);
        }
    }

    fn update(&mut self) {
        self.g = T::from_f64((std::f64::consts::PI * self.cutoff.to_f64() / self.sample_rate).tan());
        self.r2 = T::from_f64(std::f64::consts::SQRT_2);
        let (g, r2) = (self.g.to_f64(), self.r2.to_f64());
        self.h = T::from_f64(1.0 / (1.0 + r2 * g + g * g));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bands_sum_to_all_pass() {
        let mut split = LinkwitzRileyFilter::<f64>::new();
        let mut ap = LinkwitzRileyFilter::<f64>::new();
        ap.set_type(LinkwitzRileyType::AllPass);
        for f in [&mut split, &mut ap] {
            f.prepare(&ProcessSpec::new(48000.0, 64, 1));
            f.set_cutoff_frequency(500.0);
        }
        for i in 0..2000 {
            let x = ((i * 7919) % 101) as f64 / 50.0 - 1.0;
            let (lo, hi) = split.process_sample_split(0, x);
            let y = ap.process_sample(0, x);
            assert!((lo + hi - y).abs() < 1e-9);
        }
    }
}
