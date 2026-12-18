//! Topology-preserving-transform filters, from `juce_FirstOrderTPTFilter` and
//! `juce_StateVariableTPTFilter`. These stay stable and smooth while their
//! cutoff is modulated, which is why they suit tone controls.

use crate::block::AudioBlock;
use crate::spec::ProcessSpec;
use crate::util::snap_to_zero;
use ferrite_core::Float;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FirstOrderTptType {
    #[default]
    LowPass,
    HighPass,
    AllPass,
}

#[derive(Debug, Clone)]
pub struct FirstOrderTptFilter<T: Float> {
    g: T,
    s1: Vec<T>,
    sample_rate: f64,
    filter_type: FirstOrderTptType,
    cutoff: T,
}

impl<T: Float> Default for FirstOrderTptFilter<T> {
    fn default() -> Self {
        let mut f = Self {
            g: T::ZERO,
            s1: vec![T::ZERO; 2],
            sample_rate: 44100.0,
            filter_type: FirstOrderTptType::LowPass,
            cutoff: T::from_f64(1000.0),
        };
        f.update();
        f
    }
}

impl<T: Float> FirstOrderTptFilter<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_type(&mut self, t: FirstOrderTptType) {
        self.filter_type = t;
    }

    pub fn filter_type(&self) -> FirstOrderTptType {
        self.filter_type
    }

    pub fn set_cutoff_frequency(&mut self, hz: T) {
        debug_assert!(hz > T::ZERO && hz.to_f64() < self.sample_rate * 0.5);
        self.cutoff = hz;
        self.update();
    }

    pub fn cutoff_frequency(&self) -> T {
        self.cutoff
    }

    pub fn prepare(&mut self, spec: &ProcessSpec) {
        assert!(spec.sample_rate > 0.0 && spec.num_channels > 0);
        self.sample_rate = spec.sample_rate;
        self.s1 = vec![T::ZERO; spec.num_channels];
        self.update();
        self.reset();
    }

    pub fn reset(&mut self) {
        self.reset_to(T::ZERO);
    }

    pub fn reset_to(&mut self, value: T) {
        self.s1.fill(value);
    }

    #[inline]
    pub fn process_sample(&mut self, channel: usize, input: T) -> T {
        let s = &mut self.s1[channel];
        let v = self.g * (input - *s);
        let y = v + *s;
        *s = y + v;
        match self.filter_type {
            FirstOrderTptType::LowPass => y,
            FirstOrderTptType::HighPass => input - y,
            FirstOrderTptType::AllPass => T::TWO * y - input,
        }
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
        for s in &mut self.s1 {
            snap_to_zero(s);
        }
    }

    fn update(&mut self) {
        let g = T::from_f64((std::f64::consts::PI * self.cutoff.to_f64() / self.sample_rate).tan());
        self.g = g / (T::ONE + g);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StateVariableTptType {
    #[default]
    LowPass,
    BandPass,
    HighPass,
}

#[derive(Debug, Clone)]
pub struct StateVariableTptFilter<T: Float> {
    g: T,
    h: T,
    r2: T,
    s1: Vec<T>,
    s2: Vec<T>,
    sample_rate: f64,
    filter_type: StateVariableTptType,
    cutoff: T,
    resonance: T,
}

impl<T: Float> Default for StateVariableTptFilter<T> {
    fn default() -> Self {
        let mut f = Self {
            g: T::ZERO,
            h: T::ZERO,
            r2: T::ZERO,
            s1: vec![T::ZERO; 2],
            s2: vec![T::ZERO; 2],
            sample_rate: 44100.0,
            filter_type: StateVariableTptType::LowPass,
            cutoff: T::from_f64(1000.0),
            resonance: T::from_f64(std::f64::consts::FRAC_1_SQRT_2),
        };
        f.update();
        f
    }
}

impl<T: Float> StateVariableTptFilter<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_type(&mut self, t: StateVariableTptType) {
        self.filter_type = t;
    }

    pub fn set_cutoff_frequency(&mut self, hz: T) {
        debug_assert!(hz > T::ZERO && hz.to_f64() < self.sample_rate * 0.5);
        self.cutoff = hz;
        self.update();
    }

    /// Resonance (Q). 1/sqrt(2) gives no resonant peak.
    pub fn set_resonance(&mut self, q: T) {
        assert!(q > T::ZERO);
        self.resonance = q;
        self.update();
    }

    pub fn cutoff_frequency(&self) -> T {
        self.cutoff
    }

    pub fn resonance(&self) -> T {
        self.resonance
    }

    pub fn prepare(&mut self, spec: &ProcessSpec) {
        assert!(spec.sample_rate > 0.0 && spec.num_channels > 0);
        self.sample_rate = spec.sample_rate;
        self.s1 = vec![T::ZERO; spec.num_channels];
        self.s2 = vec![T::ZERO; spec.num_channels];
        self.reset();
        self.update();
    }

    pub fn reset(&mut self) {
        self.reset_to(T::ZERO);
    }

    pub fn reset_to(&mut self, value: T) {
        self.s1.fill(value);
        self.s2.fill(value);
    }

    #[inline]
    pub fn process_sample(&mut self, channel: usize, input: T) -> T {
        let ls1 = &mut self.s1[channel];
        let ls2 = &mut self.s2[channel];
        let y_hp = self.h * (input - *ls1 * (self.g + self.r2) - *ls2);
        let y_bp = y_hp * self.g + *ls1;
        *ls1 = y_hp * self.g + y_bp;
        let y_lp = y_bp * self.g + *ls2;
        *ls2 = y_bp * self.g + y_lp;
        match self.filter_type {
            StateVariableTptType::LowPass => y_lp,
            StateVariableTptType::BandPass => y_bp,
            StateVariableTptType::HighPass => y_hp,
        }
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
        for s in self.s1.iter_mut().chain(self.s2.iter_mut()) {
            snap_to_zero(s);
        }
    }

    fn update(&mut self) {
        self.g = T::from_f64((std::f64::consts::PI * self.cutoff.to_f64() / self.sample_rate).tan());
        self.r2 = T::from_f64(1.0 / self.resonance.to_f64());
        let (g, r2) = (self.g.to_f64(), self.r2.to_f64());
        self.h = T::from_f64(1.0 / (1.0 + r2 * g + g * g));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gain_at(freq: f64, mut f: impl FnMut(f64) -> f64) -> f64 {
        let sr = 48000.0;
        let n = 48000;
        let mut peak: f64 = 0.0;
        for i in 0..n {
            let y = f((std::f64::consts::TAU * freq * i as f64 / sr).sin());
            if i > n / 2 {
                peak = peak.max(y.abs());
            }
        }
        peak
    }

    #[test]
    fn first_order_low_pass_is_3db_down_at_cutoff() {
        let mut f = FirstOrderTptFilter::<f64>::new();
        f.prepare(&ProcessSpec::new(48000.0, 512, 1));
        f.set_cutoff_frequency(1000.0);
        let g = gain_at(1000.0, |x| f.process_sample(0, x));
        assert!((g - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.01, "{g}");
    }

    #[test]
    fn svf_high_pass_cuts_lows() {
        let mut f = StateVariableTptFilter::<f64>::new();
        f.prepare(&ProcessSpec::new(48000.0, 512, 1));
        f.set_type(StateVariableTptType::HighPass);
        f.set_cutoff_frequency(2000.0);
        assert!(gain_at(100.0, |x| f.process_sample(0, x)) < 0.01);
        f.reset();
        assert!(gain_at(10000.0, |x| f.process_sample(0, x)) > 0.95);
    }
}
