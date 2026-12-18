//! IIR filters, from `juce_IIRFilter.h/.cpp`.
//!
//! [`IirCoefficients`] holds a normalised transfer function of order 1 to 3,
//! stored inline so it can be recomputed on the audio thread without
//! allocating (JUCE keeps them in a heap array behind a reference-counted
//! pointer). [`IirFilter`] runs one channel in transposed direct form II, and
//! [`MultiIirFilter`] runs one filter per channel with shared coefficients,
//! which is what JUCE's `ProcessorDuplicator` does.

use crate::block::AudioBlock;
use crate::spec::ProcessSpec;
use crate::util::snap_to_zero;
use ferrite_core::{Decibels, Float};

const MAX_ORDER: usize = 3;
const MIN_DECIBELS: f64 = -300.0;

/// Normalised coefficients: `b0..bN` followed by `a1..aN` (a0 divided out).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IirCoefficients<T: Float> {
    c: [T; 2 * MAX_ORDER + 1],
    order: usize,
}

impl<T: Float> Default for IirCoefficients<T> {
    /// A pass-through: order 1 with b0 = 1.
    fn default() -> Self {
        Self::from_first_order([T::ONE, T::ZERO, T::ONE, T::ZERO])
    }
}

fn inverse_root_two<T: Float>() -> T {
    T::from_f64(std::f64::consts::FRAC_1_SQRT_2)
}

impl<T: Float> IirCoefficients<T> {
    /// From `[b0, b1, a0, a1]`.
    pub fn from_first_order(c: [T; 4]) -> Self {
        Self::assign(&c)
    }

    /// From `[b0, b1, b2, a0, a1, a2]`.
    pub fn from_second_order(c: [T; 6]) -> Self {
        Self::assign(&c)
    }

    /// From `[b0, b1, b2, b3, a0, a1, a2, a3]`.
    pub fn from_third_order(c: [T; 8]) -> Self {
        Self::assign(&c)
    }

    fn assign(values: &[T]) -> Self {
        let n = values.len();
        assert!(n % 2 == 0 && n >= 4 && n <= 2 * (MAX_ORDER + 1));
        let order = n / 2 - 1;
        let a0 = values[order + 1];
        assert!(a0 != T::ZERO, "a0 must not be zero");
        let inv = T::ONE / a0;
        let mut c = [T::ZERO; 2 * MAX_ORDER + 1];
        for i in 0..=order {
            c[i] = values[i] * inv;
        }
        for i in 1..=order {
            c[order + i] = values[order + 1 + i] * inv;
        }
        Self { c, order }
    }

    pub fn order(&self) -> usize {
        self.order
    }

    /// The raw normalised coefficients, `b0..bN, a1..aN`.
    pub fn raw(&self) -> &[T] {
        &self.c[..2 * self.order + 1]
    }

    // ---- first order --------------------------------------------------------

    pub fn first_order_low_pass(sample_rate: f64, frequency: T) -> Self {
        let n = (T::PI * frequency / T::from_f64(sample_rate)).tan();
        Self::from_first_order([n, n, n + T::ONE, n - T::ONE])
    }

    pub fn first_order_high_pass(sample_rate: f64, frequency: T) -> Self {
        let n = (T::PI * frequency / T::from_f64(sample_rate)).tan();
        Self::from_first_order([T::ONE, -T::ONE, n + T::ONE, n - T::ONE])
    }

    pub fn first_order_all_pass(sample_rate: f64, frequency: T) -> Self {
        let n = (T::PI * frequency / T::from_f64(sample_rate)).tan();
        Self::from_first_order([n - T::ONE, n + T::ONE, n + T::ONE, n - T::ONE])
    }

    // ---- second order -------------------------------------------------------

    /// Low-pass with a Butterworth Q (1/sqrt 2).
    pub fn low_pass(sample_rate: f64, frequency: T) -> Self {
        Self::low_pass_q(sample_rate, frequency, inverse_root_two())
    }

    pub fn low_pass_q(sample_rate: f64, frequency: T, q: T) -> Self {
        let n = T::ONE / (T::PI * frequency / T::from_f64(sample_rate)).tan();
        let n2 = n * n;
        let inv_q = T::ONE / q;
        let c1 = T::ONE / (T::ONE + inv_q * n + n2);
        Self::from_second_order([
            c1,
            c1 * T::TWO,
            c1,
            T::ONE,
            c1 * T::TWO * (T::ONE - n2),
            c1 * (T::ONE - inv_q * n + n2),
        ])
    }

    pub fn high_pass(sample_rate: f64, frequency: T) -> Self {
        Self::high_pass_q(sample_rate, frequency, inverse_root_two())
    }

    pub fn high_pass_q(sample_rate: f64, frequency: T, q: T) -> Self {
        let n = (T::PI * frequency / T::from_f64(sample_rate)).tan();
        let n2 = n * n;
        let inv_q = T::ONE / q;
        let c1 = T::ONE / (T::ONE + inv_q * n + n2);
        Self::from_second_order([
            c1,
            c1 * -T::TWO,
            c1,
            T::ONE,
            c1 * T::TWO * (n2 - T::ONE),
            c1 * (T::ONE - inv_q * n + n2),
        ])
    }

    pub fn band_pass(sample_rate: f64, frequency: T) -> Self {
        Self::band_pass_q(sample_rate, frequency, inverse_root_two())
    }

    pub fn band_pass_q(sample_rate: f64, frequency: T, q: T) -> Self {
        let n = T::ONE / (T::PI * frequency / T::from_f64(sample_rate)).tan();
        let n2 = n * n;
        let inv_q = T::ONE / q;
        let c1 = T::ONE / (T::ONE + inv_q * n + n2);
        Self::from_second_order([
            c1 * n * inv_q,
            T::ZERO,
            -c1 * n * inv_q,
            T::ONE,
            c1 * T::TWO * (T::ONE - n2),
            c1 * (T::ONE - inv_q * n + n2),
        ])
    }

    pub fn notch(sample_rate: f64, frequency: T) -> Self {
        Self::notch_q(sample_rate, frequency, inverse_root_two())
    }

    pub fn notch_q(sample_rate: f64, frequency: T, q: T) -> Self {
        let n = T::ONE / (T::PI * frequency / T::from_f64(sample_rate)).tan();
        let n2 = n * n;
        let inv_q = T::ONE / q;
        let c1 = T::ONE / (T::ONE + n * inv_q + n2);
        let b0 = c1 * (T::ONE + n2);
        let b1 = T::TWO * c1 * (T::ONE - n2);
        Self::from_second_order([b0, b1, b0, T::ONE, b1, c1 * (T::ONE - n * inv_q + n2)])
    }

    pub fn all_pass(sample_rate: f64, frequency: T) -> Self {
        Self::all_pass_q(sample_rate, frequency, inverse_root_two())
    }

    pub fn all_pass_q(sample_rate: f64, frequency: T, q: T) -> Self {
        let n = T::ONE / (T::PI * frequency / T::from_f64(sample_rate)).tan();
        let n2 = n * n;
        let inv_q = T::ONE / q;
        let c1 = T::ONE / (T::ONE + inv_q * n + n2);
        let b0 = c1 * (T::ONE - n * inv_q + n2);
        let b1 = c1 * T::TWO * (T::ONE - n2);
        Self::from_second_order([b0, b1, T::ONE, T::ONE, b1, b0])
    }

    /// Low shelf. `gain_factor` is linear (use `Decibels::decibels_to_gain`).
    pub fn low_shelf(sample_rate: f64, cutoff: T, q: T, gain_factor: T) -> Self {
        let a = Decibels::gain_with_lower_bound(gain_factor, T::from_f64(MIN_DECIBELS)).sqrt();
        let am1 = a - T::ONE;
        let ap1 = a + T::ONE;
        let omega = (T::TWO * T::PI * cutoff.max(T::TWO)) / T::from_f64(sample_rate);
        let coso = omega.cos();
        let beta = omega.sin() * a.sqrt() / q;
        let am1c = am1 * coso;
        Self::from_second_order([
            a * (ap1 - am1c + beta),
            a * T::TWO * (am1 - ap1 * coso),
            a * (ap1 - am1c - beta),
            ap1 + am1c + beta,
            -T::TWO * (am1 + ap1 * coso),
            ap1 + am1c - beta,
        ])
    }

    /// High shelf. `gain_factor` is linear.
    pub fn high_shelf(sample_rate: f64, cutoff: T, q: T, gain_factor: T) -> Self {
        let a = Decibels::gain_with_lower_bound(gain_factor, T::from_f64(MIN_DECIBELS)).sqrt();
        let am1 = a - T::ONE;
        let ap1 = a + T::ONE;
        let omega = (T::TWO * T::PI * cutoff.max(T::TWO)) / T::from_f64(sample_rate);
        let coso = omega.cos();
        let beta = omega.sin() * a.sqrt() / q;
        let am1c = am1 * coso;
        Self::from_second_order([
            a * (ap1 + am1c + beta),
            a * -T::TWO * (am1 + ap1 * coso),
            a * (ap1 + am1c - beta),
            ap1 - am1c + beta,
            T::TWO * (am1 - ap1 * coso),
            ap1 - am1c - beta,
        ])
    }

    /// Peaking (bell) filter. `gain_factor` is linear.
    pub fn peak(sample_rate: f64, frequency: T, q: T, gain_factor: T) -> Self {
        let a = Decibels::gain_with_lower_bound(gain_factor, T::from_f64(MIN_DECIBELS)).sqrt();
        let omega = (T::TWO * T::PI * frequency.max(T::TWO)) / T::from_f64(sample_rate);
        let alpha = omega.sin() / (q * T::TWO);
        let c2 = -T::TWO * omega.cos();
        let ata = alpha * a;
        let aoa = alpha / a;
        Self::from_second_order([T::ONE + ata, c2, T::ONE - ata, T::ONE + aoa, c2, T::ONE - aoa])
    }

    // ---- analysis -----------------------------------------------------------

    fn response(&self, frequency: f64, sample_rate: f64) -> (f64, f64) {
        let w = -std::f64::consts::TAU * frequency / sample_rate;
        let (jw_re, jw_im) = (w.cos(), w.sin());
        let c = self.raw();
        let (mut num_re, mut num_im) = (0.0, 0.0);
        let (mut f_re, mut f_im) = (1.0, 0.0);
        for n in 0..=self.order {
            num_re += c[n].to_f64() * f_re;
            num_im += c[n].to_f64() * f_im;
            (f_re, f_im) = (f_re * jw_re - f_im * jw_im, f_re * jw_im + f_im * jw_re);
        }
        let (mut den_re, mut den_im) = (1.0, 0.0);
        let (mut f_re, mut f_im) = (jw_re, jw_im);
        for n in self.order + 1..=2 * self.order {
            den_re += c[n].to_f64() * f_re;
            den_im += c[n].to_f64() * f_im;
            (f_re, f_im) = (f_re * jw_re - f_im * jw_im, f_re * jw_im + f_im * jw_re);
        }
        let d = den_re * den_re + den_im * den_im;
        ((num_re * den_re + num_im * den_im) / d, (num_im * den_re - num_re * den_im) / d)
    }

    /// Gain of the filter at `frequency` (linear).
    pub fn magnitude_for_frequency(&self, frequency: f64, sample_rate: f64) -> f64 {
        let (re, im) = self.response(frequency, sample_rate);
        (re * re + im * im).sqrt()
    }

    /// Phase shift of the filter at `frequency`, in radians.
    pub fn phase_for_frequency(&self, frequency: f64, sample_rate: f64) -> f64 {
        let (re, im) = self.response(frequency, sample_rate);
        im.atan2(re)
    }
}

/// One channel of IIR filtering in transposed direct form II.
#[derive(Debug, Clone, Default)]
pub struct IirFilter<T: Float> {
    pub coefficients: IirCoefficients<T>,
    state: [T; MAX_ORDER],
    order: usize,
}

impl<T: Float> IirFilter<T> {
    pub fn new(coefficients: IirCoefficients<T>) -> Self {
        Self { coefficients, state: [T::ZERO; MAX_ORDER], order: coefficients.order() }
    }

    /// Clears the filter's memory.
    pub fn reset(&mut self) {
        self.reset_to(T::ZERO);
    }

    /// Sets the filter's memory to `value` (JUCE's `reset (resetToValue)`).
    pub fn reset_to(&mut self, value: T) {
        self.order = self.coefficients.order();
        self.state = [value; MAX_ORDER];
    }

    #[inline]
    pub fn process_sample(&mut self, sample: T) -> T {
        if self.order != self.coefficients.order() {
            self.reset();
        }
        let c = &self.coefficients.c;
        let order = self.order;
        let output = c[0] * sample + self.state[0];
        for j in 0..order - 1 {
            self.state[j] = c[j + 1] * sample - c[order + j + 1] * output + self.state[j + 1];
        }
        self.state[order - 1] = c[order] * sample - c[order * 2] * output;
        output
    }

    pub fn process(&mut self, samples: &mut [T]) {
        for s in samples {
            *s = self.process_sample(*s);
        }
        self.snap_to_zero();
    }

    pub fn snap_to_zero(&mut self) {
        for s in &mut self.state[..self.order] {
            snap_to_zero(s);
        }
    }
}

/// One [`IirFilter`] per channel, all sharing the same coefficients.
#[derive(Debug, Clone, Default)]
pub struct MultiIirFilter<T: Float> {
    coefficients: IirCoefficients<T>,
    filters: Vec<IirFilter<T>>,
}

impl<T: Float> MultiIirFilter<T> {
    pub fn new(coefficients: IirCoefficients<T>) -> Self {
        Self { coefficients, filters: Vec::new() }
    }

    pub fn prepare(&mut self, spec: &ProcessSpec) {
        self.filters = vec![IirFilter::new(self.coefficients); spec.num_channels];
    }

    pub fn reset(&mut self) {
        for f in &mut self.filters {
            f.reset();
        }
    }

    pub fn coefficients(&self) -> &IirCoefficients<T> {
        &self.coefficients
    }

    /// Swaps in new coefficients; the filter memory is kept, as in JUCE.
    pub fn set_coefficients(&mut self, coefficients: IirCoefficients<T>) {
        self.coefficients = coefficients;
        for f in &mut self.filters {
            f.coefficients = coefficients;
        }
    }

    #[inline]
    pub fn process_sample(&mut self, channel: usize, sample: T) -> T {
        self.filters[channel].process_sample(sample)
    }

    pub fn process(&mut self, block: &mut AudioBlock<'_, T>) {
        let chans = block.num_channels().min(self.filters.len());
        for ch in 0..chans {
            self.filters[ch].process(block.channel_mut(ch));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() < tol
    }

    #[test]
    fn butterworth_low_pass_is_3db_down_at_cutoff() {
        let c = IirCoefficients::<f64>::low_pass(48000.0, 1000.0);
        assert!(approx(c.magnitude_for_frequency(1000.0, 48000.0), std::f64::consts::FRAC_1_SQRT_2, 1e-9));
        assert!(approx(c.magnitude_for_frequency(1.0, 48000.0), 1.0, 1e-6));
        assert!(c.magnitude_for_frequency(20000.0, 48000.0) < 0.01);
    }

    #[test]
    fn peak_has_its_gain_at_centre() {
        let g = Decibels::decibels_to_gain(6.0f64);
        let c = IirCoefficients::<f64>::peak(48000.0, 800.0, 1.0, g);
        assert!(approx(c.magnitude_for_frequency(800.0, 48000.0), g, 1e-9));
    }

    #[test]
    fn shelves_reach_their_gain() {
        let g = Decibels::decibels_to_gain(-12.0f64);
        let lo = IirCoefficients::<f64>::low_shelf(48000.0, 200.0, 0.707, g);
        assert!(approx(lo.magnitude_for_frequency(5.0, 48000.0), g, 1e-3));
        let hi = IirCoefficients::<f64>::high_shelf(48000.0, 4000.0, 0.707, g);
        assert!(approx(hi.magnitude_for_frequency(23999.0, 48000.0), g, 1e-3));
    }

    #[test]
    fn filter_impulse_response_matches_direct_form() {
        // Direct form I evaluation of the same transfer function.
        let c = IirCoefficients::<f64>::high_pass_q(44100.0, 300.0, 2.0);
        let r = c.raw().to_vec();
        let mut f = IirFilter::new(c);
        let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
        for n in 0..64 {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let expected = r[0] * x + r[1] * x1 + r[2] * x2 - r[3] * y1 - r[4] * y2;
            let got = f.process_sample(x);
            assert!(approx(got, expected, 1e-12));
            (x2, x1, y2, y1) = (x1, x, y1, expected);
        }
    }

    #[test]
    fn first_order_all_pass_is_flat() {
        let c = IirCoefficients::<f64>::first_order_all_pass(48000.0, 500.0);
        for f in [10.0, 500.0, 5000.0, 20000.0] {
            assert!(approx(c.magnitude_for_frequency(f, 48000.0), 1.0, 1e-9));
        }
    }
}
