//! FIR coefficients and a direct-form FIR filter, from `juce_FIRFilter.h/.cpp`.

use ferrite_core::Float;

#[derive(Debug, Clone, PartialEq)]
pub struct FirCoefficients<T: Float> {
    pub coefficients: Vec<T>,
}

impl<T: Float> FirCoefficients<T> {
    pub fn new(coefficients: Vec<T>) -> Self {
        Self { coefficients }
    }

    pub fn order(&self) -> usize {
        self.coefficients.len().saturating_sub(1)
    }

    /// Gain of the filter at `frequency` (linear).
    pub fn magnitude_for_frequency(&self, frequency: f64, sample_rate: f64) -> f64 {
        let w = -std::f64::consts::TAU * frequency / sample_rate;
        let (mut re, mut im) = (0.0, 0.0);
        for (n, c) in self.coefficients.iter().enumerate() {
            let a = w * n as f64;
            re += c.to_f64() * a.cos();
            im += c.to_f64() * a.sin();
        }
        (re * re + im * im).sqrt()
    }
}

/// One channel of FIR filtering, using a doubled circular buffer so each
/// sample is one contiguous dot product.
#[derive(Debug, Clone)]
pub struct FirFilter<T: Float> {
    coefficients: FirCoefficients<T>,
    history: Vec<T>,
    pos: usize,
}

impl<T: Float> FirFilter<T> {
    pub fn new(coefficients: FirCoefficients<T>) -> Self {
        let n = coefficients.coefficients.len().max(1);
        Self { coefficients, history: vec![T::ZERO; 2 * n], pos: 0 }
    }

    pub fn reset(&mut self) {
        self.history.fill(T::ZERO);
        self.pos = 0;
    }

    #[inline]
    pub fn process_sample(&mut self, x: T) -> T {
        let c = &self.coefficients.coefficients;
        let n = c.len();
        if n == 0 {
            return T::ZERO;
        }
        self.pos = if self.pos == 0 { n - 1 } else { self.pos - 1 };
        self.history[self.pos] = x;
        self.history[self.pos + n] = x;
        let h = &self.history[self.pos..self.pos + n];
        let mut acc = T::ZERO;
        for (a, b) in c.iter().zip(h) {
            acc += *a * *b;
        }
        acc
    }

    pub fn process(&mut self, samples: &mut [T]) {
        for s in samples {
            *s = self.process_sample(*s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fir_convolves() {
        let mut f = FirFilter::new(FirCoefficients::new(vec![0.5f32, 0.25, 0.125]));
        let out: Vec<f32> = [1.0, 0.0, 0.0, 0.0, 2.0].iter().map(|&x| f.process_sample(x)).collect();
        assert_eq!(out, vec![0.5, 0.25, 0.125, 0.0, 1.0]);
    }
}
