//! Waveshaper, from `juce_WaveShaper`, plus a few common shaping curves
//! for drive stages. The curves are additions; JUCE leaves them to you.

use crate::block::AudioBlock;
use ferrite_core::Float;

/// Applies a memoryless function to every sample.
#[derive(Debug, Clone, Copy)]
pub struct WaveShaper<T: Float, F: Fn(T) -> T> {
    pub function: F,
    _t: std::marker::PhantomData<T>,
}

impl<T: Float, F: Fn(T) -> T> WaveShaper<T, F> {
    pub fn new(function: F) -> Self {
        Self { function, _t: std::marker::PhantomData }
    }

    #[inline]
    pub fn process_sample(&self, x: T) -> T {
        (self.function)(x)
    }

    pub fn process(&self, block: &mut AudioBlock<'_, T>) {
        for ch in 0..block.num_channels() {
            for x in block.channel_mut(ch) {
                *x = (self.function)(*x);
            }
        }
    }
}

/// Shaping curves. Each maps ±infinity into ±1 or close to it.
pub mod curves {
    use ferrite_core::Float;

    /// Smooth, symmetric saturation.
    #[inline]
    pub fn tanh<T: Float>(x: T) -> T {
        x.tanh()
    }

    /// Hard clip at ±1.
    #[inline]
    pub fn hard_clip<T: Float>(x: T) -> T {
        x.max(-T::ONE).min(T::ONE)
    }

    /// Cubic soft clip: x - x³/3 inside ±1, flat at ±2/3 outside.
    #[inline]
    pub fn cubic_soft_clip<T: Float>(x: T) -> T {
        let c = x.max(-T::ONE).min(T::ONE);
        c - c * c * c / T::from_f64(3.0)
    }

    /// Arctangent saturation scaled to ±1.
    #[inline]
    pub fn atan<T: Float>(x: T) -> T {
        x.atan() * T::from_f64(std::f64::consts::FRAC_2_PI)
    }

    /// Asymmetric tanh, which adds even harmonics like a tube stage.
    /// `bias` shifts the curve; the output is re-centred so silence stays 0.
    #[inline]
    pub fn asymmetric_tanh<T: Float>(x: T, bias: T) -> T {
        (x + bias).tanh() - bias.tanh()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curves_are_bounded() {
        for i in -100..=100 {
            let x = i as f64 / 5.0;
            assert!(curves::tanh(x).abs() <= 1.0);
            assert!(curves::hard_clip(x).abs() <= 1.0);
            assert!(curves::cubic_soft_clip(x).abs() <= 2.0 / 3.0 + 1e-12);
            assert!(curves::atan(x).abs() <= 1.0);
        }
        assert_eq!(curves::asymmetric_tanh(0.0, 0.3), 0.0);
        let ws = WaveShaper::new(curves::tanh::<f32>);
        assert!((ws.process_sample(0.5) - 0.5f32.tanh()).abs() < 1e-7);
    }
}
