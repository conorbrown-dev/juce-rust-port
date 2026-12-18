//! Small maths helpers matching `juce_MathsFunctions.h`.

use crate::Float;

/// Clamps `value` into `[lower, upper]` (JUCE's `jlimit`, argument order kept).
#[inline]
pub fn jlimit<T: PartialOrd>(lower: T, upper: T, value: T) -> T {
    if value < lower {
        lower
    } else if upper < value {
        upper
    } else {
        value
    }
}

/// Linearly maps `value` from `[0, 1]` into `[target_min, target_max]`.
#[inline]
pub fn jmap01<T: Float>(value: T, target_min: T, target_max: T) -> T {
    target_min + value * (target_max - target_min)
}

/// Linearly maps `value` from `[source_min, source_max]` into `[target_min, target_max]`.
#[inline]
pub fn jmap<T: Float>(value: T, source_min: T, source_max: T, target_min: T, target_max: T) -> T {
    target_min + ((target_max - target_min) * (value - source_min)) / (source_max - source_min)
}

/// Returns true if the two values are within an absolute or relative tolerance,
/// like JUCE's `approximatelyEqual` with its default tolerance.
#[inline]
pub fn approximately_equal<T: Float>(a: T, b: T) -> bool {
    if a == b {
        return true;
    }
    let diff = (a - b).abs();
    let abs_tol = T::MIN_POSITIVE;
    let rel_tol = T::EPSILON;
    diff <= abs_tol || diff <= rel_tol * a.abs().max(b.abs())
}

/// Returns true if `value` is close to zero.
#[inline]
pub fn approximately_zero<T: Float>(value: T) -> bool {
    approximately_equal(value, T::ZERO)
}

/// Returns `true` if `n` is a power of two.
#[inline]
pub fn is_power_of_two(n: usize) -> bool {
    n != 0 && (n & (n - 1)) == 0
}

/// Smallest power of two that is >= `n` (JUCE's `nextPowerOfTwo`).
#[inline]
pub fn next_power_of_two(n: usize) -> usize {
    n.max(1).next_power_of_two()
}

/// Wraps `index` into `[0, len)` the way JUCE's `negativeAwareModulo` does.
#[inline]
pub fn negative_aware_modulo(dividend: isize, divisor: isize) -> isize {
    let r = dividend % divisor;
    if r < 0 {
        r + divisor
    } else {
        r
    }
}

/// Fast approximations from `juce_FastMathApproximations.h`, used by
/// waveshapers where exact transcendental functions are too slow.
pub mod fast {
    use crate::Float;

    /// Padé approximation of tanh, accurate for |x| < 5 and clamped beyond.
    #[inline]
    pub fn tanh<T: Float>(x: T) -> T {
        let x2 = x * x;
        let num = -x * (T::from_f64(135135.0) + x2 * (T::from_f64(17325.0) + x2 * (T::from_f64(378.0) + x2)));
        let den = T::from_f64(-135135.0) + x2 * (T::from_f64(-62370.0) + x2 * (T::from_f64(-3150.0) + x2 * T::from_f64(-28.0)));
        let r = num / den;
        r.max(-T::ONE).min(T::ONE)
    }

    /// Padé approximation of sin, accurate for |x| < pi.
    #[inline]
    pub fn sin<T: Float>(x: T) -> T {
        let x2 = x * x;
        let num = -x * (T::from_f64(-11511339840.0) + x2 * (T::from_f64(1640635920.0) + x2 * (T::from_f64(-52785432.0) + x2 * T::from_f64(479249.0))));
        let den = T::from_f64(11511339840.0) + x2 * (T::from_f64(277920720.0) + x2 * (T::from_f64(3177720.0) + x2 * T::from_f64(18361.0)));
        num / den
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limit_and_map() {
        assert_eq!(jlimit(0, 10, 12), 10);
        assert_eq!(jlimit(0.0, 1.0, -0.5), 0.0);
        assert_eq!(jmap(5.0, 0.0, 10.0, 100.0, 200.0), 150.0);
        assert_eq!(jmap01(0.25f32, 0.0, 8.0), 2.0);
        assert_eq!(negative_aware_modulo(-1, 8), 7);
    }

    #[test]
    fn fast_tanh_is_close() {
        for i in -40..=40 {
            let x = i as f64 / 10.0;
            assert!((fast::tanh(x) - x.tanh()).abs() < 1e-3, "x = {x}");
        }
    }
}
