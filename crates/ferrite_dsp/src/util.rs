//! Small helpers from `juce_dsp/maths`.

use ferrite_core::Float;

/// Sets a value to exactly zero when it is tiny, so filter states can't sink
/// into denormal numbers (JUCE's `util::snapToZero`).
#[inline(always)]
pub fn snap_to_zero<T: Float>(x: &mut T) {
    let limit = T::from_f64(1.0e-8);
    if !(*x < -limit || *x > limit) {
        *x = T::ZERO;
    }
}

/// Multiplies two polynomials given lowest power first (JUCE `Polynomial`).
pub fn poly_mul<T: Float>(a: &[T], b: &[T]) -> Vec<T> {
    let mut out = vec![T::ZERO; a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

/// Adds two polynomials given lowest power first.
pub fn poly_add<T: Float>(a: &[T], b: &[T]) -> Vec<T> {
    let n = a.len().max(b.len());
    (0..n)
        .map(|i| a.get(i).copied().unwrap_or(T::ZERO) + b.get(i).copied().unwrap_or(T::ZERO))
        .collect()
}
