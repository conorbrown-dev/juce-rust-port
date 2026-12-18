//! Decibel conversion, ported from `juce_Decibels.h`.

use crate::Float;

pub struct Decibels;

impl Decibels {
    /// JUCE's default floor: anything at or below -100 dB counts as silence.
    pub const DEFAULT_MINUS_INFINITY_DB: f64 = -100.0;

    /// Converts decibels to a linear gain, returning 0 at or below the floor.
    #[inline]
    pub fn decibels_to_gain<T: Float>(decibels: T) -> T {
        Self::decibels_to_gain_with_floor(decibels, T::from_f64(Self::DEFAULT_MINUS_INFINITY_DB))
    }

    #[inline]
    pub fn decibels_to_gain_with_floor<T: Float>(decibels: T, minus_infinity_db: T) -> T {
        if decibels > minus_infinity_db {
            T::from_f64(10.0).powf(decibels * T::from_f64(0.05))
        } else {
            T::ZERO
        }
    }

    /// Converts a linear gain to decibels, returning the floor for silence.
    #[inline]
    pub fn gain_to_decibels<T: Float>(gain: T) -> T {
        Self::gain_to_decibels_with_floor(gain, T::from_f64(Self::DEFAULT_MINUS_INFINITY_DB))
    }

    #[inline]
    pub fn gain_to_decibels_with_floor<T: Float>(gain: T, minus_infinity_db: T) -> T {
        if gain > T::ZERO {
            minus_infinity_db.max(gain.log10() * T::from_f64(20.0))
        } else {
            minus_infinity_db
        }
    }

    /// Clamps a gain so that it never falls below `lower_bound_db` (which must be < 0).
    #[inline]
    pub fn gain_with_lower_bound<T: Float>(gain: T, lower_bound_db: T) -> T {
        let floor = Self::decibels_to_gain_with_floor(lower_bound_db, lower_bound_db - T::ONE);
        gain.max(floor)
    }

    /// Formats a decibel value the way JUCE does, e.g. "-6.00 dB" or "-INF dB".
    pub fn to_string<T: Float>(decibels: T, decimal_places: usize) -> String {
        let d = decibels.to_f64();
        if d <= Self::DEFAULT_MINUS_INFINITY_DB {
            return "-INF dB".to_string();
        }
        let sign = if d >= 0.0 { "+" } else { "" };
        format!("{sign}{d:.decimal_places$} dB")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let g = Decibels::decibels_to_gain(-6.0f64);
        assert!((g - 0.501187).abs() < 1e-6);
        assert!((Decibels::gain_to_decibels(g) + 6.0).abs() < 1e-9);
        assert_eq!(Decibels::decibels_to_gain(-100.0f32), 0.0);
        assert_eq!(Decibels::gain_to_decibels(0.0f32), -100.0);
        assert_eq!(Decibels::to_string(-6.0f32, 1), "-6.0 dB");
        assert_eq!(Decibels::to_string(3.0f32, 2), "+3.00 dB");
    }
}
