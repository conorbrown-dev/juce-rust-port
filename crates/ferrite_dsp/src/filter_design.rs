//! Filter designers from `juce_FilterDesign.cpp`: the half-band low-pass
//! filters that the oversampler is built from.

use crate::fir::FirCoefficients;
use ferrite_core::{Decibels, Float};
use std::f64::consts::PI;

/// Half-band FIR low-pass by the equiripple method. The result is linear
/// phase and every other tap except the middle one is zero.
///
/// `normalised_transition_width` is in (0, 0.5]; `amplitude_db` is the
/// stop-band level, between -300 and -10 dB.
pub fn fir_low_pass_half_band_equiripple<T: Float>(normalised_transition_width: T, amplitude_db: T) -> FirCoefficients<T> {
    let tw = normalised_transition_width.to_f64();
    let amp = amplitude_db.to_f64();
    assert!(tw > 0.0 && tw <= 0.5);
    assert!((-300.0..=-10.0).contains(&amp));

    let wpt = (0.5 - tw) * PI;
    let n = ((amp - 18.18840664 * wpt + 33.64775300) / (18.54155181 * wpt - 29.13196871)).ceil().round() as i64;
    let nf = n as f64;
    let kp = (nf * wpt - 1.57111377 * nf + 0.00665857) / (-1.01927560 * nf + 0.37221484);
    let a = (0.01525753 * nf + 0.03682344 + 9.24760314 / nf) * kp + 1.01701407 + 0.73512298 / nf;
    let b = (0.00233667 * nf - 1.35418408 + 5.75145813 / nf) * kp + 1.02999650 - 0.72759508 / nf;

    let hn = partial_impulse_response_hn(n, kp);
    let mut hnm = partial_impulse_response_hn(n - 1, kp);
    let diff = (hn.len() - hnm.len()) / 2;
    for _ in 0..diff {
        hnm.push(0.0);
        hnm.insert(0, 0.0);
    }

    // JUCE first stores the taps as float, measures the gain from those, and
    // then writes the normalised taps.
    let rough: Vec<T> = hn.iter().zip(&hnm).map(|(x, y)| T::from_f64((a * x + b * y) as f32 as f64)).collect();
    let rough = FirCoefficients::new(rough);

    let nn = if n % 2 == 0 {
        2.0 * rough.magnitude_for_frequency(0.5, 1.0)
    } else {
        let w01 = (kp * kp + (1.0 - kp * kp) * (PI / (2.0 * nf + 1.0)).cos().powi(2)).sqrt();
        if w01.abs() > 1.0 {
            2.0 * rough.magnitude_for_frequency(0.5, 1.0)
        } else {
            let om01 = (-w01).acos();
            -2.0 * rough.magnitude_for_frequency(om01 / std::f64::consts::TAU, 1.0)
        }
    };

    let mut c: Vec<T> = hn.iter().zip(&hnm).map(|(x, y)| T::from_f64((a * x + b * y) / nn)).collect();
    c[(2 * n + 1) as usize] = T::HALF;
    FirCoefficients::new(c)
}

fn partial_impulse_response_hn(n: i64, kp: f64) -> Vec<f64> {
    let nu = n as usize;
    let mut alpha = vec![0.0f64; 2 * nu + 1];
    let nf = n as f64;
    alpha[2 * nu] = 1.0 / (1.0 - kp * kp).powi(n as i32);
    if n > 0 {
        alpha[2 * nu - 2] = -(2.0 * nf * kp * kp + 1.0) * alpha[2 * nu];
    }
    if n > 1 {
        alpha[2 * nu - 4] = -(4.0 * nf + 1.0 + (nf - 1.0) * (2.0 * nf - 1.0) * kp * kp) / (2.0 * nf) * alpha[2 * nu - 2]
            - (2.0 * nf + 1.0) * ((nf + 1.0) * kp * kp + 1.0) / (2.0 * nf) * alpha[2 * nu];
    }
    let mut k = n;
    while k >= 3 {
        let ku = k as usize;
        let kf = k as f64;
        // JUCE does these products in int and then converts; the values are
        // small enough that f64 gives the same numbers.
        let nn2 = nf * (nf + 2.0);
        let c1 = (3.0 * (nn2 - kf * (kf - 2.0)) + 2.0 * kf - 3.0 + 2.0 * (kf - 2.0) * (2.0 * kf - 3.0) * kp * kp) * alpha[2 * ku - 4];
        let c2 = (3.0 * (nn2 - (kf - 1.0) * (kf + 1.0)) + 2.0 * (2.0 * kf - 1.0) + 2.0 * kf * (2.0 * kf - 1.0) * kp * kp) * alpha[2 * ku - 2];
        let c3 = (nn2 - (kf - 1.0) * (kf + 1.0)) * alpha[2 * ku];
        let c4 = nn2 - (kf - 3.0) * (kf - 1.0);
        alpha[2 * ku - 6] = -(c1 + c2 + c3) / c4;
        k -= 1;
    }

    let mut ai = vec![0.0f64; 2 * nu + 2];
    for k in 0..=nu {
        ai[2 * k + 1] = alpha[2 * k] / (2.0 * k as f64 + 1.0);
    }
    let mut hn = vec![0.0f64; 4 * nu + 3];
    for k in 0..=nu {
        hn[2 * nu + 1 + (2 * k + 1)] = 0.5 * ai[2 * k + 1];
        hn[2 * nu + 1 - (2 * k + 1)] = 0.5 * ai[2 * k + 1];
    }
    hn
}

/// The polyphase all-pass structure of a half-band IIR low-pass: two
/// branches of cascaded all-pass sections, one of them delayed by a sample.
#[derive(Debug, Clone)]
pub struct IirPolyphaseAllpassStructure {
    /// The all-pass coefficient of every section, alternating direct/delayed.
    pub alpha: Vec<f64>,
}

impl IirPolyphaseAllpassStructure {
    /// Coefficients of the direct path's sections.
    pub fn direct_path(&self) -> impl Iterator<Item = f64> + '_ {
        self.alpha.iter().step_by(2).copied()
    }

    /// Coefficients of the delayed path's sections (after its unit delay).
    pub fn delayed_path(&self) -> impl Iterator<Item = f64> + '_ {
        self.alpha.iter().skip(1).step_by(2).copied()
    }
}

/// Half-band IIR low-pass as two cascades of all-pass filters, which is
/// minimum phase and cheap. `stopband_amplitude_db` is between -300 and -10.
pub fn iir_low_pass_half_band_polyphase_allpass<T: Float>(
    normalised_transition_width: T,
    stopband_amplitude_db: T,
) -> IirPolyphaseAllpassStructure {
    let tw = normalised_transition_width.to_f64();
    let sb = stopband_amplitude_db.to_f64();
    assert!(tw > 0.0 && tw <= 0.5);
    assert!(sb > -300.0 && sb < -10.0);

    let wt = std::f64::consts::TAU * tw;
    let ds = Decibels::decibels_to_gain_with_floor(stopband_amplitude_db, T::from_f64(-300.0)).to_f64();

    let k = ((PI - wt) / 4.0).tan().powi(2);
    let kp = (1.0 - k * k).sqrt();
    let e = (1.0 - kp.sqrt()) / (1.0 + kp.sqrt()) * 0.5;
    let q = e + 2.0 * e.powi(5) + 15.0 * e.powi(9) + 150.0 * e.powi(13);

    let k1 = ds * ds / (1.0 - ds * ds);
    let mut n = ((k1 * k1 / 16.0).ln() / q.ln()).ceil().round() as i64;
    if n % 2 == 0 {
        n += 1;
    }
    if n == 1 {
        n = 3;
    }

    let half = (n - 1) / 2;
    let nf = n as f64;
    let mut ai = Vec::with_capacity(half as usize);
    for i in 1..=half {
        let fi = i as f64;
        let mut num = 0.0;
        let mut delta: f64 = 1.0;
        let mut m = 0i32;
        while delta.abs() > 1e-100 {
            let mf = m as f64;
            delta = (-1f64).powi(m) * q.powf(mf * (mf + 1.0)) * ((2.0 * mf + 1.0) * PI * fi / nf).sin();
            num += delta;
            m += 1;
        }
        num *= 2.0 * q.powf(0.25);

        let mut den = 0.0;
        delta = 1.0;
        m = 1;
        while delta.abs() > 1e-100 {
            let mf = m as f64;
            delta = (-1f64).powi(m) * q.powf(mf * mf) * (mf * std::f64::consts::TAU * fi / nf).cos();
            den += delta;
            m += 1;
        }
        den = 1.0 + 2.0 * den;

        let wi = num / den;
        let api = ((1.0 - wi * wi * k) * (1.0 - wi * wi / k)).sqrt() / (1.0 + wi * wi);
        ai.push((1.0 - api) / (1.0 + api));
    }

    IirPolyphaseAllpassStructure { alpha: ai }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_band_fir_shape() {
        let c = fir_low_pass_half_band_equiripple(0.06f64, -70.0);
        let taps = &c.coefficients;
        let len = taps.len();
        assert_eq!(len % 4, 3, "length is 4n + 3");
        let mid = len / 2;
        assert_eq!(taps[mid], 0.5);
        for i in 0..len {
            // Symmetric.
            assert!((taps[i] - taps[len - 1 - i]).abs() < 1e-12);
            // Every other tap but the middle is zero.
            if i != mid && (i as i64 - mid as i64) % 2 == 0 {
                assert_eq!(taps[i], 0.0);
            }
        }
        // Passes DC with unity gain and stops near Nyquist.
        assert!((c.magnitude_for_frequency(0.0, 1.0) - 1.0).abs() < 1e-3);
        assert!(c.magnitude_for_frequency(0.49, 1.0) < 10f64.powf(-65.0 / 20.0));
    }

    #[test]
    fn half_band_iir_has_alternating_sections() {
        let s = iir_low_pass_half_band_polyphase_allpass(0.06f64, -70.0);
        assert!(!s.alpha.is_empty());
        for a in &s.alpha {
            assert!(*a > 0.0 && *a < 1.0);
        }
        assert_eq!(s.direct_path().count() + s.delayed_path().count(), s.alpha.len());
    }
}
