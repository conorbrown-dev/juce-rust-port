//! Oversampling, from `juce_Oversampling`. Runs a section of processing at
//! 2, 4, 8 or 16 times the host rate, so a distortion stage's new harmonics
//! have room above the audible band and get filtered out on the way down
//! instead of folding back as aliasing.
//!
//! Each 2x stage uses a half-band low-pass: either a linear-phase FIR (more
//! latency, no phase change) or a polyphase IIR (little latency, some phase
//! change, cheaper).

use crate::block::AudioBlock;
use crate::delay_line::{DelayInterpolation, DelayLine};
use crate::filter_design::{fir_low_pass_half_band_equiripple, iir_low_pass_half_band_polyphase_allpass};
use crate::spec::ProcessSpec;
use crate::util::snap_to_zero;
use ferrite_audio_basics::AudioBuffer;
use ferrite_core::{approximately_equal, Float};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OversamplingFilterType {
    /// Minimum-phase IIR. Low latency, cheap.
    HalfBandPolyphaseIir,
    /// Linear-phase FIR. Higher latency, no phase distortion.
    HalfBandFirEquiripple,
}

#[derive(Debug)]
struct FirStage<T: Float> {
    up: Vec<T>,
    down: Vec<T>,
    state_up: Vec<Vec<T>>,
    state_down: Vec<Vec<T>>,
    state_down2: Vec<Vec<T>>,
    position: Vec<usize>,
}

impl<T: Float> FirStage<T> {
    fn new(num_channels: usize, tw_up: f64, db_up: f64, tw_down: f64, db_down: f64) -> Self {
        let up = fir_low_pass_half_band_equiripple(T::from_f64(tw_up), T::from_f64(db_up)).coefficients;
        let down = fir_low_pass_half_band_equiripple(T::from_f64(tw_down), T::from_f64(db_down)).coefficients;
        let n_up = up.len();
        let n_down = down.len();
        Self {
            state_up: vec![vec![T::ZERO; n_up]; num_channels],
            state_down: vec![vec![T::ZERO; n_down]; num_channels],
            state_down2: vec![vec![T::ZERO; n_down / 4 + 1]; num_channels],
            position: vec![0; num_channels],
            up,
            down,
        }
    }

    fn latency(&self) -> f64 {
        ((self.up.len() - 1) + (self.down.len() - 1)) as f64 * 0.5
    }

    fn reset(&mut self) {
        for s in self.state_up.iter_mut().chain(&mut self.state_down).chain(&mut self.state_down2) {
            s.fill(T::ZERO);
        }
        self.position.fill(0);
    }

    fn up(&mut self, ch: usize, input: &[T], out: &mut [T]) {
        let fir = &self.up;
        let n = fir.len();
        let ndiv2 = n / 2;
        let buf = &mut self.state_up[ch];
        for (i, &x) in input.iter().enumerate() {
            buf[n - 1] = T::TWO * x;
            let mut acc = T::ZERO;
            let mut k = 0;
            while k < ndiv2 {
                acc += (buf[k] + buf[n - k - 1]) * fir[k];
                k += 2;
            }
            out[i << 1] = acc;
            out[(i << 1) + 1] = buf[ndiv2 + 1] * fir[ndiv2];
            let mut k = 0;
            while k < n - 2 {
                buf[k] = buf[k + 2];
                k += 2;
            }
        }
    }

    fn down(&mut self, ch: usize, input: &[T], out: &mut [T]) {
        let fir = &self.down;
        let n = fir.len();
        let ndiv2 = n / 2;
        let ndiv4 = ndiv2 / 2;
        let buf = &mut self.state_down[ch];
        let buf2 = &mut self.state_down2[ch];
        let mut pos = self.position[ch];
        for (i, y) in out.iter_mut().enumerate() {
            buf[n - 1] = input[i << 1];
            let mut acc = T::ZERO;
            let mut k = 0;
            while k < ndiv2 {
                acc += (buf[k] + buf[n - k - 1]) * fir[k];
                k += 2;
            }
            acc += buf2[pos] * fir[ndiv2];
            buf2[pos] = input[(i << 1) + 1];
            *y = acc;
            for k in 0..n - 2 {
                buf[k] = buf[k + 2];
            }
            pos = if pos == 0 { ndiv4 } else { pos - 1 };
        }
        self.position[ch] = pos;
    }
}

#[derive(Debug)]
struct IirStage<T: Float> {
    up: Vec<T>,
    down: Vec<T>,
    v1_up: Vec<Vec<T>>,
    v1_down: Vec<Vec<T>>,
    delay_down: Vec<T>,
    latency: f64,
}

/// Group delay at DC, in samples, of the polyphase structure seen as one
/// filter: the direct path plus the delayed path, both in z^-2 sections.
fn polyphase_latency(alpha: &[f64]) -> f64 {
    let f = 0.0001;
    let w = std::f64::consts::TAU * f;
    // e^{-jw} and e^{-2jw} as (re, im).
    let z1 = (w.cos(), -w.sin());
    let z2 = ((2.0 * w).cos(), -(2.0 * w).sin());
    let mul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    let div = |a: (f64, f64), b: (f64, f64)| {
        let d = b.0 * b.0 + b.1 * b.1;
        ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
    };
    // Each section is (a + z^-2) / (1 + a z^-2).
    let section = |a: f64| div((a + z2.0, z2.1), (1.0 + a * z2.0, a * z2.1));
    let mut direct = (1.0, 0.0);
    for &a in alpha.iter().step_by(2) {
        direct = mul(direct, section(a));
    }
    let mut delayed = z1;
    for &a in alpha.iter().skip(1).step_by(2) {
        delayed = mul(delayed, section(a));
    }
    let h = (direct.0 + delayed.0, direct.1 + delayed.1);
    -h.1.atan2(h.0) / w
}

impl<T: Float> IirStage<T> {
    fn new(num_channels: usize, tw_up: f64, db_up: f64, tw_down: f64, db_down: f64) -> Self {
        let s_up = iir_low_pass_half_band_polyphase_allpass(T::from_f64(tw_up), T::from_f64(db_up));
        let s_down = iir_low_pass_half_band_polyphase_allpass(T::from_f64(tw_down), T::from_f64(db_down));
        let latency = polyphase_latency(&s_up.alpha) + polyphase_latency(&s_down.alpha);
        let collect = |s: &crate::filter_design::IirPolyphaseAllpassStructure| -> Vec<T> {
            s.direct_path().chain(s.delayed_path()).map(T::from_f64).collect()
        };
        let up = collect(&s_up);
        let down = collect(&s_down);
        Self {
            v1_up: vec![vec![T::ZERO; up.len()]; num_channels],
            v1_down: vec![vec![T::ZERO; down.len()]; num_channels],
            delay_down: vec![T::ZERO; num_channels],
            up,
            down,
            latency,
        }
    }

    fn reset(&mut self) {
        for v in self.v1_up.iter_mut().chain(&mut self.v1_down) {
            v.fill(T::ZERO);
        }
        self.delay_down.fill(T::ZERO);
    }

    #[inline]
    fn cascade(coeffs: &[T], state: &mut [T], mut x: T) -> T {
        for (a, s) in coeffs.iter().zip(state.iter_mut()) {
            let y = *a * x + *s;
            *s = x - *a * y;
            x = y;
        }
        x
    }

    fn up(&mut self, ch: usize, input: &[T], out: &mut [T]) {
        let num = self.up.len();
        let direct = num - num / 2;
        let (cd, cl) = self.up.split_at(direct);
        let (sd, sl) = self.v1_up[ch].split_at_mut(direct);
        for (i, &x) in input.iter().enumerate() {
            out[i << 1] = Self::cascade(cd, sd, x);
            out[(i << 1) + 1] = Self::cascade(cl, sl, x);
        }
        for s in self.v1_up[ch].iter_mut() {
            snap_to_zero(s);
        }
    }

    fn down(&mut self, ch: usize, input: &[T], out: &mut [T]) {
        let num = self.down.len();
        let direct = num - num / 2;
        let (cd, cl) = self.down.split_at(direct);
        let (sd, sl) = self.v1_down[ch].split_at_mut(direct);
        let mut delay = self.delay_down[ch];
        for (i, y) in out.iter_mut().enumerate() {
            let direct_out = Self::cascade(cd, sd, input[i << 1]);
            let delayed_out = Self::cascade(cl, sl, input[(i << 1) + 1]);
            *y = (delay + direct_out) * T::HALF;
            delay = delayed_out;
        }
        self.delay_down[ch] = delay;
        for s in self.v1_down[ch].iter_mut() {
            snap_to_zero(s);
        }
    }
}

#[derive(Debug)]
enum Kind<T: Float> {
    Dummy,
    Fir(FirStage<T>),
    Iir(IirStage<T>),
}

#[derive(Debug)]
struct Stage<T: Float> {
    kind: Kind<T>,
    factor: usize,
    buffer: AudioBuffer<T>,
}

impl<T: Float> Stage<T> {
    fn latency(&self) -> f64 {
        match &self.kind {
            Kind::Dummy => 0.0,
            Kind::Fir(s) => s.latency(),
            Kind::Iir(s) => s.latency,
        }
    }

    fn reset(&mut self) {
        self.buffer.clear();
        match &mut self.kind {
            Kind::Dummy => {}
            Kind::Fir(s) => s.reset(),
            Kind::Iir(s) => s.reset(),
        }
    }

    fn up_channel(&mut self, ch: usize, input: &[T]) {
        let out = &mut self.buffer.channel_mut(ch)[..input.len() * self.factor];
        match &mut self.kind {
            Kind::Dummy => out.copy_from_slice(input),
            Kind::Fir(s) => s.up(ch, input, out),
            Kind::Iir(s) => s.up(ch, input, out),
        }
    }

    fn down_channel(&mut self, ch: usize, out: &mut [T]) {
        let n = out.len() * self.factor;
        let input = &self.buffer.channel(ch)[..n];
        match &mut self.kind {
            Kind::Dummy => out.copy_from_slice(input),
            Kind::Fir(s) => s.down(ch, input, out),
            Kind::Iir(s) => s.down(ch, input, out),
        }
    }
}

/// Up- and down-samples a block by 2^n.
///
/// ```ignore
/// let mut os = Oversampling::<f32>::new(2, 2, OversamplingFilterType::HalfBandPolyphaseIir, true, false);
/// os.init_processing(max_block_size);
/// let mut up = os.process_samples_up(&block);
/// shaper.process(&mut up);
/// os.process_samples_down(&mut block);
/// ```
#[derive(Debug)]
pub struct Oversampling<T: Float> {
    stages: Vec<Stage<T>>,
    num_channels: usize,
    factor: usize,
    use_integer_latency: bool,
    fractional_delay: T,
    delay: DelayLine<T>,
    is_ready: bool,
}

impl<T: Float> Oversampling<T> {
    /// No oversampling: a single pass-through stage.
    pub fn new_dummy(num_channels: usize) -> Self {
        assert!(num_channels > 0);
        let mut o = Self::empty(num_channels, false);
        o.add_dummy_oversampling_stage();
        o
    }

    /// Oversampling by 2^`factor_log2` (0 to 4), using JUCE's preset stage
    /// settings for the chosen filter type and quality.
    pub fn new(
        num_channels: usize,
        factor_log2: usize,
        filter_type: OversamplingFilterType,
        maximum_quality: bool,
        use_integer_latency: bool,
    ) -> Self {
        assert!(factor_log2 < 5 && num_channels > 0);
        let mut o = Self::empty(num_channels, use_integer_latency);
        if factor_log2 == 0 {
            o.add_dummy_oversampling_stage();
            return o;
        }
        for n in 0..factor_log2 {
            let first = if n == 0 { 0.5 } else { 1.0 };
            // JUCE computes these in float; round the same way.
            let tw_up = ((if maximum_quality { 0.10f32 } else { 0.12 }) * first as f32) as f64;
            let tw_down = ((if maximum_quality { 0.12f32 } else { 0.15 }) * first as f32) as f64;
            let (start_up, start_down, step) =
                if maximum_quality { (-90.0, -75.0, 10.0) } else { (-70.0, -60.0, 8.0) };
            o.add_oversampling_stage(
                filter_type,
                tw_up,
                start_up + step * n as f64,
                tw_down,
                start_down + step * n as f64,
            );
        }
        o
    }

    fn empty(num_channels: usize, use_integer_latency: bool) -> Self {
        Self {
            stages: Vec::new(),
            num_channels,
            factor: 1,
            use_integer_latency,
            fractional_delay: T::ZERO,
            delay: DelayLine::new(8, DelayInterpolation::Thiran),
            is_ready: false,
        }
    }

    pub fn add_dummy_oversampling_stage(&mut self) {
        self.stages.push(Stage { kind: Kind::Dummy, factor: 1, buffer: AudioBuffer::new(0, 0) });
        self.is_ready = false;
    }

    /// Adds a 2x stage with its own filter settings.
    pub fn add_oversampling_stage(
        &mut self,
        filter_type: OversamplingFilterType,
        transition_width_up: f64,
        stopband_db_up: f64,
        transition_width_down: f64,
        stopband_db_down: f64,
    ) {
        let n = self.num_channels;
        let kind = match filter_type {
            OversamplingFilterType::HalfBandPolyphaseIir => Kind::Iir(IirStage::new(
                n,
                transition_width_up,
                stopband_db_up,
                transition_width_down,
                stopband_db_down,
            )),
            OversamplingFilterType::HalfBandFirEquiripple => Kind::Fir(FirStage::new(
                n,
                transition_width_up,
                stopband_db_up,
                transition_width_down,
                stopband_db_down,
            )),
        };
        self.stages.push(Stage { kind, factor: 2, buffer: AudioBuffer::new(0, 0) });
        self.factor *= 2;
        self.is_ready = false;
    }

    pub fn clear_oversampling_stages(&mut self) {
        self.stages.clear();
        self.factor = 1;
        self.is_ready = false;
    }

    /// When on, a small extra delay rounds the latency up to whole samples,
    /// which is easier to report to the host and to line dry signals up with.
    pub fn set_using_integer_latency(&mut self, on: bool) {
        self.use_integer_latency = on;
    }

    /// Latency at the host rate, in samples.
    pub fn latency_in_samples(&self) -> T {
        let l = self.uncompensated_latency();
        if self.use_integer_latency {
            l + self.fractional_delay
        } else {
            l
        }
    }

    fn uncompensated_latency(&self) -> T {
        let mut latency = 0.0;
        let mut order = 1usize;
        for s in &self.stages {
            order *= s.factor;
            latency += s.latency() / order as f64;
        }
        T::from_f64(latency)
    }

    pub fn oversampling_factor(&self) -> usize {
        self.factor
    }

    /// Allocates the stage buffers. Call from `prepare_to_play`.
    pub fn init_processing(&mut self, maximum_samples_before_oversampling: usize) {
        assert!(!self.stages.is_empty());
        let mut n = maximum_samples_before_oversampling;
        for s in &mut self.stages {
            n *= s.factor;
            s.buffer.set_size(self.num_channels, n, false, true);
        }
        self.delay.prepare(&ProcessSpec::new(0.0, maximum_samples_before_oversampling, self.num_channels));
        self.update_delay_line();
        self.is_ready = true;
        self.reset();
    }

    pub fn reset(&mut self) {
        if self.is_ready {
            for s in &mut self.stages {
                s.reset();
            }
        }
        self.delay.reset();
    }

    /// Upsamples `input` and returns the oversampled block, which lives in
    /// this object's buffers until the next call.
    pub fn process_samples_up(&mut self, input: &AudioBlock<'_, T>) -> AudioBlock<'_, T> {
        assert!(self.is_ready, "call init_processing first");
        let chans = input.num_channels().min(self.num_channels);
        let mut n = input.num_samples();
        {
            let first = &mut self.stages[0];
            for ch in 0..chans {
                first.up_channel(ch, input.channel(ch));
            }
            n *= first.factor;
        }
        for i in 1..self.stages.len() {
            let (prev, rest) = self.stages.split_at_mut(i);
            let src = &prev[i - 1].buffer;
            let stage = &mut rest[0];
            for ch in 0..chans {
                stage.up_channel(ch, &src.channel(ch)[..n]);
            }
            n *= stage.factor;
        }
        let last = self.stages.last_mut().unwrap();
        AudioBlock::from_buffer_range(&mut last.buffer, 0, n)
    }

    /// Downsamples the oversampled block back into `output`.
    pub fn process_samples_down(&mut self, output: &mut AudioBlock<'_, T>) {
        assert!(self.is_ready, "call init_processing first");
        let chans = output.num_channels().min(self.num_channels);
        let mut n = output.num_samples();
        for s in &self.stages[..self.stages.len() - 1] {
            n *= s.factor;
        }
        for i in (1..self.stages.len()).rev() {
            let (prev, rest) = self.stages.split_at_mut(i);
            let dst = &mut prev[i - 1].buffer;
            let stage = &mut rest[0];
            for ch in 0..chans {
                stage.down_channel(ch, &mut dst.channel_mut(ch)[..n]);
            }
            n /= stage.factor;
        }
        for ch in 0..chans {
            self.stages[0].down_channel(ch, output.channel_mut(ch));
        }
        if self.use_integer_latency && self.fractional_delay > T::ZERO {
            self.delay.process(output);
        }
    }

    fn update_delay_line(&mut self) {
        let latency = self.uncompensated_latency();
        let mut fd = T::ONE - (latency - latency.floor());
        if approximately_equal(fd, T::ONE) {
            fd = T::ZERO;
        } else if fd < T::from_f64(0.618) {
            fd += T::ONE;
        }
        self.fractional_delay = fd;
        self.delay.set_delay(fd);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(filter: OversamplingFilterType, factor_log2: usize, freq: f64) -> (f64, Oversampling<f64>) {
        let sr = 48000.0;
        let block = 64;
        let mut os = Oversampling::<f64>::new(1, factor_log2, filter, true, false);
        os.init_processing(block);
        let mut buf = AudioBuffer::<f64>::new(1, block);
        let mut peak: f64 = 0.0;
        for b in 0..200 {
            for (i, x) in buf.channel_mut(0).iter_mut().enumerate() {
                let t = (b * block + i) as f64 / sr;
                *x = (std::f64::consts::TAU * freq * t).sin();
            }
            {
                let mut blk = AudioBlock::from_buffer(&mut buf);
                let _up = os.process_samples_up(&blk);
                os.process_samples_down(&mut blk);
            }
            if b > 100 {
                peak = buf.channel(0).iter().fold(peak, |p, x| p.max(x.abs()));
            }
        }
        (peak, os)
    }

    #[test]
    fn passes_audio_band_unchanged() {
        for t in [OversamplingFilterType::HalfBandPolyphaseIir, OversamplingFilterType::HalfBandFirEquiripple] {
            for f in 1..=3 {
                let (peak, os) = run(t, f, 1000.0);
                assert!((peak - 1.0).abs() < 0.01, "{t:?} x{}: {peak}", os.oversampling_factor());
            }
        }
    }

    #[test]
    fn fir_latency_matches_impulse() {
        let mut os = Oversampling::<f64>::new(1, 1, OversamplingFilterType::HalfBandFirEquiripple, true, false);
        os.init_processing(256);
        let latency = os.latency_in_samples();
        assert_eq!(latency.fract(), 0.0, "FIR 2x latency is whole: {latency}");
        let mut buf = AudioBuffer::<f64>::new(1, 256);
        buf.channel_mut(0)[0] = 1.0;
        {
            let mut blk = AudioBlock::from_buffer(&mut buf);
            let _ = os.process_samples_up(&blk);
            os.process_samples_down(&mut blk);
        }
        let ch = buf.channel(0);
        let (peak_at, _) = ch.iter().enumerate().fold((0, 0.0), |(bi, bv), (i, &v)| {
            if v.abs() > bv { (i, v.abs()) } else { (bi, bv) }
        });
        assert_eq!(peak_at as f64, latency);
    }

    #[test]
    fn integer_latency_is_whole() {
        let mut os = Oversampling::<f32>::new(2, 2, OversamplingFilterType::HalfBandPolyphaseIir, false, true);
        os.init_processing(128);
        let l = os.latency_in_samples();
        assert!((l - l.round()).abs() < 1e-4, "{l}");
        assert!(l > 0.0 && l < 10.0, "{l}");
    }
}
