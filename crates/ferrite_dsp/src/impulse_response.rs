//! Impulse responses for [`Convolution`](crate::Convolution): loading WAV
//! files and the clean-up JUCE applies before building an engine (channel
//! count, trimming silence, resampling, normalising).
//!
//! JUCE resamples with its `ResamplingAudioSource`. This uses a windowed-sinc
//! resampler instead, which is more accurate; the result differs slightly.

use std::io::{Read, Seek};
use std::path::Path;

/// An impulse response: one or two channels of samples at a sample rate.
#[derive(Debug, Clone, PartialEq)]
pub struct ImpulseResponse {
    pub channels: Vec<Vec<f32>>,
    pub sample_rate: f64,
}

/// How to prepare an impulse response, matching JUCE's `Stereo`, `Trim` and
/// `Normalise` flags and its maximum size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IrOptions {
    /// Keep two channels (left IR on the left, right on the right). Off
    /// uses the first channel for both.
    pub stereo: bool,
    /// Cut silence (below -80 dB) from the start and end.
    pub trim: bool,
    /// Scale so impulse responses of different loudness sound similar.
    pub normalise: bool,
    /// Read at most this many samples from a file, at its own rate.
    pub max_length: Option<usize>,
}

impl Default for IrOptions {
    fn default() -> Self {
        Self { stereo: true, trim: true, normalise: true, max_length: None }
    }
}

#[derive(Debug)]
pub enum IrError {
    Wav(hound::Error),
    Empty,
}

impl std::fmt::Display for IrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IrError::Wav(e) => write!(f, "could not read WAV: {e}"),
            IrError::Empty => write!(f, "the file has no audio"),
        }
    }
}

impl std::error::Error for IrError {}

impl From<hound::Error> for IrError {
    fn from(e: hound::Error) -> Self {
        IrError::Wav(e)
    }
}

impl ImpulseResponse {
    pub fn new(channels: Vec<Vec<f32>>, sample_rate: f64) -> Self {
        assert!(sample_rate > 0.0);
        Self { channels, sample_rate }
    }

    pub fn num_samples(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    /// Loads up to two channels of a WAV file.
    pub fn from_wav_file(path: impl AsRef<Path>, max_length: Option<usize>) -> Result<Self, IrError> {
        let reader = hound::WavReader::open(path)?;
        Self::from_wav(reader, max_length)
    }

    /// Loads a WAV file held in memory, such as one built into the plugin
    /// with `include_bytes!`.
    pub fn from_wav_bytes(bytes: &[u8], max_length: Option<usize>) -> Result<Self, IrError> {
        let reader = hound::WavReader::new(std::io::Cursor::new(bytes))?;
        Self::from_wav(reader, max_length)
    }

    fn from_wav<R: Read + Seek>(mut reader: hound::WavReader<R>, max_length: Option<usize>) -> Result<Self, IrError> {
        let spec = reader.spec();
        let file_channels = spec.channels as usize;
        if file_channels == 0 {
            return Err(IrError::Empty);
        }
        let frames = reader.duration() as usize;
        let len = max_length.map_or(frames, |m| m.min(frames));
        let keep = file_channels.min(2);
        let mut channels = vec![Vec::with_capacity(len); keep];
        let total = len * file_channels;

        match spec.sample_format {
            hound::SampleFormat::Float => {
                for (i, s) in reader.samples::<f32>().take(total).enumerate() {
                    let ch = i % file_channels;
                    if ch < keep {
                        channels[ch].push(s?);
                    }
                }
            }
            hound::SampleFormat::Int => {
                let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
                for (i, s) in reader.samples::<i32>().take(total).enumerate() {
                    let ch = i % file_channels;
                    if ch < keep {
                        channels[ch].push(s? as f32 * scale);
                    }
                }
            }
        }
        Ok(Self { channels, sample_rate: spec.sample_rate as f64 })
    }
}

/// Keeps one or two channels, and turns an empty IR into a single 1.0
/// (a pass-through), as JUCE's `fixNumChannels` does.
pub(crate) fn fix_num_channels(ir: &ImpulseResponse, stereo: bool) -> Vec<Vec<f32>> {
    let n = ir.channels.len().min(if stereo { 2 } else { 1 });
    let out: Vec<Vec<f32>> = ir.channels[..n].to_vec();
    if out.is_empty() || out[0].is_empty() {
        return vec![vec![1.0]];
    }
    out
}

/// Cuts samples below -80 dB from both ends, across all channels.
pub(crate) fn trim(buf: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let threshold = 10f32.powf(-80.0 / 20.0);
    let n = buf[0].len();
    let mut begin = n;
    let mut end = n;
    for ch in buf {
        let b = ch.iter().position(|s| s.abs() >= threshold).unwrap_or(n);
        let e = ch.iter().rev().position(|s| s.abs() >= threshold).unwrap_or(n);
        begin = begin.min(b);
        end = end.min(e);
    }
    if begin == n {
        return vec![vec![0.0]; buf.len()];
    }
    let new_len = n.saturating_sub(begin + end).max(1);
    buf.iter().map(|ch| ch[begin..begin + new_len].to_vec()).collect()
}

/// Scales every channel so the loudest has a total energy of 1/64.
pub(crate) fn normalise(buf: &mut [Vec<f32>]) {
    let max_sum = buf
        .iter()
        .map(|ch| ch.iter().fold(0.0f32, |s, x| s + x * x))
        .fold(0.0f32, f32::max);
    let factor = if max_sum < 1e-8 { 1.0 } else { 0.125 / max_sum.sqrt() };
    for ch in buf.iter_mut() {
        for x in ch.iter_mut() {
            *x *= factor;
        }
    }
}

/// Resamples with a Blackman-windowed sinc, low-passing when going down.
pub(crate) fn resample(buf: &[Vec<f32>], src_rate: f64, dst_rate: f64) -> Vec<Vec<f32>> {
    if (src_rate - dst_rate).abs() <= f64::EPSILON * src_rate.max(dst_rate) {
        return buf.to_vec();
    }
    let ratio = src_rate / dst_rate;
    let len = buf[0].len();
    let out_len = ((len as f64 / ratio).max(1.0)).round() as usize;
    let cutoff = (1.0 / ratio).min(1.0);
    let zero_crossings = 32.0;
    let half_width = zero_crossings / cutoff;

    let kernel = |d: f64| -> f64 {
        if d.abs() >= half_width {
            return 0.0;
        }
        let x = cutoff * d;
        let sinc = if x.abs() < 1e-12 {
            1.0
        } else {
            (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
        };
        let blackman = 0.42 + 0.5 * (std::f64::consts::PI * d / half_width).cos()
            + 0.08 * (2.0 * std::f64::consts::PI * d / half_width).cos();
        cutoff * sinc * blackman
    };

    buf.iter()
        .map(|ch| {
            (0..out_len)
                .map(|j| {
                    let t = j as f64 * ratio;
                    let first = (t - half_width).ceil().max(0.0) as usize;
                    let last = ((t + half_width).floor() as usize).min(len.saturating_sub(1));
                    let mut acc = 0.0;
                    for k in first..=last {
                        acc += ch[k] as f64 * kernel(t - k as f64);
                    }
                    acc as f32
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_cuts_silence() {
        let ir = vec![vec![0.0, 0.0, 0.5, 0.2, 0.0, 0.0, 0.0]];
        assert_eq!(trim(&ir), vec![vec![0.5, 0.2]]);
        assert_eq!(trim(&[vec![0.0; 4]]), vec![vec![0.0]]);
    }

    #[test]
    fn normalise_sets_energy() {
        let mut ir = vec![vec![1.0, 1.0, 1.0, 1.0]];
        normalise(&mut ir);
        let e: f32 = ir[0].iter().map(|x| x * x).sum();
        assert!((e - 0.125 * 0.125).abs() < 1e-6);
    }

    #[test]
    fn resample_keeps_low_sine() {
        let src = 44100.0;
        let dst = 48000.0;
        let n = 4410;
        let sine: Vec<f32> = (0..n).map(|i| (std::f64::consts::TAU * 1000.0 * i as f64 / src).sin() as f32).collect();
        let out = resample(&[sine], src, dst);
        assert_eq!(out[0].len(), 4800);
        for j in 200..4600 {
            let want = (std::f64::consts::TAU * 1000.0 * j as f64 / dst).sin() as f32;
            assert!((out[0][j] - want).abs() < 2e-3, "{j}: {} vs {want}", out[0][j]);
        }
    }

    #[test]
    fn wav_round_trip() {
        let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut bytes = std::io::Cursor::new(Vec::new());
        {
            let mut w = hound::WavWriter::new(&mut bytes, spec).unwrap();
            for i in 0..10i16 {
                w.write_sample(i * 1000).unwrap();
                w.write_sample(-i * 1000).unwrap();
            }
            w.finalize().unwrap();
        }
        let ir = ImpulseResponse::from_wav_bytes(bytes.get_ref(), Some(5)).unwrap();
        assert_eq!(ir.channels.len(), 2);
        assert_eq!(ir.num_samples(), 5);
        assert!((ir.channels[0][1] - 1000.0 / 32768.0).abs() < 1e-7);
        assert!((ir.channels[1][1] + 1000.0 / 32768.0).abs() < 1e-7);
        assert_eq!(ir.sample_rate, 48000.0);
    }
}
