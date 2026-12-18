//! Convolution reverb and cabinet simulation, from `juce_Convolution`.
//!
//! The engine is uniformly partitioned overlap-add convolution, the same
//! scheme as JUCE: the impulse response is cut into segments, each segment's
//! spectrum is multiplied with a history of input spectra, and the results are
//! summed. With zero latency the current, partly filled input block is
//! re-transformed on every call so output never waits for a full block.
//!
//! Differences from JUCE:
//! - FFTs use `realfft` with full complex bins; JUCE drops the Nyquist bin.
//! - Loading runs on a short-lived thread per load instead of a shared
//!   background message queue.
//! - Only `f32`, as in JUCE.

use crate::block::AudioBlock;
use crate::impulse_response::{self, ImpulseResponse, IrOptions};
use crate::spec::ProcessSpec;
use ferrite_audio_basics::AudioBuffer;
use ferrite_core::SmoothedValue;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

type C32 = Complex<f32>;

/// One channel of uniformly partitioned convolution.
struct Engine {
    block_size: usize,
    fft_size: usize,
    num_segments: usize,
    num_input_segments: usize,
    current_segment: usize,
    input_data_pos: usize,
    fft: Arc<dyn RealToComplex<f32>>,
    ifft: Arc<dyn ComplexToReal<f32>>,
    input_data: Vec<f32>,
    time_scratch: Vec<f32>,
    output_data: Vec<f32>,
    overlap_data: Vec<f32>,
    temp_spectrum: Vec<C32>,
    out_spectrum: Vec<C32>,
    input_segments: Vec<Vec<C32>>,
    impulse_segments: Vec<Vec<C32>>,
    fwd_scratch: Vec<C32>,
    inv_scratch: Vec<C32>,
}

impl Engine {
    fn new(samples: &[f32], max_block_size: usize, planner: &mut RealFftPlanner<f32>) -> Self {
        let block_size = max_block_size.max(1).next_power_of_two();
        let fft_size = if block_size > 128 { 2 * block_size } else { 4 * block_size };
        let seg_len = fft_size - block_size;
        let num_segments = samples.len() / seg_len + 1;
        let num_input_segments = if block_size > 128 { num_segments } else { 3 * num_segments };
        let bins = fft_size / 2 + 1;
        let fft = planner.plan_fft_forward(fft_size);
        let ifft = planner.plan_fft_inverse(fft_size);
        let mut fwd_scratch = fft.make_scratch_vec();
        let inv_scratch = ifft.make_scratch_vec();

        // The inverse FFT is unnormalised, so fold 1/N into the IR spectra.
        let norm = 1.0 / fft_size as f32;
        let mut time = vec![0.0f32; fft_size];
        let mut impulse_segments = Vec::with_capacity(num_segments);
        let mut pos = 0;
        for _ in 0..num_segments {
            time.fill(0.0);
            let n = seg_len.min(samples.len().saturating_sub(pos));
            time[..n].copy_from_slice(&samples[pos..pos + n]);
            let mut spec = vec![C32::new(0.0, 0.0); bins];
            fft.process_with_scratch(&mut time, &mut spec, &mut fwd_scratch).expect("fft sizes");
            for c in &mut spec {
                *c *= norm;
            }
            impulse_segments.push(spec);
            pos += seg_len;
        }

        Self {
            block_size,
            fft_size,
            num_segments,
            num_input_segments,
            current_segment: 0,
            input_data_pos: 0,
            input_data: vec![0.0; fft_size],
            time_scratch: vec![0.0; fft_size],
            output_data: vec![0.0; fft_size],
            overlap_data: vec![0.0; fft_size],
            temp_spectrum: vec![C32::new(0.0, 0.0); bins],
            out_spectrum: vec![C32::new(0.0, 0.0); bins],
            input_segments: vec![vec![C32::new(0.0, 0.0); bins]; num_input_segments],
            impulse_segments,
            fwd_scratch,
            inv_scratch,
            fft,
            ifft,
        }
    }

    fn reset(&mut self) {
        self.input_data.fill(0.0);
        self.output_data.fill(0.0);
        self.overlap_data.fill(0.0);
        for c in &mut self.temp_spectrum {
            *c = C32::new(0.0, 0.0);
        }
        for s in &mut self.input_segments {
            s.fill(C32::new(0.0, 0.0));
        }
        self.current_segment = 0;
        self.input_data_pos = 0;
    }

    /// Transforms the input buffer into the current input segment.
    fn transform_input(&mut self) {
        self.time_scratch.copy_from_slice(&self.input_data);
        let seg = &mut self.input_segments[self.current_segment];
        self.fft
            .process_with_scratch(&mut self.time_scratch, seg, &mut self.fwd_scratch)
            .expect("fft sizes");
    }

    /// Sums every older input segment times its IR segment into the temp
    /// spectrum.
    fn accumulate_history(&mut self) {
        self.temp_spectrum.fill(C32::new(0.0, 0.0));
        let step = self.num_input_segments / self.num_segments;
        let mut index = self.current_segment;
        for i in 1..self.num_segments {
            index += step;
            if index >= self.num_input_segments {
                index -= self.num_input_segments;
            }
            let x = &self.input_segments[index];
            let h = &self.impulse_segments[i];
            for ((o, a), b) in self.temp_spectrum.iter_mut().zip(x).zip(h) {
                *o += a * b;
            }
        }
    }

    /// Adds the current segment's product and transforms back to time.
    fn finish_block(&mut self) {
        self.out_spectrum.copy_from_slice(&self.temp_spectrum);
        let x = &self.input_segments[self.current_segment];
        let h = &self.impulse_segments[0];
        for ((o, a), b) in self.out_spectrum.iter_mut().zip(x).zip(h) {
            *o += a * b;
        }
        let last = self.out_spectrum.len() - 1;
        self.out_spectrum[0].im = 0.0;
        self.out_spectrum[last].im = 0.0;
        // Ignore the imaginary-part check: both ends are zeroed above.
        let _ = self.ifft.process_with_scratch(&mut self.out_spectrum, &mut self.output_data, &mut self.inv_scratch);
    }

    fn end_of_block(&mut self) {
        let (b, f) = (self.block_size, self.fft_size);
        self.input_data.fill(0.0);
        // Extra step when the FFT is more than twice the block.
        for k in b..f - b {
            self.output_data[k] += self.overlap_data[k];
        }
        self.overlap_data[..f - b].copy_from_slice(&self.output_data[b..f]);
        self.current_segment =
            if self.current_segment > 0 { self.current_segment - 1 } else { self.num_input_segments - 1 };
    }

    /// Zero-latency processing, in place.
    fn process(&mut self, samples: &mut [f32]) {
        let n = samples.len();
        let mut done = 0;
        while done < n {
            let was_empty = self.input_data_pos == 0;
            let count = (n - done).min(self.block_size - self.input_data_pos);
            let pos = self.input_data_pos;
            self.input_data[pos..pos + count].copy_from_slice(&samples[done..done + count]);

            self.transform_input();
            if was_empty {
                self.accumulate_history();
            }
            self.finish_block();

            for i in 0..count {
                samples[done + i] = self.output_data[pos + i] + self.overlap_data[pos + i];
            }

            self.input_data_pos += count;
            if self.input_data_pos == self.block_size {
                self.input_data_pos = 0;
                self.end_of_block();
            }
            done += count;
        }
    }

    /// Processing with one block of latency, which is cheaper because each
    /// block is transformed once. In place.
    fn process_with_added_latency(&mut self, samples: &mut [f32]) {
        let n = samples.len();
        let mut done = 0;
        while done < n {
            let count = (n - done).min(self.block_size - self.input_data_pos);
            let pos = self.input_data_pos;
            self.input_data[pos..pos + count].copy_from_slice(&samples[done..done + count]);
            samples[done..done + count].copy_from_slice(&self.output_data[pos..pos + count]);
            done += count;
            self.input_data_pos += count;

            if self.input_data_pos == self.block_size {
                self.transform_input();
                self.accumulate_history();
                self.finish_block();
                let b = self.block_size;
                for k in 0..b {
                    self.output_data[k] += self.overlap_data[k];
                }
                self.end_of_block();
                self.input_data_pos = 0;
            }
        }
    }
}

/// Two channels of head engines, plus optional tail engines for a
/// non-uniform split, from JUCE's `MultichannelEngine`.
struct MultichannelEngine {
    head: Vec<Engine>,
    tail: Vec<Engine>,
    tail_buffer: Vec<f32>,
    latency: usize,
    ir_size: usize,
    is_zero_delay: bool,
}

impl MultichannelEngine {
    fn new(ir: &[Vec<f32>], max_block_size: usize, max_buffer_size: usize, head_size: usize, is_zero_delay: bool) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let len = ir[0].len();
        let chan = |i: usize| &ir[i.min(ir.len() - 1)];
        let mut head = Vec::new();
        let mut tail = Vec::new();
        if head_size == 0 {
            for i in 0..2 {
                head.push(Engine::new(chan(i), max_buffer_size, &mut planner));
            }
        } else {
            let size = len.min(head_size);
            for i in 0..2 {
                head.push(Engine::new(&chan(i)[..size], max_buffer_size, &mut planner));
            }
            let tail_block = head_size + if is_zero_delay { 0 } else { max_buffer_size };
            if size != len {
                for i in 0..2 {
                    tail.push(Engine::new(&chan(i)[size..], tail_block, &mut planner));
                }
            }
        }
        Self {
            head,
            tail,
            tail_buffer: vec![0.0; max_block_size.max(1)],
            latency: if is_zero_delay { 0 } else { max_buffer_size },
            ir_size: len,
            is_zero_delay,
        }
    }

    fn reset(&mut self) {
        for e in self.head.iter_mut().chain(&mut self.tail) {
            e.reset();
        }
    }

    fn process(&mut self, block: &mut AudioBlock<'_, f32>) {
        let chans = self.head.len().min(block.num_channels());
        let n = block.num_samples();
        let chunk = self.tail_buffer.len();
        for ch in 0..chans {
            let data = block.channel_mut(ch);
            let mut start = 0;
            while start < n {
                let len = chunk.min(n - start);
                let part = &mut data[start..start + len];
                let tail_part = &mut self.tail_buffer[..len];
                if !self.tail.is_empty() {
                    tail_part.copy_from_slice(part);
                    self.tail[ch].process_with_added_latency(tail_part);
                }
                if self.is_zero_delay {
                    self.head[ch].process(part);
                } else {
                    self.head[ch].process_with_added_latency(part);
                }
                if !self.tail.is_empty() {
                    for (o, t) in part.iter_mut().zip(tail_part.iter()) {
                        *o += *t;
                    }
                }
                start += len;
            }
        }
        for ch in chans..block.num_channels() {
            let (src, dst) = block.channel_pair_mut(0, ch);
            dst.copy_from_slice(src);
        }
    }
}

/// What the engine is built from, shared with loader threads.
struct FactoryState {
    spec: ProcessSpec,
    ir: Vec<Vec<f32>>,
    original_sample_rate: f64,
    normalise: bool,
    applied_generation: u64,
}

struct Shared {
    factory: Mutex<FactoryState>,
    pending: Mutex<Option<Box<MultichannelEngine>>>,
    retired: Mutex<Vec<Box<MultichannelEngine>>>,
    generation: AtomicU64,
    latency: usize,
    head_size: usize,
    zero_latency: bool,
}

impl Shared {
    fn make_engine(&self, f: &FactoryState) -> Box<MultichannelEngine> {
        let mut ir = impulse_response::resample(&f.ir, f.original_sample_rate, f.spec.sample_rate);
        if f.normalise {
            impulse_response::normalise(&mut ir);
        } else {
            let gain = (f.original_sample_rate / f.spec.sample_rate) as f32;
            for ch in &mut ir {
                for x in ch.iter_mut() {
                    *x *= gain;
                }
            }
        }
        let current_latency = f.spec.maximum_block_size.max(self.latency);
        let max_buffer_size = if self.zero_latency {
            f.spec.maximum_block_size
        } else {
            current_latency.next_power_of_two()
        };
        Box::new(MultichannelEngine::new(
            &ir,
            f.spec.maximum_block_size,
            max_buffer_size,
            self.head_size,
            self.zero_latency,
        ))
    }

    fn set_impulse_response(&self, generation: u64, ir: ImpulseResponse, options: IrOptions) {
        let mut f = self.factory.lock().unwrap();
        if generation < f.applied_generation {
            return; // A newer load already ran.
        }
        f.applied_generation = generation;
        let fixed = impulse_response::fix_num_channels(&ir, options.stereo);
        f.ir = if options.trim { impulse_response::trim(&fixed) } else { fixed };
        f.original_sample_rate = ir.sample_rate;
        f.normalise = options.normalise;
        let engine = self.make_engine(&f);
        // Replace any engine the audio thread hasn't picked up yet. The old
        // one is dropped here, on this thread.
        let old = self.pending.lock().unwrap().replace(engine);
        drop(old);
        self.retired.lock().unwrap().clear();
    }
}

/// Loads impulse responses into a [`Convolution`] from any thread.
#[derive(Clone)]
pub struct ConvolutionLoader {
    shared: Arc<Shared>,
}

impl ConvolutionLoader {
    /// Prepares `ir` on a background thread and hands it to the audio thread,
    /// which crossfades to it over 50 ms.
    pub fn load_impulse_response(&self, ir: ImpulseResponse, options: IrOptions) {
        let generation = self.shared.generation.fetch_add(1, Ordering::SeqCst) + 1;
        let shared = Arc::clone(&self.shared);
        std::thread::spawn(move || shared.set_impulse_response(generation, ir, options));
    }

    /// Same as `load_impulse_response`, but waits until the engine is built.
    /// Not for the audio thread.
    pub fn load_impulse_response_blocking(&self, ir: ImpulseResponse, options: IrOptions) {
        let generation = self.shared.generation.fetch_add(1, Ordering::SeqCst) + 1;
        self.shared.set_impulse_response(generation, ir, options);
    }

    /// Frees engines the audio thread has finished with. Loads also do this.
    pub fn collect_garbage(&self) {
        if let Ok(mut r) = self.shared.retired.lock() {
            r.clear();
        }
    }
}

/// Crossfades from the old engine to the new one, from JUCE's
/// `CrossoverMixer`.
struct CrossoverMixer {
    smoother: SmoothedValue<f32>,
    smoother_buffer: Vec<f32>,
    mix_buffer: AudioBuffer<f32>,
}

impl CrossoverMixer {
    fn new() -> Self {
        Self { smoother: SmoothedValue::new(1.0), smoother_buffer: Vec::new(), mix_buffer: AudioBuffer::new(0, 0) }
    }

    fn prepare(&mut self, spec: &ProcessSpec) {
        self.smoother.reset(spec.sample_rate, 0.05);
        self.smoother_buffer = vec![0.0; spec.maximum_block_size];
        self.mix_buffer.set_size(spec.num_channels, spec.maximum_block_size, false, true);
        self.reset();
    }

    fn reset(&mut self) {
        self.smoother.set_current_and_target_value(1.0);
    }

    fn begin_transition(&mut self) {
        self.smoother.set_current_and_target_value(1.0);
        self.smoother.set_target_value(0.0);
    }
}

/// Convolution with an impulse response: cabinet simulation, reverb.
///
/// Make one, call [`prepare`](Self::prepare) from `prepare_to_play`, and load
/// impulse responses through [`loader`](Self::loader) from any thread. Call
/// [`process`](Self::process) on the audio thread; it never allocates, locks
/// or frees.
pub struct Convolution {
    shared: Arc<Shared>,
    current: Option<Box<MultichannelEngine>>,
    previous: Option<Box<MultichannelEngine>>,
    crossover: CrossoverMixer,
    volume_dry: [SmoothedValue<f32>; 2],
    volume_wet: [SmoothedValue<f32>; 2],
    dry: AudioBuffer<f32>,
    current_is_bypassed: bool,
    bypassed: bool,
    sample_rate: f64,
}

impl Default for Convolution {
    fn default() -> Self {
        Self::new()
    }
}

impl Convolution {
    /// Zero latency, uniform partitioning.
    pub fn new() -> Self {
        Self::build(0, 0)
    }

    /// Adds `latency` samples of latency (rounded up to a power of two, at
    /// least 64) to save CPU.
    pub fn with_latency(latency: usize) -> Self {
        Self::build(if latency == 0 { 0 } else { latency.next_power_of_two().max(64) }, 0)
    }

    /// Zero latency, with the first `head_size` samples (rounded up to a power
    /// of two, at least 64) in a small-block engine and the rest in a cheaper
    /// large-block one. Good for long reverbs.
    pub fn with_non_uniform(head_size: usize) -> Self {
        Self::build(0, if head_size == 0 { 0 } else { head_size.next_power_of_two().max(64) })
    }

    fn build(latency: usize, head_size: usize) -> Self {
        let spec = ProcessSpec::new(44100.0, 128, 2);
        let shared = Arc::new(Shared {
            factory: Mutex::new(FactoryState {
                spec,
                ir: vec![vec![1.0]],
                original_sample_rate: spec.sample_rate,
                normalise: false,
                applied_generation: 0,
            }),
            pending: Mutex::new(None),
            retired: Mutex::new(Vec::new()),
            generation: AtomicU64::new(0),
            latency,
            head_size,
            zero_latency: latency == 0,
        });
        Self {
            shared,
            current: None,
            previous: None,
            crossover: CrossoverMixer::new(),
            volume_dry: [SmoothedValue::new(0.0), SmoothedValue::new(0.0)],
            volume_wet: [SmoothedValue::new(1.0), SmoothedValue::new(1.0)],
            dry: AudioBuffer::new(0, 0),
            current_is_bypassed: false,
            bypassed: false,
            sample_rate: 44100.0,
        }
    }

    pub fn loader(&self) -> ConvolutionLoader {
        ConvolutionLoader { shared: Arc::clone(&self.shared) }
    }

    /// Loads an impulse response in the background. See [`ConvolutionLoader`].
    pub fn load_impulse_response(&self, ir: ImpulseResponse, options: IrOptions) {
        self.loader().load_impulse_response(ir, options);
    }

    /// Builds the engine for this spec. Blocks; call from `prepare_to_play`.
    pub fn prepare(&mut self, spec: &ProcessSpec) {
        assert!(spec.sample_rate > 0.0 && spec.num_channels > 0 && spec.maximum_block_size > 0);
        self.sample_rate = spec.sample_rate;
        self.crossover.prepare(spec);
        for v in self.volume_dry.iter_mut().chain(&mut self.volume_wet) {
            v.reset(spec.sample_rate, 0.05);
        }
        self.dry.set_size(spec.num_channels.min(2), spec.maximum_block_size, false, true);
        {
            let mut f = self.shared.factory.lock().unwrap();
            f.spec = *spec;
            let engine = self.shared.make_engine(&f);
            self.shared.pending.lock().unwrap().take();
            self.current = Some(engine);
        }
        self.previous = None;
        self.shared.retired.lock().unwrap().clear();
        self.reset();
    }

    pub fn reset(&mut self) {
        self.crossover.reset();
        if let Some(e) = &mut self.current {
            e.reset();
        }
        self.retire_previous();
    }

    /// Crossfades to the dry signal when on.
    pub fn set_bypassed(&mut self, bypassed: bool) {
        self.bypassed = bypassed;
    }

    /// Latency of the current engine, in samples.
    pub fn latency(&self) -> usize {
        self.current.as_ref().map_or(0, |e| e.latency)
    }

    /// Length of the current impulse response, in samples at the
    /// processing rate.
    pub fn current_ir_size(&self) -> usize {
        self.current.as_ref().map_or(0, |e| e.ir_size)
    }

    /// Convolves the block in place.
    pub fn process(&mut self, block: &mut AudioBlock<'_, f32>) {
        assert!(self.current.is_some(), "call prepare first");
        let chans = block.num_channels().min(2);
        let n = block.num_samples();

        if self.volume_dry[0].is_smoothing() {
            for ch in 0..chans {
                self.dry.channel_mut(ch)[..n].copy_from_slice(block.channel(ch));
                self.volume_dry[ch].apply_gain(&mut self.dry.channel_mut(ch)[..n]);
            }
            self.process_wet(block);
            for ch in 0..chans {
                self.volume_wet[ch].apply_gain(block.channel_mut(ch));
                let d = &self.dry.channel(ch)[..n];
                for (o, x) in block.channel_mut(ch).iter_mut().zip(d) {
                    *o += *x;
                }
            }
        } else {
            if !self.current_is_bypassed {
                self.process_wet(block);
            }
            if self.bypassed != self.current_is_bypassed {
                self.current_is_bypassed = self.bypassed;
                let b = self.bypassed;
                for ch in 0..2 {
                    let (from_dry, to_dry) = if b { (0.0, 1.0) } else { (1.0, 0.0) };
                    self.volume_dry[ch].set_current_and_target_value(from_dry);
                    self.volume_dry[ch].set_target_value(to_dry);
                    self.volume_wet[ch].set_current_and_target_value(to_dry);
                    self.volume_wet[ch].set_target_value(from_dry);
                }
            }
        }
    }

    fn process_wet(&mut self, block: &mut AudioBlock<'_, f32>) {
        if self.previous.is_none() {
            self.install_pending_engine();
        }
        let n = block.num_samples();
        if self.crossover.smoother.is_smoothing() {
            let sm = &mut self.crossover.smoother_buffer[..n];
            for s in sm.iter_mut() {
                *s = self.crossover.smoother.next_value();
            }
            let chans = block.num_channels().min(self.crossover.mix_buffer.num_channels());
            // The old engine (or the dry signal) into the mix buffer.
            {
                let mix = &mut self.crossover.mix_buffer;
                for ch in 0..chans {
                    mix.channel_mut(ch)[..n].copy_from_slice(block.channel(ch));
                }
                let mut mix_block = AudioBlock::from_buffer_range(mix, 0, n);
                let mut mix_block = mix_block.subset_channels(0, chans);
                if let Some(p) = &mut self.previous {
                    p.process(&mut mix_block);
                }
                for ch in 0..chans {
                    for (m, s) in mix_block.channel_mut(ch).iter_mut().zip(sm.iter()) {
                        *m *= *s;
                    }
                }
            }
            for s in sm.iter_mut() {
                *s = 1.0 - *s;
            }
            if let Some(c) = &mut self.current {
                c.process(block);
            }
            for ch in 0..chans {
                let mix = &self.crossover.mix_buffer.channel(ch)[..n];
                for ((o, s), m) in block.channel_mut(ch).iter_mut().zip(sm.iter()).zip(mix) {
                    *o = *o * *s + *m;
                }
            }
            if !self.crossover.smoother.is_smoothing() {
                self.retire_previous();
            }
        } else if let Some(c) = &mut self.current {
            c.process(block);
        }
    }

    fn install_pending_engine(&mut self) {
        let new = match self.shared.pending.try_lock() {
            Ok(mut slot) => slot.take(),
            Err(_) => None,
        };
        if let Some(engine) = new {
            self.retire_previous();
            self.previous = self.current.replace(engine);
            self.crossover.begin_transition();
        }
    }

    /// Hands the old engine to another thread to free. If the slot is busy,
    /// it's freed here, as JUCE does when its queue is full.
    fn retire_previous(&mut self) {
        if let Some(p) = self.previous.take() {
            match self.shared.retired.try_lock() {
                Ok(mut r) if r.len() < r.capacity() || r.is_empty() => r.push(p),
                _ => drop(p),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct_convolve(x: &[f32], h: &[f32]) -> Vec<f32> {
        (0..x.len())
            .map(|n| (0..h.len()).filter(|&k| k <= n).map(|k| x[n - k] * h[k]).sum())
            .collect()
    }

    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect()
    }

    #[test]
    fn engine_matches_direct_convolution() {
        let mut planner = RealFftPlanner::new();
        for (ir_len, block, call) in [(300, 64, 17), (1000, 256, 256), (50, 32, 100)] {
            let h = noise(ir_len, 7);
            let x = noise(2000, 3);
            let want = direct_convolve(&x, &h);

            let mut e = Engine::new(&h, block, &mut planner);
            let mut got = x.clone();
            for chunk in got.chunks_mut(call) {
                e.process(chunk);
            }
            for i in 0..x.len() {
                assert!((got[i] - want[i]).abs() < 1e-4, "zero latency ir {ir_len} at {i}: {} vs {}", got[i], want[i]);
            }

            let mut e = Engine::new(&h, block, &mut planner);
            let lat = e.block_size;
            let mut got = x.clone();
            for chunk in got.chunks_mut(call) {
                e.process_with_added_latency(chunk);
            }
            for i in lat..x.len() {
                assert!((got[i] - want[i - lat]).abs() < 1e-4, "latency ir {ir_len} at {i}");
            }
        }
    }

    #[test]
    fn non_uniform_matches_direct_convolution() {
        let h = noise(3000, 11);
        let x = noise(4096, 5);
        let want = direct_convolve(&x, &h);
        let mut e = MultichannelEngine::new(&[h], 64, 64, 256, true);
        let mut buf = AudioBuffer::<f32>::new(1, 64);
        let mut got = Vec::new();
        for chunk in x.chunks(64) {
            buf.channel_mut(0).copy_from_slice(chunk);
            e.process(&mut AudioBlock::from_buffer(&mut buf));
            got.extend_from_slice(buf.channel(0));
        }
        for i in 0..x.len() {
            assert!((got[i] - want[i]).abs() < 1e-3, "at {i}: {} vs {}", got[i], want[i]);
        }
    }

    #[test]
    fn loads_and_crossfades_to_new_ir() {
        let mut conv = Convolution::new();
        let spec = ProcessSpec::new(48000.0, 64, 2);
        conv.prepare(&spec);
        let opts = IrOptions { stereo: false, trim: false, normalise: false, max_length: None };
        conv.loader().load_impulse_response_blocking(ImpulseResponse::new(vec![vec![0.0, 0.5]], 48000.0), opts);

        let mut buf = AudioBuffer::<f32>::new(2, 64);
        // Run long enough for the 50 ms crossfade to finish.
        for _ in 0..60 {
            buf.channel_mut(0).fill(1.0);
            buf.channel_mut(1).fill(1.0);
            conv.process(&mut AudioBlock::from_buffer(&mut buf));
        }
        assert_eq!(conv.current_ir_size(), 2);
        assert!((buf.channel(0)[10] - 0.5).abs() < 1e-5, "{}", buf.channel(0)[10]);
        assert!((buf.channel(1)[10] - 0.5).abs() < 1e-5);
        assert!(conv.previous.is_none());
    }
}
