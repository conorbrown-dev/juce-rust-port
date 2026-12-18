//! `AudioBuffer`, ported from `juce_AudioSampleBuffer.h`.
//!
//! A set of channels, each a run of samples. It either owns its memory or
//! refers to memory owned by someone else (the host's buffers, in a plugin).
//! The referencing form is what the VST3 wrapper hands to `process_block`, so
//! processing happens in place without copying.

use ferrite_core::Float;
use std::ptr::NonNull;

pub struct AudioBuffer<T: Float> {
    channels: Vec<NonNull<T>>,
    num_samples: usize,
    storage: Vec<T>,
    owns_data: bool,
}

// The buffer only hands out access through &self / &mut self, so moving it to
// another thread is fine as long as the samples are Send.
unsafe impl<T: Float> Send for AudioBuffer<T> {}

impl<T: Float> Default for AudioBuffer<T> {
    fn default() -> Self {
        Self::new(0, 0)
    }
}

impl<T: Float> Clone for AudioBuffer<T> {
    /// Cloning always produces an owning copy of the samples.
    fn clone(&self) -> Self {
        let mut b = Self::new(self.num_channels(), self.num_samples);
        b.make_copy_of(self);
        b
    }
}

impl<T: Float> std::fmt::Debug for AudioBuffer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioBuffer")
            .field("channels", &self.num_channels())
            .field("samples", &self.num_samples)
            .field("owns_data", &self.owns_data)
            .finish()
    }
}

impl<T: Float> AudioBuffer<T> {
    /// Creates an owning, zeroed buffer.
    pub fn new(num_channels: usize, num_samples: usize) -> Self {
        let mut b = Self {
            channels: Vec::new(),
            num_samples: 0,
            storage: Vec::new(),
            owns_data: true,
        };
        b.set_size(num_channels, num_samples, false, true);
        b
    }

    /// Creates a buffer that refers to existing channel memory.
    ///
    /// # Safety
    /// Every pointer must be valid for reads and writes of `num_samples`
    /// samples, the channels must not overlap, and the memory must outlive
    /// the buffer.
    pub unsafe fn from_raw(channel_ptrs: &[*mut T], num_samples: usize) -> Self {
        let mut b = Self {
            channels: Vec::with_capacity(channel_ptrs.len()),
            num_samples,
            storage: Vec::new(),
            owns_data: false,
        };
        b.set_data_to_refer_to(channel_ptrs, num_samples);
        b
    }

    /// Repoints a buffer at existing channel memory, reusing its pointer list
    /// so no allocation happens if the channel count fits.
    ///
    /// # Safety
    /// Same requirements as [`AudioBuffer::from_raw`].
    pub unsafe fn set_data_to_refer_to(&mut self, channel_ptrs: &[*mut T], num_samples: usize) {
        if self.owns_data {
            self.storage = Vec::new();
        }
        self.owns_data = false;
        self.channels.clear();
        for &p in channel_ptrs {
            self.channels.push(NonNull::new(p).expect("null channel pointer"));
        }
        self.num_samples = num_samples;
    }

    /// Resizes the buffer. With `keep_existing`, old samples are copied over;
    /// with `clear_extra`, new space is zeroed (it always is, in practice).
    pub fn set_size(&mut self, num_channels: usize, num_samples: usize, keep_existing: bool, _clear_extra: bool) {
        if self.owns_data && num_channels == self.num_channels() && num_samples == self.num_samples {
            return;
        }
        let mut storage = vec![T::ZERO; num_channels * num_samples.max(1)];
        if keep_existing {
            let ch = num_channels.min(self.num_channels());
            let n = num_samples.min(self.num_samples);
            for c in 0..ch {
                storage[c * num_samples.max(1)..c * num_samples.max(1) + n].copy_from_slice(&self.channel(c)[..n]);
            }
        }
        self.storage = storage;
        self.owns_data = true;
        self.num_samples = num_samples;
        self.rebuild_pointers(num_channels);
    }

    fn rebuild_pointers(&mut self, num_channels: usize) {
        let stride = self.num_samples.max(1);
        let base = self.storage.as_mut_ptr();
        self.channels.clear();
        for c in 0..num_channels {
            // SAFETY: storage holds num_channels * stride samples.
            self.channels.push(unsafe { NonNull::new_unchecked(base.add(c * stride)) });
        }
    }

    /// Reserves room for `n` channel pointers so a later
    /// `set_data_to_refer_to` with up to `n` channels doesn't allocate.
    pub fn reserve_channels(&mut self, n: usize) {
        self.channels.reserve(n.saturating_sub(self.channels.len()));
    }

    /// Shrinks the visible channel count without reallocating (used when the
    /// host gives fewer channels this block).
    pub fn set_num_channels_unchecked(&mut self, n: usize) {
        self.channels.truncate(n);
    }

    #[inline]
    pub fn num_channels(&self) -> usize {
        self.channels.len()
    }

    #[inline]
    pub fn num_samples(&self) -> usize {
        self.num_samples
    }

    #[inline]
    pub fn owns_data(&self) -> bool {
        self.owns_data
    }

    /// Read access to one channel (JUCE's `getReadPointer`).
    #[inline]
    pub fn channel(&self, ch: usize) -> &[T] {
        // SAFETY: pointers are valid for num_samples by construction.
        unsafe { std::slice::from_raw_parts(self.channels[ch].as_ptr(), self.num_samples) }
    }

    /// Write access to one channel (JUCE's `getWritePointer`).
    #[inline]
    pub fn channel_mut(&mut self, ch: usize) -> &mut [T] {
        // SAFETY: &mut self guarantees exclusive access; channels never overlap.
        unsafe { std::slice::from_raw_parts_mut(self.channels[ch].as_ptr(), self.num_samples) }
    }

    /// Mutable access to two different channels at once.
    pub fn channel_pair_mut(&mut self, a: usize, b: usize) -> (&mut [T], &mut [T]) {
        assert_ne!(a, b, "channel_pair_mut needs two different channels");
        let n = self.num_samples;
        // SAFETY: distinct, non-overlapping channels.
        unsafe {
            (
                std::slice::from_raw_parts_mut(self.channels[a].as_ptr(), n),
                std::slice::from_raw_parts_mut(self.channels[b].as_ptr(), n),
            )
        }
    }

    /// Mutable access to every channel at once.
    pub fn channels_mut(&mut self) -> impl Iterator<Item = &mut [T]> + '_ {
        let n = self.num_samples;
        // SAFETY: distinct, non-overlapping channels, borrowed for &mut self.
        self.channels.iter().map(move |p| unsafe { std::slice::from_raw_parts_mut(p.as_ptr(), n) })
    }

    /// Raw channel pointers, for handing to DSP blocks.
    pub fn raw_channel_ptrs(&mut self) -> &[NonNull<T>] {
        &self.channels
    }

    pub fn sample(&self, ch: usize, i: usize) -> T {
        self.channel(ch)[i]
    }

    pub fn set_sample(&mut self, ch: usize, i: usize, v: T) {
        self.channel_mut(ch)[i] = v;
    }

    pub fn add_sample(&mut self, ch: usize, i: usize, v: T) {
        self.channel_mut(ch)[i] += v;
    }

    pub fn clear(&mut self) {
        for c in self.channels_mut() {
            c.fill(T::ZERO);
        }
    }

    pub fn clear_region(&mut self, ch: usize, start: usize, len: usize) {
        self.channel_mut(ch)[start..start + len].fill(T::ZERO);
    }

    pub fn apply_gain(&mut self, gain: T) {
        if gain == T::ONE {
            return;
        }
        for c in self.channels_mut() {
            if gain == T::ZERO {
                c.fill(T::ZERO);
            } else {
                for s in c {
                    *s *= gain;
                }
            }
        }
    }

    pub fn apply_gain_region(&mut self, ch: usize, start: usize, len: usize, gain: T) {
        for s in &mut self.channel_mut(ch)[start..start + len] {
            *s *= gain;
        }
    }

    /// Ramps the gain linearly from `start_gain` to `end_gain` across the region.
    pub fn apply_gain_ramp(&mut self, ch: usize, start: usize, len: usize, start_gain: T, end_gain: T) {
        if start_gain == end_gain {
            self.apply_gain_region(ch, start, len, start_gain);
            return;
        }
        let inc = (end_gain - start_gain) / T::from_usize(len.max(1));
        let mut g = start_gain;
        for s in &mut self.channel_mut(ch)[start..start + len] {
            *s *= g;
            g += inc;
        }
    }

    pub fn apply_gain_ramp_all(&mut self, start: usize, len: usize, start_gain: T, end_gain: T) {
        for ch in 0..self.num_channels() {
            self.apply_gain_ramp(ch, start, len, start_gain, end_gain);
        }
    }

    /// dest[ch][dest_start..] += source[src_ch][src_start..] * gain
    pub fn add_from(&mut self, dest_ch: usize, dest_start: usize, source: &AudioBuffer<T>, src_ch: usize, src_start: usize, len: usize, gain: T) {
        let src = &source.channel(src_ch)[src_start..src_start + len];
        let dst = &mut self.channel_mut(dest_ch)[dest_start..dest_start + len];
        for (d, s) in dst.iter_mut().zip(src) {
            *d += *s * gain;
        }
    }

    pub fn add_from_slice(&mut self, dest_ch: usize, dest_start: usize, src: &[T], gain: T) {
        let dst = &mut self.channel_mut(dest_ch)[dest_start..dest_start + src.len()];
        for (d, s) in dst.iter_mut().zip(src) {
            *d += *s * gain;
        }
    }

    pub fn copy_from(&mut self, dest_ch: usize, dest_start: usize, source: &AudioBuffer<T>, src_ch: usize, src_start: usize, len: usize) {
        let src = &source.channel(src_ch)[src_start..src_start + len];
        self.channel_mut(dest_ch)[dest_start..dest_start + len].copy_from_slice(src);
    }

    pub fn copy_from_slice(&mut self, dest_ch: usize, dest_start: usize, src: &[T]) {
        self.channel_mut(dest_ch)[dest_start..dest_start + src.len()].copy_from_slice(src);
    }

    /// Copies one channel into another within this buffer.
    pub fn copy_channel(&mut self, dest_ch: usize, src_ch: usize) {
        if dest_ch == src_ch {
            return;
        }
        let (d, s) = self.channel_pair_mut(dest_ch, src_ch);
        d.copy_from_slice(s);
    }

    /// Resizes to match `other` and copies its samples.
    pub fn make_copy_of(&mut self, other: &AudioBuffer<T>) {
        self.set_size(other.num_channels(), other.num_samples(), false, false);
        for ch in 0..other.num_channels() {
            self.channel_mut(ch).copy_from_slice(other.channel(ch));
        }
    }

    /// Peak absolute value in a region of one channel.
    pub fn magnitude(&self, ch: usize, start: usize, len: usize) -> T {
        self.channel(ch)[start..start + len].iter().fold(T::ZERO, |m, s| m.max(s.abs()))
    }

    /// Peak absolute value across all channels.
    pub fn magnitude_all(&self, start: usize, len: usize) -> T {
        (0..self.num_channels()).fold(T::ZERO, |m, ch| m.max(self.magnitude(ch, start, len)))
    }

    pub fn rms_level(&self, ch: usize, start: usize, len: usize) -> T {
        if len == 0 {
            return T::ZERO;
        }
        let sum = self.channel(ch)[start..start + len].iter().fold(0.0f64, |a, s| a + (s.to_f64() * s.to_f64()));
        T::from_f64((sum / len as f64).sqrt())
    }

    pub fn find_min_max(&self, ch: usize, start: usize, len: usize) -> (T, T) {
        let slice = &self.channel(ch)[start..start + len];
        if slice.is_empty() {
            return (T::ZERO, T::ZERO);
        }
        slice.iter().fold((slice[0], slice[0]), |(lo, hi), &s| (lo.min(s), hi.max(s)))
    }

    pub fn reverse(&mut self, ch: usize, start: usize, len: usize) {
        self.channel_mut(ch)[start..start + len].reverse();
    }

    /// True if any sample is NaN or infinite.
    pub fn has_non_finite(&self) -> bool {
        (0..self.num_channels()).any(|ch| self.channel(ch).iter().any(|s| !s.is_finite()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owned_buffer_ops() {
        let mut b = AudioBuffer::<f32>::new(2, 4);
        b.channel_mut(0).copy_from_slice(&[1.0, -2.0, 0.5, 0.0]);
        b.copy_channel(1, 0);
        b.apply_gain(0.5);
        assert_eq!(b.channel(1), &[0.5, -1.0, 0.25, 0.0]);
        assert_eq!(b.magnitude(0, 0, 4), 1.0);
        assert_eq!(b.find_min_max(0, 0, 4), (-1.0, 0.5));
        b.apply_gain_ramp(0, 0, 4, 0.0, 1.0);
        assert_eq!(b.channel(0), &[0.0, -0.25, 0.125, 0.0]);
        b.clear();
        assert_eq!(b.magnitude_all(0, 4), 0.0);
    }

    #[test]
    fn referencing_buffer_writes_through() {
        let mut l = vec![1.0f32; 8];
        let mut r = vec![2.0f32; 8];
        {
            let mut b = unsafe { AudioBuffer::from_raw(&[l.as_mut_ptr(), r.as_mut_ptr()], 8) };
            assert!(!b.owns_data());
            b.apply_gain(3.0);
        }
        assert_eq!(l[0], 3.0);
        assert_eq!(r[7], 6.0);
    }

    #[test]
    fn resize_keeps_existing() {
        let mut b = AudioBuffer::<f64>::new(1, 3);
        b.channel_mut(0).copy_from_slice(&[1.0, 2.0, 3.0]);
        b.set_size(2, 5, true, true);
        assert_eq!(b.channel(0), &[1.0, 2.0, 3.0, 0.0, 0.0]);
        assert_eq!(b.channel(1), &[0.0; 5]);
        let c = b.clone();
        assert_eq!(c.channel(0)[2], 3.0);
    }
}
