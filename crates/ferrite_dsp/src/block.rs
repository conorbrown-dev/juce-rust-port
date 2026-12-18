//! `AudioBlock`, from `juce_AudioBlock.h`.
//!
//! A view onto some channels and a range of samples in memory owned by
//! something else, usually an [`AudioBuffer`]. Making one, or a sub-block of
//! one, never allocates, so DSP code can carve up the host's buffer on the
//! audio thread.

use ferrite_audio_basics::AudioBuffer;
use ferrite_core::{Float, SmoothedValue, SmoothingType};
use std::marker::PhantomData;
use std::ptr::NonNull;

pub struct AudioBlock<'a, T: Float> {
    channels: &'a [NonNull<T>],
    start: usize,
    len: usize,
    _marker: PhantomData<&'a mut T>,
}

impl<'a, T: Float> AudioBlock<'a, T> {
    /// A block covering every channel and sample of `buffer`. The buffer stays
    /// mutably borrowed for as long as the block lives.
    pub fn from_buffer(buffer: &'a mut AudioBuffer<T>) -> Self {
        let len = buffer.num_samples();
        Self { channels: buffer.raw_channel_ptrs(), start: 0, len, _marker: PhantomData }
    }

    /// A block covering `len` samples of `buffer`, starting at `start`.
    pub fn from_buffer_range(buffer: &'a mut AudioBuffer<T>, start: usize, len: usize) -> Self {
        assert!(start + len <= buffer.num_samples(), "range past the end of the buffer");
        Self { channels: buffer.raw_channel_ptrs(), start, len, _marker: PhantomData }
    }

    /// Builds a block from raw channel pointers.
    ///
    /// # Safety
    /// Each pointer must be valid for `start + len` samples, the channels must
    /// not overlap, and nothing else may touch them while the block lives.
    pub unsafe fn from_raw(channels: &'a [NonNull<T>], start: usize, len: usize) -> Self {
        Self { channels, start, len, _marker: PhantomData }
    }

    pub fn num_channels(&self) -> usize {
        self.channels.len()
    }

    pub fn num_samples(&self) -> usize {
        self.len
    }

    pub fn channel(&self, ch: usize) -> &[T] {
        // SAFETY: the constructor's contract covers start..start+len.
        unsafe { std::slice::from_raw_parts(self.channels[ch].as_ptr().add(self.start), self.len) }
    }

    pub fn channel_mut(&mut self, ch: usize) -> &mut [T] {
        // SAFETY: as above, and &mut self makes the access exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.channels[ch].as_ptr().add(self.start), self.len) }
    }

    /// Two different channels at once, for stereo processing.
    pub fn channel_pair_mut(&mut self, a: usize, b: usize) -> (&mut [T], &mut [T]) {
        assert_ne!(a, b);
        // SAFETY: distinct channels never overlap.
        unsafe {
            (
                std::slice::from_raw_parts_mut(self.channels[a].as_ptr().add(self.start), self.len),
                std::slice::from_raw_parts_mut(self.channels[b].as_ptr().add(self.start), self.len),
            )
        }
    }

    pub fn sample(&self, ch: usize, i: usize) -> T {
        self.channel(ch)[i]
    }

    pub fn set_sample(&mut self, ch: usize, i: usize, v: T) {
        self.channel_mut(ch)[i] = v;
    }

    /// A shorter view into this block. Reborrows, so the parent can't be used
    /// until the sub-block is dropped.
    pub fn sub_block(&mut self, start: usize, len: usize) -> AudioBlock<'_, T> {
        assert!(start + len <= self.len, "sub-block past the end of the block");
        AudioBlock { channels: self.channels, start: self.start + start, len, _marker: PhantomData }
    }

    /// A view of `num` channels starting at `first`.
    pub fn subset_channels(&mut self, first: usize, num: usize) -> AudioBlock<'_, T> {
        AudioBlock { channels: &self.channels[first..first + num], start: self.start, len: self.len, _marker: PhantomData }
    }

    pub fn clear(&mut self) {
        for ch in 0..self.num_channels() {
            self.channel_mut(ch).fill(T::ZERO);
        }
    }

    pub fn fill(&mut self, v: T) {
        for ch in 0..self.num_channels() {
            self.channel_mut(ch).fill(v);
        }
    }

    pub fn multiply_by(&mut self, gain: T) {
        for ch in 0..self.num_channels() {
            for s in self.channel_mut(ch) {
                *s *= gain;
            }
        }
    }

    /// Multiplies by a smoothed gain, taking one step per sample frame so all
    /// channels get the same ramp (JUCE's `multiplyBy (SmoothedValue&)`).
    pub fn multiply_by_smoothed<S: SmoothingType>(&mut self, gain: &mut SmoothedValue<T, S>) {
        if !gain.is_smoothing() {
            self.multiply_by(gain.target_value());
            return;
        }
        for i in 0..self.len {
            let g = gain.next_value();
            for ch in 0..self.num_channels() {
                self.channel_mut(ch)[i] *= g;
            }
        }
    }

    /// Copies from `src`, over the channels and samples both blocks share.
    pub fn copy_from(&mut self, src: &AudioBlock<'_, T>) {
        let chans = self.num_channels().min(src.num_channels());
        let n = self.len.min(src.len);
        for ch in 0..chans {
            self.channel_mut(ch)[..n].copy_from_slice(&src.channel(ch)[..n]);
        }
    }

    /// Adds `src` sample by sample, over the channels and samples both share.
    pub fn add_from(&mut self, src: &AudioBlock<'_, T>) {
        let chans = self.num_channels().min(src.num_channels());
        let n = self.len.min(src.len);
        for ch in 0..chans {
            for (d, s) in self.channel_mut(ch)[..n].iter_mut().zip(&src.channel(ch)[..n]) {
                *d += *s;
            }
        }
    }

    /// Copies from a buffer's channels, starting at sample 0 of the buffer.
    pub fn copy_from_buffer(&mut self, src: &AudioBuffer<T>) {
        let chans = self.num_channels().min(src.num_channels());
        let n = self.len.min(src.num_samples());
        for ch in 0..chans {
            self.channel_mut(ch)[..n].copy_from_slice(&src.channel(ch)[..n]);
        }
    }

    /// Copies this block into a buffer, starting at sample 0 of the buffer.
    pub fn copy_to_buffer(&self, dst: &mut AudioBuffer<T>) {
        let chans = self.num_channels().min(dst.num_channels());
        let n = self.len.min(dst.num_samples());
        for ch in 0..chans {
            dst.channel_mut(ch)[..n].copy_from_slice(&self.channel(ch)[..n]);
        }
    }

    /// Largest absolute sample across all channels.
    pub fn find_max_abs(&self) -> T {
        let mut m = T::ZERO;
        for ch in 0..self.num_channels() {
            for &s in self.channel(ch) {
                m = m.max(s.abs());
            }
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sub_blocks_see_the_right_samples() {
        let mut buf = AudioBuffer::<f32>::new(2, 8);
        for i in 0..8 {
            buf.set_sample(0, i, i as f32);
            buf.set_sample(1, i, -(i as f32));
        }
        let mut block = AudioBlock::from_buffer(&mut buf);
        {
            let mut sub = block.sub_block(2, 3);
            assert_eq!(sub.channel(0), &[2.0, 3.0, 4.0]);
            sub.multiply_by(2.0);
        }
        assert_eq!(block.channel(0)[2..5], [4.0, 6.0, 8.0]);
        assert_eq!(block.channel(1)[4], -8.0);
        let mut one = block.subset_channels(1, 1);
        assert_eq!(one.num_channels(), 1);
        one.clear();
        assert_eq!(buf.channel(1), &[0.0; 8]);
    }
}
