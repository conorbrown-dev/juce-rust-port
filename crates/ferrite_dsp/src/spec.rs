//! `ProcessSpec`, from `juce_ProcessContext.h`.

/// What a processor needs to know before it runs: the sample rate, the
/// largest block it will be given and how many channels it will see.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProcessSpec {
    pub sample_rate: f64,
    pub maximum_block_size: usize,
    pub num_channels: usize,
}

impl ProcessSpec {
    pub fn new(sample_rate: f64, maximum_block_size: usize, num_channels: usize) -> Self {
        Self { sample_rate, maximum_block_size, num_channels }
    }
}
