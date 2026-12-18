//! `AudioChannelSet`, cut down from `juce_AudioChannelSet.h` to the layouts a
//! VST3 effect needs.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChannelType {
    Left,
    Right,
    Centre,
    LFE,
    LeftSurround,
    RightSurround,
    Discrete(u32),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct AudioChannelSet {
    channels: Vec<ChannelType>,
}

impl AudioChannelSet {
    pub fn disabled() -> Self {
        Self { channels: Vec::new() }
    }

    pub fn mono() -> Self {
        Self { channels: vec![ChannelType::Centre] }
    }

    pub fn stereo() -> Self {
        Self {
            channels: vec![ChannelType::Left, ChannelType::Right],
        }
    }

    pub fn discrete_channels(n: usize) -> Self {
        Self {
            channels: (0..n as u32).map(ChannelType::Discrete).collect(),
        }
    }

    /// The usual set for a channel count: mono, stereo, else discrete.
    pub fn canonical_for(n: usize) -> Self {
        match n {
            0 => Self::disabled(),
            1 => Self::mono(),
            2 => Self::stereo(),
            n => Self::discrete_channels(n),
        }
    }

    pub fn size(&self) -> usize {
        self.channels.len()
    }

    pub fn is_disabled(&self) -> bool {
        self.channels.is_empty()
    }

    pub fn channel_types(&self) -> &[ChannelType] {
        &self.channels
    }

    pub fn description(&self) -> String {
        match self.size() {
            0 => "Disabled".into(),
            1 => "Mono".into(),
            2 if *self == Self::stereo() => "Stereo".into(),
            n => format!("Discrete #{n}"),
        }
    }
}
