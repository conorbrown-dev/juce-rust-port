//! Bus descriptions, ported from `AudioProcessor::BusesProperties` and
//! `AudioProcessor::BusesLayout`. Only the main input and output bus are used
//! by the VST3 wrapper for now (no sidechain yet).

use ferrite_audio_basics::AudioChannelSet;

#[derive(Clone, Debug)]
pub struct BusProperties {
    pub name: String,
    pub default_layout: AudioChannelSet,
    pub is_activated_by_default: bool,
}

#[derive(Clone, Debug, Default)]
pub struct BusesProperties {
    pub inputs: Vec<BusProperties>,
    pub outputs: Vec<BusProperties>,
}

impl BusesProperties {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_input(mut self, name: &str, layout: AudioChannelSet, active: bool) -> Self {
        self.inputs.push(BusProperties {
            name: name.into(),
            default_layout: layout,
            is_activated_by_default: active,
        });
        self
    }

    pub fn with_output(mut self, name: &str, layout: AudioChannelSet, active: bool) -> Self {
        self.outputs.push(BusProperties {
            name: name.into(),
            default_layout: layout,
            is_activated_by_default: active,
        });
        self
    }

    pub fn default_layout(&self) -> BusesLayout {
        BusesLayout {
            inputs: self.inputs.iter().map(|b| b.default_layout.clone()).collect(),
            outputs: self.outputs.iter().map(|b| b.default_layout.clone()).collect(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct BusesLayout {
    pub inputs: Vec<AudioChannelSet>,
    pub outputs: Vec<AudioChannelSet>,
}

impl BusesLayout {
    pub fn main_input(&self) -> AudioChannelSet {
        self.inputs.first().cloned().unwrap_or_default()
    }

    pub fn main_output(&self) -> AudioChannelSet {
        self.outputs.first().cloned().unwrap_or_default()
    }

    pub fn main_input_channels(&self) -> usize {
        self.main_input().size()
    }

    pub fn main_output_channels(&self) -> usize {
        self.main_output().size()
    }
}
