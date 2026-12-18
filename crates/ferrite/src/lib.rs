//! Ferrite: the parts of JUCE an amp sim needs, ported to Rust, with a VST3
//! wrapper. Module names follow JUCE's so ports read the same.
//!
//! ```ignore
//! use ferrite::prelude::*;
//! ```

pub use ferrite_audio_basics as audio_basics;
pub use ferrite_audio_processors as audio_processors;
pub use ferrite_core as core;
pub use ferrite_dsp as dsp;
pub use ferrite_vst3 as vst3;
pub use ferrite_vst3::export_vst3;

pub mod prelude {
    pub use ferrite_audio_basics::{AudioBuffer, AudioChannelSet, MidiBuffer, MidiMessage, PositionInfo};
    pub use ferrite_audio_processors::{
        AudioParameterBool, AudioParameterChoice, AudioParameterFloat, AudioParameterInt, AudioProcessor, AudioProcessorValueTreeState,
        BusesLayout, BusesProperties, Parameter, ParameterAttributes, ParameterId, ParameterLayout, PluginInfo, ProcessContext,
    };
    pub use ferrite_core::{
        jlimit, jmap, Decibels, Float, Linear, Multiplicative, NormalisableRange, ScopedNoDenormals, SmoothedValue, ValueTree, Var,
    };
    pub use ferrite_dsp::{AudioBlock, ProcessSpec};
}
