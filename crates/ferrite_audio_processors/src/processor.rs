//! The `AudioProcessor` trait, ported from `juce::AudioProcessor`.
//!
//! A plugin implements this trait; a format wrapper (only VST3 here) turns
//! host calls into calls on it. The shape follows JUCE so code ports across
//! almost line for line:
//!
//! | JUCE                              | Ferrite                                  |
//! |-----------------------------------|------------------------------------------|
//! | constructor with `BusesProperties`| `PluginInfo` + `buses_properties()`      |
//! | `prepareToPlay`                   | `prepare_to_play`                        |
//! | `processBlock`                    | `process_block` (plus a `ProcessContext`)|
//! | `getPlayHead()->getPosition()`    | `ctx.position`                           |
//! | `getStateInformation`             | `get_state_information`                  |
//! | `setLatencySamples`               | return it from `latency_samples`         |

use crate::buses::{BusesLayout, BusesProperties};
use crate::value_tree_state::AudioProcessorValueTreeState;
use ferrite_audio_basics::{AudioBuffer, MidiBuffer, PositionInfo};
use std::sync::Arc;

/// Static facts about the plugin, used for the VST3 factory and bundle.
pub trait PluginInfo {
    /// Shown in the host's plugin list.
    const NAME: &'static str;
    const VENDOR: &'static str;
    const URL: &'static str = "";
    const EMAIL: &'static str = "";
    /// "1.2.3"
    const VERSION: &'static str;
    /// A unique 16-byte class ID. Generate once and never change it, or
    /// hosts will treat the plugin as a different one.
    const CLASS_ID: [u8; 16];
    /// VST3 subcategories, e.g. "Fx|Distortion" or "Fx|Dynamics".
    const SUBCATEGORIES: &'static str = "Fx";
}

/// Per-block information that JUCE exposes through the play head and getters.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProcessContext {
    pub sample_rate: f64,
    pub position: PositionInfo,
    /// True when the host is rendering offline (bounce/export).
    pub is_non_realtime: bool,
}

pub trait AudioProcessor: Send + 'static {
    /// Builds a new instance (JUCE's `createPluginFilter`).
    fn create() -> Self
    where
        Self: Sized;

    /// The buses the plugin offers by default.
    fn buses_properties() -> BusesProperties
    where
        Self: Sized;

    /// Whether a layout the host proposes is acceptable. The default accepts
    /// matching main input and output, and mono in to stereo out.
    fn is_buses_layout_supported(&self, layout: &BusesLayout) -> bool {
        let i = layout.main_input_channels();
        let o = layout.main_output_channels();
        o > 0 && o <= 2 && (i == o || (i == 1 && o == 2))
    }

    /// The parameters and saved state. Most plugins keep an
    /// `Arc<AudioProcessorValueTreeState>` field and return it here.
    fn value_tree_state(&self) -> &Arc<AudioProcessorValueTreeState>;

    /// Called before playback starts, off the audio thread. Allocate here.
    fn prepare_to_play(&mut self, sample_rate: f64, maximum_block_size: usize, layout: &BusesLayout);

    /// Called when playback stops. Free large buffers here if you like.
    fn release_resources(&mut self) {}

    /// Processes one block in place. `buffer` holds max(inputs, outputs)
    /// channels: input samples come in on the first input-count channels,
    /// and whatever is left in the output-count channels goes to the host.
    /// Runs on the audio thread: don't allocate, lock or block.
    fn process_block(&mut self, buffer: &mut AudioBuffer<f32>, midi: &mut MidiBuffer, ctx: &ProcessContext);

    /// Called instead of `process_block` while the host bypasses the plugin.
    /// The default passes the input through (padding output channels by
    /// copying the last input channel, so mono-in stereo-out stays audible).
    fn process_block_bypassed(&mut self, buffer: &mut AudioBuffer<f32>, _midi: &mut MidiBuffer, layout: &BusesLayout) {
        let ins = layout.main_input_channels();
        let outs = layout.main_output_channels().min(buffer.num_channels());
        if ins == 0 {
            buffer.clear();
            return;
        }
        for ch in ins..outs {
            buffer.copy_channel(ch, ins - 1);
        }
    }

    /// Latency the plugin adds, in samples. Read by the host after activation.
    fn latency_samples(&self) -> u32 {
        0
    }

    /// How long the plugin keeps making sound after input stops.
    fn tail_length_seconds(&self) -> f64 {
        0.0
    }

    /// Saves everything needed to restore the session. The default saves the
    /// value tree state in JUCE's binary XML format.
    fn get_state_information(&mut self) -> Vec<u8> {
        self.value_tree_state().to_binary()
    }

    /// Restores state saved by `get_state_information`.
    fn set_state_information(&mut self, data: &[u8]) {
        if self.value_tree_state().from_binary(data) {
            self.state_restored();
        }
    }

    /// Hook called after state has been restored, for reloading things the
    /// state refers to (like an IR file). Runs off the audio thread.
    fn state_restored(&mut self) {}
}
