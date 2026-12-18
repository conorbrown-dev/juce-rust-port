//! The plugin-facing API: the `AudioProcessor` trait, bus layouts, the
//! parameter types and `AudioProcessorValueTreeState`, ported from
//! `juce_audio_processors`.

pub mod buses;
pub mod parameters;
pub mod processor;
pub mod value_tree_state;

pub use buses::{BusProperties, BusesLayout, BusesProperties};
pub use parameters::{
    AtomicF32, AudioParameterBool, AudioParameterChoice, AudioParameterFloat, AudioParameterInt, HostNotifier, Parameter,
    ParameterAttributes, ParameterId, ParameterKind,
};
pub use processor::{AudioProcessor, PluginInfo, ProcessContext};
pub use value_tree_state::{AudioProcessorValueTreeState, ParameterLayout};

/// JUCE's `String::hashCode`: 31 * hash + code point, on a 32-bit wrapping int.
pub fn juce_string_hash(s: &str) -> u32 {
    s.chars().fold(0u32, |h, c| h.wrapping_mul(31).wrapping_add(c as u32))
}

/// The VST3 parameter ID JUCE derives from a string parameter ID (with the
/// Studio One compatible mask JUCE uses by default). Using the same scheme
/// means a session saved with a JUCE build of a plugin keeps its automation.
pub fn vst3_param_id_for(id: &str) -> u32 {
    juce_string_hash(id) & 0x7fff_ffff
}

#[cfg(test)]
mod tests {
    #[test]
    fn hash_matches_java_style_string_hash() {
        // Same algorithm as Java's String.hashCode for ASCII.
        assert_eq!(super::juce_string_hash("inGain") as i32, "inGain".chars().fold(0i32, |h, c| h.wrapping_mul(31).wrapping_add(c as i32)));
        assert_eq!(super::juce_string_hash(""), 0);
        assert_eq!(super::juce_string_hash("a"), 97);
        assert_eq!(super::juce_string_hash("ab"), 97 * 31 + 98);
    }
}
