//! `AudioProcessorValueTreeState` (APVTS), ported from
//! `juce_AudioProcessorValueTreeState`.
//!
//! It owns the plugin's parameters and a free-form `ValueTree` for anything
//! else that belongs in the saved session (like the path of a loaded IR).
//! `copy_state` / `replace_state` produce and accept the same XML shape JUCE
//! writes: a root element whose children are `<PARAM id=".." value=".."/>`.

use crate::parameters::Parameter;
use ferrite_core::{ValueTree, Var};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Builds up the list of parameters, like `ParameterLayout`.
#[derive(Default)]
pub struct ParameterLayout {
    params: Vec<Parameter>,
}

impl ParameterLayout {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, p: Parameter) -> &mut Self {
        self.params.push(p);
        self
    }

    pub fn with(mut self, p: Parameter) -> Self {
        self.params.push(p);
        self
    }
}

pub struct AudioProcessorValueTreeState {
    state_type: String,
    params: Vec<Arc<Parameter>>,
    by_id: HashMap<String, usize>,
    extra: Mutex<ValueTree>,
}

pub const PARAM_TAG: &str = "PARAM";

impl AudioProcessorValueTreeState {
    /// `state_type` becomes the root tag of the saved state.
    pub fn new(state_type: &str, layout: ParameterLayout) -> Arc<Self> {
        let mut by_id = HashMap::new();
        let mut params = Vec::with_capacity(layout.params.len());
        for p in layout.params {
            let prev = by_id.insert(p.id().to_string(), params.len());
            assert!(prev.is_none(), "duplicate parameter id {:?}", p.id());
            params.push(Arc::new(p));
        }
        Arc::new(Self {
            state_type: state_type.into(),
            params,
            by_id,
            extra: Mutex::new(ValueTree::new(state_type)),
        })
    }

    pub fn state_type(&self) -> &str {
        &self.state_type
    }

    pub fn parameters(&self) -> &[Arc<Parameter>] {
        &self.params
    }

    pub fn get_parameter(&self, id: &str) -> Option<&Arc<Parameter>> {
        self.by_id.get(id).map(|&i| &self.params[i])
    }

    /// The shared handle to a parameter's value, for reading on the audio
    /// thread (JUCE's `getRawParameterValue`). Call `.get()` on it.
    pub fn get_raw_parameter_value(&self, id: &str) -> Arc<Parameter> {
        self.get_parameter(id)
            .unwrap_or_else(|| panic!("no parameter with id {id:?}"))
            .clone()
    }

    /// Edits the non-parameter part of the state (JUCE's `state` member).
    pub fn with_state<R>(&self, f: impl FnOnce(&mut ValueTree) -> R) -> R {
        let mut s = self.extra.lock().unwrap();
        f(&mut s)
    }

    /// A snapshot of everything that should be saved.
    pub fn copy_state(&self) -> ValueTree {
        let mut tree = self.extra.lock().unwrap().clone();
        // Drop stale PARAM children, then write current values.
        let mut i = 0;
        while i < tree.num_children() {
            if tree.child(i).is_some_and(|c| c.has_type(PARAM_TAG)) {
                tree.remove_child(i);
            } else {
                i += 1;
            }
        }
        for p in &self.params {
            let mut c = ValueTree::new(PARAM_TAG);
            c.set_property("id", p.id()).set_property("value", Var::Double(p.get() as f64));
            tree.append_child(c);
        }
        tree
    }

    /// Restores from a saved tree. Parameters missing from it go back to
    /// their defaults, as JUCE does. Returns false if the root tag doesn't
    /// match this plugin's state type.
    pub fn replace_state(&self, tree: &ValueTree) -> bool {
        if !tree.has_type(&self.state_type) {
            return false;
        }
        for p in &self.params {
            let v = tree
                .child_with_property("id", &Var::String(p.id().to_string()))
                .filter(|c| c.has_type(PARAM_TAG))
                .and_then(|c| c.property("value"))
                .and_then(|v| v.as_f32())
                .unwrap_or_else(|| p.default_value());
            p.set(v);
        }
        let mut extra = tree.clone();
        let mut i = 0;
        while i < extra.num_children() {
            if extra.child(i).is_some_and(|c| c.has_type(PARAM_TAG)) {
                extra.remove_child(i);
            } else {
                i += 1;
            }
        }
        *self.extra.lock().unwrap() = extra;
        true
    }

    /// The whole state as JUCE-compatible binary (`copyXmlToBinary`).
    pub fn to_binary(&self) -> Vec<u8> {
        self.copy_state().create_xml().to_binary()
    }

    /// Restores from binary written by [`to_binary`](Self::to_binary) or by
    /// a JUCE plugin with the same state type.
    pub fn from_binary(&self, data: &[u8]) -> bool {
        match ferrite_core::XmlElement::from_binary(data) {
            Some(xml) => self.replace_state(&ValueTree::from_xml(&xml)),
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parameters::*;
    use ferrite_core::NormalisableRange;

    fn make() -> Arc<AudioProcessorValueTreeState> {
        AudioProcessorValueTreeState::new(
            "Parameters",
            ParameterLayout::new()
                .with(AudioParameterFloat::new(("inGain", 1), "Input Gain", NormalisableRange::new(-24.0, 24.0), 0.0))
                .with(AudioParameterChoice::new(("os", 1), "Oversampling", &["1x", "2x", "4x"], 2)),
        )
    }

    #[test]
    fn save_and_restore() {
        let a = make();
        a.get_raw_parameter_value("inGain").set(-7.5);
        a.get_parameter("os").unwrap().set(1.0);
        a.with_state(|s| {
            s.set_property("irPath", "/irs/v30.wav");
        });
        let bin = a.to_binary();

        let b = make();
        assert!(b.from_binary(&bin));
        assert_eq!(b.get_raw_parameter_value("inGain").get(), -7.5);
        assert_eq!(b.get_parameter("os").unwrap().get_index(), 1);
        assert_eq!(b.with_state(|s| s.property("irPath").unwrap().as_string()), "/irs/v30.wav");
        // Saving again doesn't duplicate PARAM children.
        assert_eq!(b.copy_state().children().filter(|c| c.has_type(PARAM_TAG)).count(), 2);
    }

    #[test]
    fn missing_params_reset_to_default_and_wrong_type_is_rejected() {
        let a = make();
        a.get_raw_parameter_value("inGain").set(10.0);
        let empty = ValueTree::new("Parameters");
        assert!(a.replace_state(&empty));
        assert_eq!(a.get_raw_parameter_value("inGain").get(), 0.0);
        assert!(!a.replace_state(&ValueTree::new("Other")));
    }

    #[test]
    fn reads_juce_written_xml() {
        // Shape written by JUCE's APVTS::copyState + createXml.
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>

<Parameters>
  <PARAM id="inGain" value="3.0"/>
  <PARAM id="os" value="0.0"/>
</Parameters>
"#;
        let el = ferrite_core::XmlElement::parse(xml).unwrap();
        let a = make();
        assert!(a.from_binary(&el.to_binary()));
        assert_eq!(a.get_raw_parameter_value("inGain").get(), 3.0);
        assert_eq!(a.get_parameter("os").unwrap().get_index(), 0);
    }
}
