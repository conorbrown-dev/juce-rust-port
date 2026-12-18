//! Parameters, ported from `AudioParameterFloat`, `AudioParameterInt`,
//! `AudioParameterBool` and `AudioParameterChoice`.
//!
//! Each parameter stores its real ("denormalised") value in an atomic, so the
//! audio thread can read it without locks while the host or UI changes it.
//! Hosts talk in normalised 0..1 values; the range converts between the two.

use ferrite_core::NormalisableRange;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

/// An `f32` that can be shared between threads, like `std::atomic<float>`.
#[derive(Debug, Default)]
pub struct AtomicF32(AtomicU32);

impl AtomicF32 {
    pub fn new(v: f32) -> Self {
        Self(AtomicU32::new(v.to_bits()))
    }
    #[inline]
    pub fn load(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }
    #[inline]
    pub fn store(&self, v: f32) {
        self.0.store(v.to_bits(), Ordering::Relaxed)
    }
}

/// A parameter's string ID plus a version hint, as in JUCE's `ParameterID`.
/// The version hint tells hosts (AU mostly) which plugin version added it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ParameterId {
    pub id: String,
    pub version_hint: i32,
}

impl ParameterId {
    pub fn new(id: impl Into<String>, version_hint: i32) -> Self {
        Self {
            id: id.into(),
            version_hint,
        }
    }
}

impl From<&str> for ParameterId {
    fn from(id: &str) -> Self {
        Self::new(id, 0)
    }
}

type ToText = Arc<dyn Fn(f32, usize) -> String + Send + Sync>;
type FromText = Arc<dyn Fn(&str) -> Option<f32> + Send + Sync>;

/// Optional extras, like JUCE's `AudioParameterFloatAttributes`.
#[derive(Clone, Default)]
pub struct ParameterAttributes {
    pub label: String,
    pub string_from_value: Option<ToText>,
    pub value_from_string: Option<FromText>,
    pub automatable: bool,
    pub meta: bool,
}

impl ParameterAttributes {
    pub fn new() -> Self {
        Self {
            automatable: true,
            ..Default::default()
        }
    }
    pub fn with_label(mut self, label: &str) -> Self {
        self.label = label.into();
        self
    }
    /// `f(value, max_length)` formats a real value for display.
    pub fn with_string_from_value(mut self, f: impl Fn(f32, usize) -> String + Send + Sync + 'static) -> Self {
        self.string_from_value = Some(Arc::new(f));
        self
    }
    pub fn with_value_from_string(mut self, f: impl Fn(&str) -> Option<f32> + Send + Sync + 'static) -> Self {
        self.value_from_string = Some(Arc::new(f));
        self
    }
    pub fn with_automatable(mut self, a: bool) -> Self {
        self.automatable = a;
        self
    }
    pub fn with_meta(mut self, m: bool) -> Self {
        self.meta = m;
        self
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ParameterKind {
    Float,
    Int,
    Bool,
    Choice(Vec<String>),
}

/// Something that wants to hear when the plugin itself changes a parameter
/// (from its editor), so the host can record automation. The VST3 wrapper
/// implements this with `IComponentHandler`.
pub trait HostNotifier: Send + Sync {
    fn begin_edit(&self, param: &Parameter);
    fn perform_edit(&self, param: &Parameter, normalised: f32);
    fn end_edit(&self, param: &Parameter);
}

pub struct Parameter {
    id: ParameterId,
    name: String,
    kind: ParameterKind,
    range: NormalisableRange,
    default_value: f32,
    value: AtomicF32,
    attributes: ParameterAttributes,
    notifier: Mutex<Option<Arc<dyn HostNotifier>>>,
}

impl std::fmt::Debug for Parameter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Parameter")
            .field("id", &self.id.id)
            .field("name", &self.name)
            .field("kind", &self.kind)
            .field("value", &self.get())
            .finish()
    }
}

impl Parameter {
    fn build(id: ParameterId, name: &str, kind: ParameterKind, range: NormalisableRange, default_value: f32, attributes: ParameterAttributes) -> Self {
        let default_value = range.snap_to_legal_value(default_value);
        Self {
            id,
            name: name.into(),
            kind,
            range,
            default_value,
            value: AtomicF32::new(default_value),
            attributes,
            notifier: Mutex::new(None),
        }
    }

    pub fn param_id(&self) -> &ParameterId {
        &self.id
    }
    pub fn id(&self) -> &str {
        &self.id.id
    }
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn label(&self) -> &str {
        &self.attributes.label
    }
    pub fn kind(&self) -> &ParameterKind {
        &self.kind
    }
    pub fn range(&self) -> &NormalisableRange {
        &self.range
    }
    pub fn is_automatable(&self) -> bool {
        self.attributes.automatable
    }
    pub fn is_meta(&self) -> bool {
        self.attributes.meta
    }
    pub fn is_boolean(&self) -> bool {
        self.kind == ParameterKind::Bool
    }
    pub fn is_discrete(&self) -> bool {
        !matches!(self.kind, ParameterKind::Float)
    }

    /// Number of steps for the host: 0 means continuous; otherwise the
    /// number of distinct values minus one (VST3's `stepCount`).
    pub fn step_count(&self) -> i32 {
        match &self.kind {
            ParameterKind::Float => {
                if self.range.interval > 0.0 {
                    ((self.range.end - self.range.start) / self.range.interval).round() as i32
                } else {
                    0
                }
            }
            ParameterKind::Int => (self.range.end - self.range.start).round() as i32,
            ParameterKind::Bool => 1,
            ParameterKind::Choice(c) => (c.len().max(1) - 1) as i32,
        }
    }

    /// The real value (what the processor uses), e.g. -6.0 for -6 dB.
    #[inline]
    pub fn get(&self) -> f32 {
        self.value.load()
    }

    pub fn get_bool(&self) -> bool {
        self.get() >= 0.5
    }

    pub fn get_index(&self) -> usize {
        self.get().round().max(0.0) as usize
    }

    pub fn default_value(&self) -> f32 {
        self.default_value
    }

    pub fn default_normalised(&self) -> f32 {
        self.convert_to_0_to_1(self.default_value)
    }

    /// The host-facing value, 0..1.
    pub fn normalised(&self) -> f32 {
        self.convert_to_0_to_1(self.get())
    }

    /// Sets the value from a host-facing 0..1 value (JUCE's `setValue`).
    pub fn set_normalised(&self, v: f32) {
        self.value.store(self.convert_from_0_to_1(v));
    }

    /// Sets the real value directly, snapping it into range.
    pub fn set(&self, v: f32) {
        self.value.store(self.range.snap_to_legal_value(v));
    }

    pub fn convert_to_0_to_1(&self, v: f32) -> f32 {
        self.range.convert_to_0_to_1(self.range.snap_to_legal_value(v))
    }

    pub fn convert_from_0_to_1(&self, v: f32) -> f32 {
        self.range.snap_to_legal_value(self.range.convert_from_0_to_1(v))
    }

    /// Display text for a normalised value.
    pub fn text_for_normalised(&self, normalised: f32, max_len: usize) -> String {
        let v = self.convert_from_0_to_1(normalised);
        self.text_for_value(v, max_len)
    }

    pub fn text_for_value(&self, v: f32, max_len: usize) -> String {
        if let Some(f) = &self.attributes.string_from_value {
            return f(v, max_len);
        }
        let s = match &self.kind {
            ParameterKind::Float => {
                let decimals = if self.range.interval >= 1.0 { 0 } else { 2 };
                format!("{v:.decimals$}")
            }
            ParameterKind::Int => format!("{}", v.round() as i64),
            ParameterKind::Bool => (if v >= 0.5 { "On" } else { "Off" }).to_string(),
            ParameterKind::Choice(c) => c.get(v.round().max(0.0) as usize).cloned().unwrap_or_default(),
        };
        if max_len > 0 && s.chars().count() > max_len {
            s.chars().take(max_len).collect()
        } else {
            s
        }
    }

    /// Parses display text back to a normalised value.
    pub fn normalised_for_text(&self, text: &str) -> Option<f32> {
        let v = if let Some(f) = &self.attributes.value_from_string {
            f(text)?
        } else {
            match &self.kind {
                ParameterKind::Float | ParameterKind::Int => {
                    let t = text.trim();
                    let t = t.strip_suffix(self.attributes.label.as_str()).unwrap_or(t).trim();
                    let num: String = t.chars().take_while(|c| c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E')).collect();
                    num.parse::<f32>().ok()?
                }
                ParameterKind::Bool => match text.trim().to_ascii_lowercase().as_str() {
                    "on" | "yes" | "true" | "1" => 1.0,
                    "off" | "no" | "false" | "0" => 0.0,
                    _ => return None,
                },
                ParameterKind::Choice(c) => c.iter().position(|s| s.eq_ignore_ascii_case(text.trim()))? as f32,
            }
        };
        Some(self.convert_to_0_to_1(v))
    }

    pub fn set_host_notifier(&self, n: Option<Arc<dyn HostNotifier>>) {
        *self.notifier.lock().unwrap() = n;
    }

    /// Call before a series of `set_value_notifying_host` calls (a mouse drag).
    pub fn begin_change_gesture(&self) {
        let n = self.notifier.lock().unwrap().clone();
        if let Some(n) = n {
            n.begin_edit(self);
        }
    }

    /// Sets a normalised value and tells the host, so it records automation.
    pub fn set_value_notifying_host(&self, normalised: f32) {
        self.set_normalised(normalised);
        let n = self.notifier.lock().unwrap().clone();
        if let Some(n) = n {
            n.perform_edit(self, self.normalised());
        }
    }

    pub fn end_change_gesture(&self) {
        let n = self.notifier.lock().unwrap().clone();
        if let Some(n) = n {
            n.end_edit(self);
        }
    }
}

/// Constructors named like the JUCE classes, so ports read the same.
pub struct AudioParameterFloat;
pub struct AudioParameterInt;
pub struct AudioParameterBool;
pub struct AudioParameterChoice;

impl AudioParameterFloat {
    pub fn new(id: impl Into<ParameterId>, name: &str, range: NormalisableRange, default: f32) -> Parameter {
        Self::with_attributes(id, name, range, default, ParameterAttributes::new())
    }

    pub fn with_attributes(id: impl Into<ParameterId>, name: &str, range: NormalisableRange, default: f32, attributes: ParameterAttributes) -> Parameter {
        Parameter::build(id.into(), name, ParameterKind::Float, range, default, attributes)
    }
}

impl AudioParameterInt {
    pub fn new(id: impl Into<ParameterId>, name: &str, min: i32, max: i32, default: i32) -> Parameter {
        Self::with_attributes(id, name, min, max, default, ParameterAttributes::new())
    }

    pub fn with_attributes(id: impl Into<ParameterId>, name: &str, min: i32, max: i32, default: i32, attributes: ParameterAttributes) -> Parameter {
        let range = NormalisableRange::with_interval(min as f32, max as f32, 1.0);
        Parameter::build(id.into(), name, ParameterKind::Int, range, default as f32, attributes)
    }
}

impl AudioParameterBool {
    pub fn new(id: impl Into<ParameterId>, name: &str, default: bool) -> Parameter {
        Self::with_attributes(id, name, default, ParameterAttributes::new())
    }

    pub fn with_attributes(id: impl Into<ParameterId>, name: &str, default: bool, attributes: ParameterAttributes) -> Parameter {
        let range = NormalisableRange::with_interval(0.0, 1.0, 1.0);
        Parameter::build(id.into(), name, ParameterKind::Bool, range, if default { 1.0 } else { 0.0 }, attributes)
    }
}

impl AudioParameterChoice {
    pub fn new(id: impl Into<ParameterId>, name: &str, choices: &[&str], default_index: usize) -> Parameter {
        Self::with_attributes(id, name, choices, default_index, ParameterAttributes::new())
    }

    pub fn with_attributes(id: impl Into<ParameterId>, name: &str, choices: &[&str], default_index: usize, attributes: ParameterAttributes) -> Parameter {
        assert!(!choices.is_empty(), "a choice parameter needs at least one choice");
        let range = NormalisableRange::with_interval(0.0, (choices.len() - 1).max(1) as f32, 1.0);
        let kind = ParameterKind::Choice(choices.iter().map(|s| s.to_string()).collect());
        Parameter::build(id.into(), name, kind, range, default_index as f32, attributes)
    }
}

impl From<(&str, i32)> for ParameterId {
    fn from((id, v): (&str, i32)) -> Self {
        ParameterId::new(id, v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_param_round_trips() {
        let p = AudioParameterFloat::new(("inGain", 1), "Input Gain", NormalisableRange::new(-24.0, 24.0), 0.0);
        assert_eq!(p.normalised(), 0.5);
        p.set_normalised(0.75);
        assert_eq!(p.get(), 12.0);
        assert_eq!(p.text_for_normalised(0.25, 0), "-12.00");
        assert_eq!(p.normalised_for_text("6 dB"), Some(0.625));
        assert_eq!(p.step_count(), 0);
    }

    #[test]
    fn choice_and_bool() {
        let c = AudioParameterChoice::new("os", "Oversampling", &["1x", "2x", "4x"], 2);
        assert_eq!(c.get_index(), 2);
        assert_eq!(c.step_count(), 2);
        c.set_normalised(0.5);
        assert_eq!(c.get_index(), 1);
        assert_eq!(c.text_for_normalised(0.5, 0), "2x");
        assert_eq!(c.normalised_for_text("4x"), Some(1.0));

        let b = AudioParameterBool::new("gate", "Gate", true);
        assert!(b.get_bool());
        assert_eq!(b.step_count(), 1);
        b.set_normalised(0.2);
        assert!(!b.get_bool());
    }

    #[test]
    fn int_param_snaps() {
        let p = AudioParameterInt::new("voices", "Voices", 1, 8, 4);
        p.set_normalised(0.5);
        assert_eq!(p.get(), 5.0);
        assert_eq!(p.step_count(), 7);
    }
}
