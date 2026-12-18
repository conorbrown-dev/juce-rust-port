//! Core building blocks ported from JUCE's `juce_core` and the utility parts of
//! `juce_audio_basics`: maths helpers, decibel conversion, normalisable ranges,
//! smoothed values, denormal protection, and a small `ValueTree` with XML
//! serialisation for plugin state.

pub mod decibels;
pub mod denormals;
pub mod float;
pub mod maths;
pub mod range;
pub mod smoothed;
pub mod value_tree;
pub mod xml;

pub use decibels::Decibels;
pub use denormals::ScopedNoDenormals;
pub use float::Float;
pub use maths::*;
pub use range::NormalisableRange;
pub use smoothed::{Linear, Multiplicative, SmoothedValue, SmoothingType};
pub use value_tree::{Identifier, ValueTree, Var};
pub use xml::XmlElement;
