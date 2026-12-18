//! `ValueTree` and `var`, cut down from `juce_data_structures`.
//!
//! JUCE's `ValueTree` is a reference-counted shared tree with listeners and
//! undo. Plugins mostly use it as a typed bag of properties that can be saved
//! to XML, so this version is a plain owned tree: cloning copies it. That
//! keeps it safe to hand between threads without locks.

use crate::xml::XmlElement;
use std::fmt;

pub type Identifier = String;

#[derive(Clone, Debug, PartialEq, Default)]
pub enum Var {
    #[default]
    Void,
    Bool(bool),
    Int(i32),
    Int64(i64),
    Double(f64),
    String(String),
}

impl Var {
    pub fn is_void(&self) -> bool {
        matches!(self, Var::Void)
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Var::Void => None,
            Var::Bool(b) => Some(*b as i32 as f64),
            Var::Int(i) => Some(*i as f64),
            Var::Int64(i) => Some(*i as f64),
            Var::Double(d) => Some(*d),
            Var::String(s) => s.trim().parse().ok(),
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        self.as_f64().map(|v| v as f32)
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Var::Int(i) => Some(*i as i64),
            Var::Int64(i) => Some(*i),
            Var::String(s) => s.trim().parse().ok().or_else(|| s.trim().parse::<f64>().ok().map(|f| f as i64)),
            other => other.as_f64().map(|f| f as i64),
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Var::Bool(b) => Some(*b),
            Var::String(s) => match s.trim() {
                "true" | "1" => Some(true),
                "false" | "0" => Some(false),
                _ => None,
            },
            other => other.as_f64().map(|f| f != 0.0),
        }
    }

    pub fn as_string(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for Var {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Var::Void => Ok(()),
            Var::Bool(b) => write!(f, "{}", if *b { 1 } else { 0 }),
            Var::Int(i) => write!(f, "{i}"),
            Var::Int64(i) => write!(f, "{i}"),
            Var::Double(d) => write!(f, "{}", format_double(*d)),
            Var::String(s) => write!(f, "{s}"),
        }
    }
}

/// Formats doubles so they read back exactly (shortest round-trip form).
fn format_double(d: f64) -> String {
    if d.fract() == 0.0 && d.abs() < 1e15 {
        format!("{d:.1}")
    } else {
        format!("{d}")
    }
}

macro_rules! var_from {
    ($t:ty, $v:ident, $e:expr) => {
        impl From<$t> for Var {
            fn from($v: $t) -> Self {
                $e
            }
        }
    };
}

var_from!(bool, v, Var::Bool(v));
var_from!(i32, v, Var::Int(v));
var_from!(i64, v, Var::Int64(v));
var_from!(f32, v, Var::Double(v as f64));
var_from!(f64, v, Var::Double(v));
var_from!(String, v, Var::String(v));
var_from!(&str, v, Var::String(v.to_string()));

#[derive(Clone, Debug, PartialEq, Default)]
pub struct ValueTree {
    tree_type: Identifier,
    properties: Vec<(Identifier, Var)>,
    children: Vec<ValueTree>,
}

impl ValueTree {
    pub fn new(tree_type: impl Into<Identifier>) -> Self {
        Self {
            tree_type: tree_type.into(),
            properties: Vec::new(),
            children: Vec::new(),
        }
    }

    /// An invalid tree, like a default-constructed JUCE `ValueTree`.
    pub fn invalid() -> Self {
        Self::default()
    }

    pub fn is_valid(&self) -> bool {
        !self.tree_type.is_empty()
    }

    pub fn tree_type(&self) -> &str {
        &self.tree_type
    }

    pub fn has_type(&self, t: &str) -> bool {
        self.tree_type == t
    }

    pub fn set_property(&mut self, name: impl Into<Identifier>, value: impl Into<Var>) -> &mut Self {
        let name = name.into();
        let value = value.into();
        if let Some(p) = self.properties.iter_mut().find(|(n, _)| *n == name) {
            p.1 = value;
        } else {
            self.properties.push((name, value));
        }
        self
    }

    pub fn property(&self, name: &str) -> Option<&Var> {
        self.properties.iter().find(|(n, _)| n == name).map(|(_, v)| v)
    }

    pub fn property_or(&self, name: &str, default: impl Into<Var>) -> Var {
        self.property(name).cloned().unwrap_or_else(|| default.into())
    }

    pub fn has_property(&self, name: &str) -> bool {
        self.property(name).is_some()
    }

    pub fn remove_property(&mut self, name: &str) {
        self.properties.retain(|(n, _)| n != name);
    }

    pub fn properties(&self) -> impl Iterator<Item = (&str, &Var)> {
        self.properties.iter().map(|(n, v)| (n.as_str(), v))
    }

    pub fn num_children(&self) -> usize {
        self.children.len()
    }

    pub fn child(&self, index: usize) -> Option<&ValueTree> {
        self.children.get(index)
    }

    pub fn children(&self) -> impl Iterator<Item = &ValueTree> {
        self.children.iter()
    }

    pub fn children_mut(&mut self) -> impl Iterator<Item = &mut ValueTree> {
        self.children.iter_mut()
    }

    pub fn child_with_name(&self, t: &str) -> Option<&ValueTree> {
        self.children.iter().find(|c| c.tree_type == t)
    }

    pub fn child_with_name_mut(&mut self, t: &str) -> Option<&mut ValueTree> {
        self.children.iter_mut().find(|c| c.tree_type == t)
    }

    /// Returns the child of type `t`, adding an empty one if there isn't one.
    pub fn get_or_create_child_with_name(&mut self, t: &str) -> &mut ValueTree {
        if let Some(i) = self.children.iter().position(|c| c.tree_type == t) {
            &mut self.children[i]
        } else {
            self.children.push(ValueTree::new(t));
            self.children.last_mut().unwrap()
        }
    }

    pub fn child_with_property(&self, name: &str, value: &Var) -> Option<&ValueTree> {
        self.children.iter().find(|c| c.property(name) == Some(value))
    }

    pub fn child_with_property_mut(&mut self, name: &str, value: &Var) -> Option<&mut ValueTree> {
        self.children.iter_mut().find(|c| c.property(name) == Some(value))
    }

    pub fn append_child(&mut self, child: ValueTree) {
        self.children.push(child);
    }

    pub fn remove_child(&mut self, index: usize) -> Option<ValueTree> {
        (index < self.children.len()).then(|| self.children.remove(index))
    }

    pub fn remove_all_children(&mut self) {
        self.children.clear();
    }

    /// Converts to XML: the type becomes the tag, properties become attributes.
    pub fn create_xml(&self) -> XmlElement {
        let mut el = XmlElement::new(self.tree_type.clone());
        for (n, v) in &self.properties {
            el.set_attribute(n.clone(), v.to_string());
        }
        for c in &self.children {
            el.add_child(c.create_xml());
        }
        el
    }

    /// Builds a tree from XML. Attribute values come back as strings, as in
    /// JUCE; use the `Var::as_*` helpers to read numbers.
    pub fn from_xml(xml: &XmlElement) -> ValueTree {
        let mut t = ValueTree::new(xml.tag.clone());
        for (n, v) in &xml.attributes {
            t.set_property(n.clone(), Var::String(v.clone()));
        }
        for c in &xml.children {
            t.append_child(ValueTree::from_xml(c));
        }
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn properties_and_children() {
        let mut t = ValueTree::new("Leviathan");
        t.set_property("version", 1).set_property("ir", "Cab 4x12.wav");
        let mut p = ValueTree::new("PARAM");
        p.set_property("id", "inGain").set_property("value", -3.25f32);
        t.append_child(p);

        let xml = t.create_xml();
        let back = ValueTree::from_xml(&XmlElement::parse(&xml.to_document_string()).unwrap());
        assert_eq!(back.property("version").unwrap().as_i64(), Some(1));
        assert_eq!(back.property("ir").unwrap().as_string(), "Cab 4x12.wav");
        let param = back.child_with_property("id", &"inGain".into()).unwrap();
        assert_eq!(param.property("value").unwrap().as_f32(), Some(-3.25));
    }

    #[test]
    fn get_or_create() {
        let mut t = ValueTree::new("root");
        t.get_or_create_child_with_name("extra").set_property("x", true);
        t.get_or_create_child_with_name("extra").set_property("y", 2);
        assert_eq!(t.num_children(), 1);
        assert_eq!(t.child(0).unwrap().property("x").unwrap().as_bool(), Some(true));
    }
}
