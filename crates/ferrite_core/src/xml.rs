//! A small XML element type with a writer and parser, enough for plugin state.
//! Covers the parts of `juce_XmlElement` / `juce_XmlDocument` that
//! `AudioProcessorValueTreeState` relies on, plus JUCE's binary wrapping
//! (`copyXmlToBinary` / `getXmlFromBinary`).

use std::fmt::Write as _;

#[derive(Clone, Debug, PartialEq, Default)]
pub struct XmlElement {
    pub tag: String,
    pub attributes: Vec<(String, String)>,
    pub children: Vec<XmlElement>,
    /// Text content directly inside this element (JUCE keeps these as text
    /// child nodes; we only need one block of text per element).
    pub text: String,
}

/// JUCE's magic number for XML stored as plugin state ("VC2!").
pub const XML_BINARY_MAGIC: u32 = 0x21324356;

impl XmlElement {
    pub fn new(tag: impl Into<String>) -> Self {
        Self {
            tag: tag.into(),
            ..Default::default()
        }
    }

    pub fn set_attribute(&mut self, name: impl Into<String>, value: impl Into<String>) {
        let name = name.into();
        let value = value.into();
        if let Some(a) = self.attributes.iter_mut().find(|(n, _)| *n == name) {
            a.1 = value;
        } else {
            self.attributes.push((name, value));
        }
    }

    pub fn attribute(&self, name: &str) -> Option<&str> {
        self.attributes.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }

    pub fn has_tag_name(&self, tag: &str) -> bool {
        self.tag == tag
    }

    pub fn child_by_name(&self, tag: &str) -> Option<&XmlElement> {
        self.children.iter().find(|c| c.tag == tag)
    }

    pub fn add_child(&mut self, child: XmlElement) {
        self.children.push(child);
    }

    /// Serialises to a document string with an XML declaration.
    pub fn to_document_string(&self) -> String {
        let mut s = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\n");
        self.write(&mut s, 0);
        s
    }

    fn write(&self, out: &mut String, indent: usize) {
        for _ in 0..indent {
            out.push(' ');
        }
        out.push('<');
        out.push_str(&self.tag);
        for (n, v) in &self.attributes {
            let _ = write!(out, " {}=\"{}\"", n, escape(v));
        }
        if self.children.is_empty() && self.text.is_empty() {
            out.push_str("/>\n");
            return;
        }
        out.push('>');
        if !self.text.is_empty() {
            out.push_str(&escape(&self.text));
        }
        if !self.children.is_empty() {
            out.push('\n');
            for c in &self.children {
                c.write(out, indent + 2);
            }
            for _ in 0..indent {
                out.push(' ');
            }
        }
        let _ = writeln!(out, "</{}>", self.tag);
    }

    /// Parses an XML document and returns its root element.
    pub fn parse(text: &str) -> Result<XmlElement, String> {
        let mut p = Parser { s: text.as_bytes(), pos: 0 };
        p.skip_prolog()?;
        let el = p.element()?;
        Ok(el)
    }

    /// Wraps the document string in JUCE's binary state format:
    /// magic (u32 LE), byte count including terminator (u32 LE), UTF-8 text, NUL.
    pub fn to_binary(&self) -> Vec<u8> {
        let doc = self.to_document_string();
        let mut out = Vec::with_capacity(doc.len() + 9);
        out.extend_from_slice(&XML_BINARY_MAGIC.to_le_bytes());
        out.extend_from_slice(&((doc.len() + 1) as u32).to_le_bytes());
        out.extend_from_slice(doc.as_bytes());
        out.push(0);
        out
    }

    /// Reads XML written by [`XmlElement::to_binary`] (or by a JUCE plugin).
    pub fn from_binary(data: &[u8]) -> Option<XmlElement> {
        if data.len() < 8 {
            return None;
        }
        let magic = u32::from_le_bytes(data[0..4].try_into().ok()?);
        if magic != XML_BINARY_MAGIC {
            return None;
        }
        let len = u32::from_le_bytes(data[4..8].try_into().ok()?) as usize;
        let end = (8 + len).min(data.len());
        let body = &data[8..end];
        let body = match body.iter().position(|&b| b == 0) {
            Some(n) => &body[..n],
            None => body,
        };
        let text = std::str::from_utf8(body).ok()?;
        XmlElement::parse(text).ok()
    }
}

fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\n' => out.push_str("&#10;"),
            '\r' => out.push_str("&#13;"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "&#{};", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn unescape(s: &str) -> Result<String, String> {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i + 1..];
        let end = rest.find(';').ok_or("unterminated entity")?;
        let ent = &rest[..end];
        rest = &rest[end + 1..];
        match ent {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            e if e.starts_with("#x") || e.starts_with("#X") => {
                let v = u32::from_str_radix(&e[2..], 16).map_err(|_| "bad entity")?;
                out.push(char::from_u32(v).ok_or("bad char")?);
            }
            e if e.starts_with('#') => {
                let v: u32 = e[1..].parse().map_err(|_| "bad entity")?;
                out.push(char::from_u32(v).ok_or("bad char")?);
            }
            e => return Err(format!("unknown entity &{e};")),
        }
    }
    out.push_str(rest);
    Ok(out)
}

struct Parser<'a> {
    s: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.pos).copied()
    }

    fn starts_with(&self, t: &str) -> bool {
        self.s[self.pos..].starts_with(t.as_bytes())
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn skip_until(&mut self, t: &str) -> Result<(), String> {
        while self.pos < self.s.len() {
            if self.starts_with(t) {
                self.pos += t.len();
                return Ok(());
            }
            self.pos += 1;
        }
        Err(format!("expected {t}"))
    }

    fn skip_prolog(&mut self) -> Result<(), String> {
        // Skip a UTF-8 BOM if present.
        if self.starts_with("\u{feff}") {
            self.pos += 3;
        }
        loop {
            self.skip_ws();
            if self.starts_with("<?") {
                self.skip_until("?>")?;
            } else if self.starts_with("<!--") {
                self.skip_until("-->")?;
            } else if self.starts_with("<!") {
                self.skip_until(">")?;
            } else {
                return Ok(());
            }
        }
    }

    fn name(&mut self) -> Result<String, String> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.' | b':') || c >= 0x80 {
                self.pos += 1;
            } else {
                break;
            }
        }
        if start == self.pos {
            return Err(format!("expected a name at byte {}", self.pos));
        }
        Ok(String::from_utf8_lossy(&self.s[start..self.pos]).into_owned())
    }

    fn element(&mut self) -> Result<XmlElement, String> {
        if self.peek() != Some(b'<') {
            return Err(format!("expected '<' at byte {}", self.pos));
        }
        self.pos += 1;
        let mut el = XmlElement::new(self.name()?);
        loop {
            self.skip_ws();
            match self.peek() {
                Some(b'/') => {
                    self.pos += 1;
                    if self.peek() != Some(b'>') {
                        return Err("expected '>'".into());
                    }
                    self.pos += 1;
                    return Ok(el);
                }
                Some(b'>') => {
                    self.pos += 1;
                    break;
                }
                Some(_) => {
                    let n = self.name()?;
                    self.skip_ws();
                    if self.peek() != Some(b'=') {
                        return Err(format!("expected '=' after attribute {n}"));
                    }
                    self.pos += 1;
                    self.skip_ws();
                    let q = self.peek().ok_or("unexpected end")?;
                    if q != b'"' && q != b'\'' {
                        return Err("expected quote".into());
                    }
                    self.pos += 1;
                    let start = self.pos;
                    while self.peek().ok_or("unterminated attribute")? != q {
                        self.pos += 1;
                    }
                    let raw = std::str::from_utf8(&self.s[start..self.pos]).map_err(|e| e.to_string())?;
                    self.pos += 1;
                    el.attributes.push((n, unescape(raw)?));
                }
                None => return Err("unexpected end of document".into()),
            }
        }
        // Content.
        loop {
            if self.starts_with("</") {
                self.pos += 2;
                let n = self.name()?;
                if n != el.tag {
                    return Err(format!("mismatched closing tag {n} for {}", el.tag));
                }
                self.skip_ws();
                if self.peek() != Some(b'>') {
                    return Err("expected '>'".into());
                }
                self.pos += 1;
                let trimmed = el.text.trim();
                if trimmed.len() != el.text.len() && !el.children.is_empty() {
                    el.text = trimmed.to_string();
                }
                if el.text.trim().is_empty() {
                    el.text.clear();
                }
                return Ok(el);
            } else if self.starts_with("<!--") {
                self.skip_until("-->")?;
            } else if self.starts_with("<![CDATA[") {
                self.pos += 9;
                let start = self.pos;
                self.skip_until("]]>")?;
                el.text.push_str(&String::from_utf8_lossy(&self.s[start..self.pos - 3]));
            } else if self.peek() == Some(b'<') {
                let child = self.element()?;
                el.children.push(child);
            } else if self.peek().is_some() {
                let start = self.pos;
                while self.peek().is_some_and(|c| c != b'<') {
                    self.pos += 1;
                }
                let raw = std::str::from_utf8(&self.s[start..self.pos]).map_err(|e| e.to_string())?;
                el.text.push_str(&unescape(raw)?);
            } else {
                return Err(format!("missing closing tag for {}", el.tag));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_and_parse_round_trip() {
        let mut root = XmlElement::new("Parameters");
        root.set_attribute("name", "a \"quoted\" <value> & more");
        let mut p = XmlElement::new("PARAM");
        p.set_attribute("id", "inGain");
        p.set_attribute("value", "-3.5");
        root.add_child(p);
        let mut t = XmlElement::new("Notes");
        t.text = "line 1\nline 2".into();
        root.add_child(t);

        let doc = root.to_document_string();
        let parsed = XmlElement::parse(&doc).unwrap();
        assert_eq!(parsed, root);
    }

    #[test]
    fn binary_round_trip_matches_juce_layout() {
        let el = XmlElement::new("STATE");
        let bin = el.to_binary();
        assert_eq!(&bin[0..4], &[0x56, 0x43, 0x32, 0x21]);
        let len = u32::from_le_bytes(bin[4..8].try_into().unwrap()) as usize;
        assert_eq!(len + 8, bin.len());
        assert_eq!(*bin.last().unwrap(), 0);
        assert_eq!(XmlElement::from_binary(&bin).unwrap(), el);
        assert!(XmlElement::from_binary(b"nonsense").is_none());
    }

    #[test]
    fn parses_comments_and_single_quotes() {
        let doc = "<?xml version='1.0'?><!-- hi --><a x='1'><b/><!-- c --><c y=\"&#65;\"/></a>";
        let el = XmlElement::parse(doc).unwrap();
        assert_eq!(el.attribute("x"), Some("1"));
        assert_eq!(el.children.len(), 2);
        assert_eq!(el.children[1].attribute("y"), Some("A"));
    }
}
