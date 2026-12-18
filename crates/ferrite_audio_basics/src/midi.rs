//! Minimal `MidiMessage` and `MidiBuffer`. The amp sim doesn't use MIDI, so
//! this covers short channel messages only; the VST3 wrapper doesn't feed it
//! yet (see the README's roadmap).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MidiMessage {
    data: [u8; 3],
    len: u8,
}

impl MidiMessage {
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() || bytes.len() > 3 {
            return None;
        }
        let mut data = [0u8; 3];
        data[..bytes.len()].copy_from_slice(bytes);
        Some(Self { data, len: bytes.len() as u8 })
    }

    pub fn note_on(channel: u8, note: u8, velocity: u8) -> Self {
        Self {
            data: [0x90 | ((channel.saturating_sub(1)) & 0x0f), note & 0x7f, velocity & 0x7f],
            len: 3,
        }
    }

    pub fn note_off(channel: u8, note: u8, velocity: u8) -> Self {
        Self {
            data: [0x80 | ((channel.saturating_sub(1)) & 0x0f), note & 0x7f, velocity & 0x7f],
            len: 3,
        }
    }

    pub fn controller(channel: u8, cc: u8, value: u8) -> Self {
        Self {
            data: [0xb0 | ((channel.saturating_sub(1)) & 0x0f), cc & 0x7f, value & 0x7f],
            len: 3,
        }
    }

    pub fn raw(&self) -> &[u8] {
        &self.data[..self.len as usize]
    }

    /// 1-based MIDI channel, as in JUCE.
    pub fn channel(&self) -> u8 {
        (self.data[0] & 0x0f) + 1
    }

    pub fn is_note_on(&self) -> bool {
        self.data[0] & 0xf0 == 0x90 && self.data[2] != 0
    }

    pub fn is_note_off(&self) -> bool {
        self.data[0] & 0xf0 == 0x80 || (self.data[0] & 0xf0 == 0x90 && self.data[2] == 0)
    }

    pub fn is_controller(&self) -> bool {
        self.data[0] & 0xf0 == 0xb0
    }

    pub fn note_number(&self) -> u8 {
        self.data[1]
    }

    pub fn velocity(&self) -> u8 {
        self.data[2]
    }
}

#[derive(Clone, Debug, Default)]
pub struct MidiBuffer {
    events: Vec<(usize, MidiMessage)>,
}

impl MidiBuffer {
    pub fn with_capacity(n: usize) -> Self {
        Self { events: Vec::with_capacity(n) }
    }

    /// Adds an event, keeping events sorted by sample position.
    pub fn add_event(&mut self, msg: MidiMessage, sample_position: usize) {
        let i = self.events.partition_point(|(p, _)| *p <= sample_position);
        self.events.insert(i, (sample_position, msg));
    }

    pub fn clear(&mut self) {
        self.events.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = (usize, &MidiMessage)> {
        self.events.iter().map(|(p, m)| (*p, m))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_stay_sorted() {
        let mut b = MidiBuffer::default();
        b.add_event(MidiMessage::note_on(1, 60, 100), 10);
        b.add_event(MidiMessage::note_off(1, 60, 0), 5);
        let pos: Vec<usize> = b.iter().map(|(p, _)| p).collect();
        assert_eq!(pos, vec![5, 10]);
        assert!(b.iter().next().unwrap().1.is_note_off());
    }
}
