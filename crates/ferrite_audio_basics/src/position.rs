//! `AudioPlayHead::PositionInfo`: what the host tells us about its transport.
//! Every field is optional because hosts don't always provide it.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeSignature {
    pub numerator: i32,
    pub denominator: i32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PositionInfo {
    pub bpm: Option<f64>,
    pub time_signature: Option<TimeSignature>,
    pub time_in_samples: Option<i64>,
    pub time_in_seconds: Option<f64>,
    pub ppq_position: Option<f64>,
    pub ppq_position_of_last_bar_start: Option<f64>,
    pub is_playing: bool,
    pub is_recording: bool,
    pub is_looping: bool,
    pub host_time_ns: Option<u64>,
}
