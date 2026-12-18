use std::ffi::{c_char, CString};
use vst3::Steinberg::Vst::{SpeakerArr, SpeakerArrangement, TChar};
use vst3::Steinberg::TUID;

pub fn copy_cstring(src: &str, dst: &mut [c_char]) {
    let c = CString::new(src.replace('\0', "")).unwrap_or_default();
    let bytes = c.as_bytes_with_nul();
    let n = bytes.len().min(dst.len());
    for (d, s) in dst[..n].iter_mut().zip(bytes) {
        *d = *s as c_char;
    }
    if bytes.len() > dst.len() {
        if let Some(last) = dst.last_mut() {
            *last = 0;
        }
    }
}

pub fn copy_wstring(src: &str, dst: &mut [TChar]) {
    let mut len = 0;
    for (s, d) in src.encode_utf16().zip(dst.iter_mut()) {
        *d = s as TChar;
        len += 1;
    }
    if len < dst.len() {
        dst[len] = 0;
    } else if let Some(last) = dst.last_mut() {
        *last = 0;
    }
}

/// Reads a NUL-terminated UTF-16 string from the host.
///
/// # Safety
/// `ptr` must point to a NUL-terminated UTF-16 string.
pub unsafe fn read_wstring(ptr: *const TChar) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut len = 0;
    while *ptr.add(len) != 0 && len < 4096 {
        len += 1;
    }
    String::from_utf16_lossy(std::slice::from_raw_parts(ptr as *const u16, len))
}

/// Turns 16 bytes into a TUID. VST3 on Windows stores GUIDs in COM byte order
/// (first three fields little-endian); `vst3::uid` handles that for u32 words.
pub fn tuid_from_bytes(b: [u8; 16]) -> TUID {
    let w = |i: usize| u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    vst3::uid(w(0), w(4), w(8), w(12))
}

pub fn channels_for_arrangement(arr: SpeakerArrangement) -> usize {
    arr.count_ones() as usize
}

pub fn arrangement_for_channels(n: usize) -> Option<SpeakerArrangement> {
    match n {
        0 => Some(SpeakerArr::kEmpty),
        1 => Some(SpeakerArr::kMono),
        2 => Some(SpeakerArr::kStereo),
        _ => None,
    }
}
