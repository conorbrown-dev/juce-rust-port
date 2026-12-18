//! `ScopedNoDenormals`, ported from `juce_FloatVectorOperations`.
//!
//! Denormal numbers (tiny values near zero) make some CPUs very slow. Filters
//! and reverbs decaying to silence produce them constantly. While this guard is
//! alive, the CPU flushes them to zero instead. It restores the previous mode
//! when dropped.

pub struct ScopedNoDenormals {
    #[allow(dead_code)]
    previous: usize,
}

impl ScopedNoDenormals {
    #[inline]
    pub fn new() -> Self {
        let previous = unsafe { get_fp_status() };
        unsafe { set_fp_status(previous | FLUSH_MASK) };
        Self { previous }
    }
}

impl Default for ScopedNoDenormals {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ScopedNoDenormals {
    #[inline]
    fn drop(&mut self) {
        unsafe { set_fp_status(self.previous) };
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
const FLUSH_MASK: usize = 0x8040; // FTZ (bit 15) | DAZ (bit 6) in MXCSR

#[cfg(target_arch = "aarch64")]
const FLUSH_MASK: usize = 1 << 24; // FZ bit in FPCR

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
const FLUSH_MASK: usize = 0;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
unsafe fn get_fp_status() -> usize {
    let mut mxcsr: u32 = 0;
    std::arch::asm!("stmxcsr [{}]", in(reg) &mut mxcsr, options(nostack));
    mxcsr as usize
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
unsafe fn set_fp_status(v: usize) {
    let mxcsr = v as u32;
    std::arch::asm!("ldmxcsr [{}]", in(reg) &mxcsr, options(nostack, readonly));
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn get_fp_status() -> usize {
    let v: u64;
    std::arch::asm!("mrs {}, fpcr", out(reg) v, options(nomem, nostack));
    v as usize
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn set_fp_status(v: usize) {
    std::arch::asm!("msr fpcr, {}", in(reg) v as u64, options(nomem, nostack));
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
unsafe fn get_fp_status() -> usize {
    0
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
unsafe fn set_fp_status(_v: usize) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flushes_and_restores() {
        let before = unsafe { get_fp_status() };
        {
            let _g = ScopedNoDenormals::new();
            let tiny = std::hint::black_box(f32::MIN_POSITIVE);
            let d = std::hint::black_box(tiny / 4.0);
            if FLUSH_MASK != 0 {
                assert_eq!(d, 0.0);
            }
        }
        assert_eq!(unsafe { get_fp_status() }, before);
    }
}
