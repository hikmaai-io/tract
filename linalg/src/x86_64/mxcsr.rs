use crate::frame::mmm::ThreadSetup;

/// Subnormal inputs read as zeros and exceptions masked, the floating-point mode the f32 kernels
/// expect: subnormals slow them down by orders of magnitude.
pub(crate) const SUBNORMALS_ARE_ZEROS: ThreadSetup = ThreadSetup { load, release: set };

const MODE: u32 = 0x1FC0;

unsafe fn load() -> u32 {
    let found = get();
    unsafe { set(MODE) };
    found
}

#[cfg(target_arch = "x86_64")]
fn get() -> u32 {
    let mut mode = 0u32;
    unsafe {
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut mode, options(nostack, preserves_flags))
    };
    mode
}

#[cfg(target_arch = "x86_64")]
unsafe fn set(mode: u32) {
    unsafe {
        std::arch::asm!("ldmxcsr [{}]", in(reg) &mode, options(nostack, preserves_flags, readonly))
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn get() -> u32 {
    0
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn set(_mode: u32) {}
