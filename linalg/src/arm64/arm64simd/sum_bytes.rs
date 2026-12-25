#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(target_arch = "aarch64")]
pub fn arm64simd_sum_bytes(bytes: &[u8], mask: u8) -> u32 {
    // Each step adds up to 510 to a u16: more than 128 of them could overflow.
    const STEPS: usize = 128;
    let (chunks, rest) = bytes.as_chunks::<64>();
    let mut sum = 0u32;
    unsafe {
        let masks = vdupq_n_u8(mask);
        for chunks in chunks.chunks(STEPS) {
            let mut sums = [vdupq_n_u16(0); 4];
            for chunk in chunks {
                for (i, sum) in sums.iter_mut().enumerate() {
                    let x = vld1q_u8(chunk.as_ptr().add(16 * i));
                    *sum = vpadalq_u8(*sum, veorq_u8(x, masks));
                }
            }
            let sums = sums.map(|sum| vpaddlq_u16(sum));
            let low = vaddq_u32(sums[0], sums[1]);
            let high = vaddq_u32(sums[2], sums[3]);
            sum = sum.wrapping_add(vaddvq_u32(vaddq_u32(low, high)));
        }
    }
    sum.wrapping_add(crate::generic::sum_bytes::sum_bytes(rest, mask))
}

bail_stub!(aarch64; pub fn arm64simd_sum_bytes(&[u8], u8) -> u32);

submit_routine!(aarch64; SumBytes, SumBytes, "arm64simd_sum_bytes", arm64simd_sum_bytes);

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    #[test]
    fn neon() {
        crate::generic::sum_bytes::tests::check(super::arm64simd_sum_bytes);
    }
}
