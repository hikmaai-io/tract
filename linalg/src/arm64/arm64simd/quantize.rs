#[cfg(target_arch = "aarch64")]
pub fn arm64simd_range_with_zero_f32(xs: &[f32]) -> (f32, f32) {
    use std::arch::aarch64::*;
    let (chunks, rest) = xs.as_chunks::<16>();
    unsafe {
        let zero = vdupq_n_f32(0.);
        let (mut min, mut max) = ([zero; 4], [zero; 4]);
        for chunk in chunks {
            for i in 0..4 {
                let x = vld1q_f32(chunk.as_ptr().add(4 * i));
                min[i] = vminnmq_f32(min[i], x);
                max[i] = vmaxnmq_f32(max[i], x);
            }
        }
        let min = vminnmq_f32(vminnmq_f32(min[0], min[1]), vminnmq_f32(min[2], min[3]));
        let max = vmaxnmq_f32(vmaxnmq_f32(max[0], max[1]), vmaxnmq_f32(max[2], max[3]));
        let (least, most) = crate::generic::quantize::range_with_zero_f32(rest);
        // Adding zero turns -0. into 0.
        (vminnmvq_f32(min).min(least) + 0., vmaxnmvq_f32(max).max(most) + 0.)
    }
}

#[cfg(target_arch = "aarch64")]
pub fn arm64simd_quantize_u8_f32(xs: &[f32], ys: &mut [u8], scale: f32, zero_point: u8, mask: u8) {
    use std::arch::aarch64::*;
    assert_eq!(xs.len(), ys.len());
    let (xs, last_xs) = xs.as_chunks::<32>();
    let (ys, last_ys) = ys.as_chunks_mut::<32>();
    let reciprocal = crate::generic::quantize::reciprocal(scale);
    for (xs, ys) in xs.iter().zip(ys) {
        let near_tie = reciprocal.is_none_or(|(reciprocal, far)| unsafe {
            let (reciprocal, far) = (vdupq_n_f32(reciprocal), vdupq_n_f32(far));
            let mut near = vdupq_n_u32(0);
            quantize_32(xs, ys, zero_point, mask, |x| {
                let quotient = vmulq_f32(x, reciprocal);
                let fraction = vsubq_f32(quotient, vrndnq_f32(quotient));
                near = vorrq_u32(near, vcagtq_f32(fraction, far));
                quotient
            });
            vmaxvq_u32(near) != 0
        });
        if near_tie {
            unsafe {
                let scale = vdupq_n_f32(scale);
                quantize_32(xs, ys, zero_point, mask, |x| vdivq_f32(x, scale));
            }
        }
    }
    crate::generic::quantize::quantize_u8_f32(last_xs, last_ys, scale, zero_point, mask);
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn quantize_32(
    xs: &[f32; 32],
    ys: &mut [u8; 32],
    zero_point: u8,
    mask: u8,
    mut divide: impl FnMut(std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    unsafe {
        let (zero_point, mask) = (vdupq_n_s16(zero_point as i16), vdupq_n_u8(mask));
        let mut quantize_8 = |xs: *const f32| {
            let low = vcvtnq_s32_f32(divide(vld1q_f32(xs)));
            let high = vcvtnq_s32_f32(divide(vld1q_f32(xs.add(4))));
            vqaddq_s16(vqmovn_high_s32(vqmovn_s32(low), high), zero_point)
        };
        for i in 0..2 {
            let low = quantize_8(xs.as_ptr().add(16 * i));
            let high = quantize_8(xs.as_ptr().add(16 * i + 8));
            let y = vqmovun_high_s16(vqmovun_s16(low), high);
            vst1q_u8(ys.as_mut_ptr().add(16 * i), veorq_u8(y, mask));
        }
    }
}

bail_stub!(aarch64; pub fn arm64simd_range_with_zero_f32(&[f32]) -> (f32, f32));
bail_stub!(aarch64; pub fn arm64simd_quantize_u8_f32(&[f32], &mut [u8], f32, u8, u8));

submit_routine!(aarch64; RangeWithZeroF32, RangeWithZero, "arm64simd_range_with_zero_f32",
                arm64simd_range_with_zero_f32);
submit_routine!(aarch64; QuantizeU8F32, QuantizeU8, "arm64simd_quantize_u8_f32",
                arm64simd_quantize_u8_f32);

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use crate::generic::quantize::tests;

    #[test]
    fn range_with_zero() {
        tests::check_range(super::arm64simd_range_with_zero_f32);
    }

    #[test]
    fn quantize() {
        tests::check_quantize(super::arm64simd_quantize_u8_f32);
    }
}
