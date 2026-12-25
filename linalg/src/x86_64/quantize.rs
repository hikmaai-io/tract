#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
pub fn avx2_range_with_zero_f32(xs: &[f32]) -> (f32, f32) {
    unsafe { range_with_zero(xs) }
}

#[cfg(target_arch = "x86_64")]
pub fn avx2_quantize_u8_f32(xs: &[f32], ys: &mut [u8], scale: f32, zero_point: u8, mask: u8) {
    assert_eq!(xs.len(), ys.len());
    unsafe { quantize(xs, ys, scale, zero_point, mask) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn range_with_zero(xs: &[f32]) -> (f32, f32) {
    let (chunks, rest) = xs.as_chunks::<32>();
    let zero = _mm256_setzero_ps();
    let (mut min, mut max) = ([zero; 4], [zero; 4]);
    for chunk in chunks {
        for i in 0..4 {
            let x = unsafe { _mm256_loadu_ps(chunk.as_ptr().add(8 * i)) };
            // The second operand is the result when one of the two is a NaN.
            min[i] = _mm256_min_ps(x, min[i]);
            max[i] = _mm256_max_ps(x, max[i]);
        }
    }
    let min = _mm256_min_ps(_mm256_min_ps(min[0], min[1]), _mm256_min_ps(min[2], min[3]));
    let max = _mm256_max_ps(_mm256_max_ps(max[0], max[1]), _mm256_max_ps(max[2], max[3]));
    let (mut mins, mut maxs) = ([0f32; 8], [0f32; 8]);
    unsafe {
        _mm256_storeu_ps(mins.as_mut_ptr(), min);
        _mm256_storeu_ps(maxs.as_mut_ptr(), max);
    }
    let (least, most) = crate::generic::quantize::range_with_zero_f32(rest);
    // Adding zero turns -0. into 0.
    (mins.into_iter().fold(least, f32::min) + 0., maxs.into_iter().fold(most, f32::max) + 0.)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn quantize(xs: &[f32], ys: &mut [u8], scale: f32, zero_point: u8, mask: u8) {
    let (xs, last_xs) = xs.as_chunks::<32>();
    let (ys, last_ys) = ys.as_chunks_mut::<32>();
    let reciprocal = crate::generic::quantize::reciprocal(scale);
    let scales = _mm256_set1_ps(scale);
    for (xs, ys) in xs.iter().zip(ys) {
        let x: [__m256; 4] =
            std::array::from_fn(|i| unsafe { _mm256_loadu_ps(xs.as_ptr().add(8 * i)) });
        let near_tie = match reciprocal {
            Some((reciprocal, far)) => {
                let (reciprocal, far) = (_mm256_set1_ps(reciprocal), _mm256_set1_ps(far));
                let sign = _mm256_set1_ps(-0.);
                let mut near = _mm256_setzero_ps();
                let mut quotients = x;
                for quotient in &mut quotients {
                    *quotient = _mm256_mul_ps(*quotient, reciprocal);
                    let rounded = _mm256_round_ps::<NEAREST>(*quotient);
                    let fraction = _mm256_andnot_ps(sign, _mm256_sub_ps(*quotient, rounded));
                    near = _mm256_or_ps(near, _mm256_cmp_ps::<_CMP_GT_OQ>(fraction, far));
                }
                quantize_32(quotients, ys, zero_point, mask);
                _mm256_movemask_ps(near) != 0
            }
            None => true,
        };
        if near_tie {
            let mut quotients = x;
            for quotient in &mut quotients {
                *quotient = _mm256_div_ps(*quotient, scales);
            }
            quantize_32(quotients, ys, zero_point, mask);
        }
    }
    crate::generic::quantize::quantize_u8_f32(last_xs, last_ys, scale, zero_point, mask);
}

#[cfg(target_arch = "x86_64")]
const NEAREST: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn quantize_32(quotients: [__m256; 4], ys: &mut [u8; 32], zero_point: u8, mask: u8) {
    // The conversion gives i32::MIN out of the range of i32, which is right for the low side only.
    let most = _mm256_set1_ps(512.);
    let [a, b, c, d] = quotients.map(|quotient| {
        let quotient = _mm256_and_ps(quotient, _mm256_cmp_ps::<_CMP_ORD_Q>(quotient, quotient));
        _mm256_cvtps_epi32(_mm256_min_ps(quotient, most))
    });
    let zero_point = _mm256_set1_epi16(zero_point as i16);
    let low = _mm256_adds_epi16(_mm256_packs_epi32(a, b), zero_point);
    let high = _mm256_adds_epi16(_mm256_packs_epi32(c, d), zero_point);
    // The packs work by half: this puts the groups of four bytes back in order.
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let y = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(low, high), order);
    let y = _mm256_xor_si256(y, _mm256_set1_epi8(mask as i8));
    unsafe { _mm256_storeu_si256(ys.as_mut_ptr() as *mut __m256i, y) }
}

bail_stub!(x86_64; pub fn avx2_range_with_zero_f32(&[f32]) -> (f32, f32));
bail_stub!(x86_64; pub fn avx2_quantize_u8_f32(&[f32], &mut [u8], f32, u8, u8));

submit_routine!(x86_64; RangeWithZeroF32, RangeWithZero, "avx2_range_with_zero_f32",
                avx2_range_with_zero_f32, isa(X86_64Avx2));
submit_routine!(x86_64; QuantizeU8F32, QuantizeU8, "avx2_quantize_u8_f32",
                avx2_quantize_u8_f32, isa(X86_64Avx2));

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use crate::generic::quantize::tests;

    #[test]
    fn range_with_zero() {
        if is_x86_feature_detected!("avx2") {
            tests::check_range(super::avx2_range_with_zero_f32);
        }
    }

    #[test]
    fn quantize() {
        if is_x86_feature_detected!("avx2") {
            tests::check_quantize(super::avx2_quantize_u8_f32);
        }
    }
}
