#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
pub fn avx2_sum_bytes(bytes: &[u8], mask: u8) -> u32 {
    unsafe { sum_bytes(bytes, mask) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn sum_bytes(bytes: &[u8], mask: u8) -> u32 {
    let (chunks, rest) = bytes.as_chunks::<128>();
    let zero = _mm256_setzero_si256();
    let masks = _mm256_set1_epi8(mask as i8);
    let mut sums = [zero; 4];
    for chunk in chunks {
        for (i, sum) in sums.iter_mut().enumerate() {
            let x = unsafe { _mm256_loadu_si256(chunk.as_ptr().add(32 * i) as *const __m256i) };
            *sum = _mm256_add_epi64(*sum, _mm256_sad_epu8(_mm256_xor_si256(x, masks), zero));
        }
    }
    let [a, b, c, d] = sums;
    let sum = _mm256_add_epi64(_mm256_add_epi64(a, b), _mm256_add_epi64(c, d));
    let sum = _mm_add_epi64(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
    (_mm_cvtsi128_si32(sum) as u32)
        .wrapping_add(_mm_extract_epi32::<2>(sum) as u32)
        .wrapping_add(crate::generic::sum_bytes::sum_bytes(rest, mask))
}

bail_stub!(x86_64; pub fn avx2_sum_bytes(&[u8], u8) -> u32);

submit_routine!(x86_64; SumBytes, SumBytes, "avx2_sum_bytes", avx2_sum_bytes, isa(X86_64Avx2));

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    #[test]
    fn avx2() {
        if is_x86_feature_detected!("avx2") {
            crate::generic::sum_bytes::tests::check(super::avx2_sum_bytes);
        }
    }
}
