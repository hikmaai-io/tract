// Accurate f32 softmax_l2: Cody-Waite argument reduction and a degree-5 minimax
// e^r fit, identical arithmetic to the aarch64 NEON body in generic/reduce.rs
// so every SIMD target agrees. `map_neutral` is NEG_INFINITY so a padded lane
// underflows to zero even on a fully masked row, where the row max equals the
// neutral.
// nr=32 (4x ymm of 8), 32-byte aligned.
routine_map_reduce_rust!(x86_64;
    f32,
    x86_64_fma_softmax2_f32_32n,
    32,
    8,
    #[inline(never)]
    fn run(buf: &mut [f32], max: f32) -> f32 {
        assert!(buf.len() % 32 == 0);
        unsafe { x86_64_fma_softmax2_f32_32n_run(buf, max) }
    },
    op(Softmax2),
    isa(X86_64Avx2, X86_64Fma)
);

/// exp(x) for x = row_value - max, i.e. never positive off the padding lanes.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn exp8(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    unsafe {
        let k = _mm256_cvtps_epi32(_mm256_mul_ps(x, _mm256_set1_ps(1.442_695_04)));
        let kf = _mm256_cvtepi32_ps(k);
        let mut rr = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693_145_75), x);
        rr = _mm256_fnmadd_ps(kf, _mm256_set1_ps(1.428_606_8e-6), rr);
        let mut q = _mm256_set1_ps(8.297653546e-03);
        q = _mm256_fmadd_ps(q, rr, _mm256_set1_ps(4.191538191e-02));
        q = _mm256_fmadd_ps(q, rr, _mm256_set1_ps(1.666757475e-01));
        q = _mm256_fmadd_ps(q, rr, _mm256_set1_ps(4.999889485e-01));
        q = _mm256_fmadd_ps(q, rr, _mm256_set1_ps(9.999996920e-01));
        q = _mm256_fmadd_ps(q, rr, _mm256_set1_ps(1.000000072e+00));
        // Biased exponent must stay a valid field: k + 127 goes non-positive
        // around x = -88, and shifting that in would build -inf.
        let biased = _mm256_max_epi32(
            _mm256_min_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), _mm256_set1_epi32(254)),
            _mm256_set1_epi32(1),
        );
        let scale = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(biased));
        let out = _mm256_or_ps(
            _mm256_cmp_ps::<_CMP_LT_OQ>(x, _mm256_set1_ps(-103.0)),
            _mm256_cmp_ps::<_CMP_GT_OQ>(x, _mm256_set1_ps(0.0)),
        );
        _mm256_blendv_ps(_mm256_mul_ps(q, scale), _mm256_setzero_ps(), out)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn x86_64_fma_softmax2_f32_32n_run(buf: &mut [f32], max: f32) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let vm = _mm256_set1_ps(max);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let p = buf.as_mut_ptr();
        let n = buf.len();
        let mut i = 0;
        while i + 32 <= n {
            let y0 = exp8(_mm256_sub_ps(_mm256_load_ps(p.add(i)), vm));
            let y1 = exp8(_mm256_sub_ps(_mm256_load_ps(p.add(i + 8)), vm));
            let y2 = exp8(_mm256_sub_ps(_mm256_load_ps(p.add(i + 16)), vm));
            let y3 = exp8(_mm256_sub_ps(_mm256_load_ps(p.add(i + 24)), vm));
            _mm256_store_ps(p.add(i), y0);
            _mm256_store_ps(p.add(i + 8), y1);
            _mm256_store_ps(p.add(i + 16), y2);
            _mm256_store_ps(p.add(i + 24), y3);
            a0 = _mm256_add_ps(a0, y0);
            a1 = _mm256_add_ps(a1, y1);
            a2 = _mm256_add_ps(a2, y2);
            a3 = _mm256_add_ps(a3, y3);
            i += 32;
        }
        let acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        let mut s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps::<1>(s, s));
        _mm_cvtss_f32(s)
    }
}

/// The kernels above over whole rows of any length, without the scratch copy of a remainder.
#[cfg(target_arch = "x86_64")]
pub fn x86_64_fma_softmax_rows_f32(buf: &mut [f32], row_len: usize) {
    unsafe {
        if row_len < 8 { softmax_short_rows(buf, row_len) } else { softmax_rows(buf, row_len) }
    }
}

/// -1 in the last lanes of a vector: `HIGH_LANES[count..]` has `count` of them.
#[cfg(target_arch = "x86_64")]
const HIGH_LANES: [i32; 16] = [0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_rows(buf: &mut [f32], row_len: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let whole = row_len / 8 * 8;
        // The last vector of a row overlaps the one before: only its new lanes are summed.
        let new_lanes = HIGH_LANES.as_ptr().add(row_len - whole) as *const __m256i;
        let new_lanes = _mm256_castsi256_ps(_mm256_loadu_si256(new_lanes));
        for row in buf.chunks_exact_mut(row_len) {
            let p = row.as_mut_ptr();
            let last = p.add(row_len - 8);
            let last_xs = _mm256_loadu_ps(last);
            let mut max = last_xs;
            for i in (0..whole).step_by(8) {
                max = _mm256_max_ps(max, _mm256_loadu_ps(p.add(i)));
            }
            let max = _mm256_set1_ps(max_8(max));
            let mut sum = _mm256_setzero_ps();
            for i in (0..whole).step_by(8) {
                let y = exp8(_mm256_sub_ps(_mm256_loadu_ps(p.add(i)), max));
                _mm256_storeu_ps(p.add(i), y);
                sum = _mm256_add_ps(sum, y);
            }
            let last_ys = exp8(_mm256_sub_ps(last_xs, max));
            sum = _mm256_add_ps(sum, _mm256_and_ps(last_ys, new_lanes));
            let scale = _mm256_set1_ps(sum_8(sum).recip());
            for i in (0..whole).step_by(8) {
                _mm256_storeu_ps(p.add(i), _mm256_mul_ps(_mm256_loadu_ps(p.add(i)), scale));
            }
            _mm256_storeu_ps(last, _mm256_mul_ps(last_ys, scale));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_short_rows(buf: &mut [f32], row_len: usize) {
    use std::arch::x86_64::*;
    unsafe {
        for row in buf.chunks_exact_mut(row_len) {
            let mut lanes = [f32::NEG_INFINITY; 8];
            lanes[..row_len].copy_from_slice(row);
            let xs = _mm256_loadu_ps(lanes.as_ptr());
            let ys = exp8(_mm256_sub_ps(xs, _mm256_set1_ps(max_8(xs))));
            let ys = _mm256_mul_ps(ys, _mm256_set1_ps(sum_8(ys).recip()));
            _mm256_storeu_ps(lanes.as_mut_ptr(), ys);
            row.copy_from_slice(&lanes[..row_len]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn max_8(x: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let max = _mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps::<1>(x));
    let max = _mm_max_ps(max, _mm_movehl_ps(max, max));
    _mm_cvtss_f32(_mm_max_ss(max, _mm_shuffle_ps::<1>(max, max)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn sum_8(x: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let sum = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps::<1>(x));
    let sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    _mm_cvtss_f32(_mm_add_ss(sum, _mm_shuffle_ps::<1>(sum, sum)))
}

bail_stub!(x86_64; pub fn x86_64_fma_softmax_rows_f32(&mut [f32], usize));

submit_routine!(x86_64; SoftmaxRowsF32, SoftmaxRows, "x86_64_fma_softmax_rows_f32",
                x86_64_fma_softmax_rows_f32, isa(X86_64Avx2, X86_64Fma));

// AVX-512 accurate f32 softmax_l2: same arithmetic as the FMA kernel, 64 f32
// (4x zmm of 16) per iteration. Declares avx512f.
// nr=64, 64-byte aligned.
routine_map_reduce_rust!(x86_64;
    f32,
    x86_64_avx512_softmax2_f32_64n,
    64,
    16,
    #[inline(never)]
    fn run(buf: &mut [f32], max: f32) -> f32 {
        assert!(buf.len() % 64 == 0);
        unsafe { x86_64_avx512_softmax2_f32_64n_run(buf, max) }
    },
    op(Softmax2),
    isa(X86_64Avx512f)
);

/// [`exp8`] over 16 lanes.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn exp16(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    unsafe {
        let k = _mm512_cvtps_epi32(_mm512_mul_ps(x, _mm512_set1_ps(1.442_695_04)));
        let kf = _mm512_cvtepi32_ps(k);
        let mut rr = _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693_145_75), x);
        rr = _mm512_fnmadd_ps(kf, _mm512_set1_ps(1.428_606_8e-6), rr);
        let mut q = _mm512_set1_ps(8.297653546e-03);
        q = _mm512_fmadd_ps(q, rr, _mm512_set1_ps(4.191538191e-02));
        q = _mm512_fmadd_ps(q, rr, _mm512_set1_ps(1.666757475e-01));
        q = _mm512_fmadd_ps(q, rr, _mm512_set1_ps(4.999889485e-01));
        q = _mm512_fmadd_ps(q, rr, _mm512_set1_ps(9.999996920e-01));
        q = _mm512_fmadd_ps(q, rr, _mm512_set1_ps(1.000000072e+00));
        let biased = _mm512_max_epi32(
            _mm512_min_epi32(_mm512_add_epi32(k, _mm512_set1_epi32(127)), _mm512_set1_epi32(254)),
            _mm512_set1_epi32(1),
        );
        let scale = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(biased));
        let out = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, _mm512_set1_ps(-103.0))
            | _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, _mm512_set1_ps(0.0));
        _mm512_mask_blend_ps(out, _mm512_mul_ps(q, scale), _mm512_setzero_ps())
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn x86_64_avx512_softmax2_f32_64n_run(buf: &mut [f32], max: f32) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let vm = _mm512_set1_ps(max);
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let p = buf.as_mut_ptr();
        let n = buf.len();
        let mut i = 0;
        while i + 64 <= n {
            let y0 = exp16(_mm512_sub_ps(_mm512_load_ps(p.add(i)), vm));
            let y1 = exp16(_mm512_sub_ps(_mm512_load_ps(p.add(i + 16)), vm));
            let y2 = exp16(_mm512_sub_ps(_mm512_load_ps(p.add(i + 32)), vm));
            let y3 = exp16(_mm512_sub_ps(_mm512_load_ps(p.add(i + 48)), vm));
            _mm512_store_ps(p.add(i), y0);
            _mm512_store_ps(p.add(i + 16), y1);
            _mm512_store_ps(p.add(i + 32), y2);
            _mm512_store_ps(p.add(i + 48), y3);
            a0 = _mm512_add_ps(a0, y0);
            a1 = _mm512_add_ps(a1, y1);
            a2 = _mm512_add_ps(a2, y2);
            a3 = _mm512_add_ps(a3, y3);
            i += 64;
        }
        _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)))
    }
}

/// [`x86_64_fma_softmax_rows_f32`] over 16 lanes.
#[cfg(target_arch = "x86_64")]
pub fn x86_64_avx512_softmax_rows_f32(buf: &mut [f32], row_len: usize) {
    unsafe { softmax_rows_avx512(buf, row_len) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn softmax_rows_avx512(buf: &mut [f32], row_len: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let whole = row_len / 16 * 16;
        let tail = ((1u32 << (row_len - whole)) - 1) as __mmask16;
        let least = _mm512_set1_ps(f32::NEG_INFINITY);
        for row in buf.chunks_exact_mut(row_len) {
            let p = row.as_mut_ptr();
            let last_xs = _mm512_mask_loadu_ps(least, tail, p.add(whole));
            let mut maxs = [last_xs, least, least, least];
            for i in (0..whole).step_by(16) {
                let max = &mut maxs[i / 16 % 4];
                *max = _mm512_max_ps(*max, _mm512_loadu_ps(p.add(i)));
            }
            let max =
                _mm512_max_ps(_mm512_max_ps(maxs[0], maxs[1]), _mm512_max_ps(maxs[2], maxs[3]));
            let max = _mm512_set1_ps(_mm512_reduce_max_ps(max));
            let mut sum = _mm512_setzero_ps();
            for i in (0..whole).step_by(16) {
                let y = exp16(_mm512_sub_ps(_mm512_loadu_ps(p.add(i)), max));
                _mm512_storeu_ps(p.add(i), y);
                sum = _mm512_add_ps(sum, y);
            }
            let last_ys = exp16(_mm512_sub_ps(last_xs, max));
            sum = _mm512_mask_add_ps(sum, tail, sum, last_ys);
            let scale = _mm512_set1_ps(_mm512_reduce_add_ps(sum).recip());
            for i in (0..whole).step_by(16) {
                _mm512_storeu_ps(p.add(i), _mm512_mul_ps(_mm512_loadu_ps(p.add(i)), scale));
            }
            _mm512_mask_storeu_ps(p.add(whole), tail, _mm512_mul_ps(last_ys, scale));
        }
    }
}

bail_stub!(x86_64; pub fn x86_64_avx512_softmax_rows_f32(&mut [f32], usize));

submit_routine!(x86_64; SoftmaxRowsF32, SoftmaxRows, "x86_64_avx512_softmax_rows_f32",
                x86_64_avx512_softmax_rows_f32, isa(X86_64Avx512f));

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use tract_data::itertools::Itertools;

    fn runnable() -> Vec<fn(&mut [f32], usize)> {
        let mut kernels: Vec<fn(&mut [f32], usize)> = vec![];
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            kernels.push(x86_64_fma_softmax_rows_f32);
        }
        if is_x86_feature_detected!("avx512f") {
            kernels.push(x86_64_avx512_softmax_rows_f32);
        }
        kernels
    }

    #[test]
    fn softmax_rows_of_any_length() {
        for (kernel, row_len) in
            runnable().into_iter().cartesian_product((1..=70).chain([512, 519]))
        {
            let xs: Vec<f32> = (0..3 * row_len).map(|i| (i as f32 * 0.37).sin() * 9.).collect();
            let mut found = xs.clone();
            kernel(&mut found, row_len);
            for (xs, found) in xs.chunks(row_len).zip(found.chunks(row_len)) {
                let max = xs.iter().copied().fold(f32::MIN, f32::max);
                let exps: Vec<f64> = xs.iter().map(|x| ((x - max) as f64).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for (exp, found) in exps.iter().zip(found) {
                    let expected = exp / sum;
                    assert!(
                        (*found as f64 - expected).abs() <= expected * 1e-6,
                        "{found} for {expected} in a row of {row_len}"
                    );
                }
            }
        }
    }

    /// Masked values get no weight, and a row with nothing else or with a NaN is all NaN.
    #[test]
    fn softmax_rows_with_masks_and_nans() {
        for (kernel, row_len) in runnable().into_iter().cartesian_product([5, 8, 13, 40]) {
            for hole in 0..row_len {
                let mut xs = vec![1f32; 3 * row_len];
                xs[hole] = f32::NEG_INFINITY;
                xs[row_len..2 * row_len].fill(f32::NEG_INFINITY);
                xs[2 * row_len + hole] = f32::NAN;
                kernel(&mut xs, row_len);
                for (ix, x) in xs[..row_len].iter().enumerate() {
                    let expected = if ix == hole { 0. } else { 1. / (row_len - 1) as f32 };
                    assert!((x - expected).abs() < 1e-6, "{x} for {expected}");
                }
                assert!(xs[row_len..].iter().all(|x| x.is_nan()));
            }
        }
    }
}
