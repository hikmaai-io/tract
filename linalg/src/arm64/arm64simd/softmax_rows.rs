/// `exp(x)` for `x <= 0`, zero from -88 down, where it leaves the normal numbers.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn simplex_exp_ps(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    unsafe {
        use std::arch::aarch64::*;
        // Adding the shifter rounds to an integer and leaves its biased exponent in the low bits.
        let shifter = vdupq_n_f32(12582912.0 + 127.0);
        let x = vmaxq_f32(x, vdupq_n_f32(-88.0));
        let k = vaddq_f32(vmulq_f32(x, vdupq_n_f32(1.442_695_04)), shifter);
        let kf = vsubq_f32(k, shifter);
        let mut rr = vfmsq_f32(x, kf, vdupq_n_f32(0.693_145_75));
        rr = vfmsq_f32(rr, kf, vdupq_n_f32(1.428_606_8e-6));
        let mut q = vdupq_n_f32(8.297653546e-03);
        q = vfmaq_f32(vdupq_n_f32(4.191538191e-02), q, rr);
        q = vfmaq_f32(vdupq_n_f32(1.666757475e-01), q, rr);
        q = vfmaq_f32(vdupq_n_f32(4.999889485e-01), q, rr);
        q = vfmaq_f32(vdupq_n_f32(9.999996920e-01), q, rr);
        q = vfmaq_f32(vdupq_n_f32(1.000000072e+00), q, rr);
        vmulq_f32(q, vreinterpretq_f32_s32(vshlq_n_s32::<23>(vreinterpretq_s32_f32(k))))
    }
}

/// The largest of `len` values.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn max_of(p: *const f32, len: usize) -> f32 {
    unsafe {
        use std::arch::aarch64::*;
        let mut max = [vdupq_n_f32(f32::NEG_INFINITY); 4];
        let mut i = 0;
        while i + 16 <= len {
            for (j, max) in max.iter_mut().enumerate() {
                *max = vmaxq_f32(*max, vld1q_f32(p.add(i + 4 * j)));
            }
            i += 16;
        }
        while i + 4 <= len {
            max[0] = vmaxq_f32(max[0], vld1q_f32(p.add(i)));
            i += 4;
        }
        while i < len {
            max[0] = vmaxq_f32(max[0], vld1q_dup_f32(p.add(i)));
            i += 1;
        }
        let max = vmaxq_f32(vmaxq_f32(max[0], max[1]), vmaxq_f32(max[2], max[3]));
        vmaxvq_f32(max)
    }
}

/// `exp(x - max)` in place over `len` values, a multiple of four, and their sum by lane.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn exp_sum(
    p: *mut f32,
    len: usize,
    max: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    unsafe {
        use std::arch::aarch64::*;
        let mut sum = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 16 <= len {
            let mut ys = [max; 4];
            for (j, y) in ys.iter_mut().enumerate() {
                *y = simplex_exp_ps(vsubq_f32(vld1q_f32(p.add(i + 4 * j)), max));
            }
            for (j, y) in ys.into_iter().enumerate() {
                vst1q_f32(p.add(i + 4 * j), y);
                sum = vaddq_f32(sum, y);
            }
            i += 16;
        }
        while i < len {
            let y = simplex_exp_ps(vsubq_f32(vld1q_f32(p.add(i)), max));
            vst1q_f32(p.add(i), y);
            sum = vaddq_f32(sum, y);
            i += 4;
        }
        sum
    }
}

/// Masks of four lanes: read at `8 - n` it keeps the first `n` lanes, at `n` the last `n`.
#[cfg(target_arch = "aarch64")]
const LANES: [u32; 12] = [0, 0, 0, 0, !0, !0, !0, !0, 0, 0, 0, 0];

/// Rows whose length is not a multiple of four, summed in the order of the per-row `Softmax2`:
/// the lanes before the first aligned vector, the aligned vectors, then the lanes after them.
/// Both ends are computed from the four values at that end of the row, before the vectors they
/// overlap are written.
#[cfg(target_arch = "aarch64")]
unsafe fn softmax_rows_odd_f32(buf: &mut [f32], row_len: usize) {
    use std::arch::aarch64::*;
    unsafe {
        let lanes = |x: float32x4_t, from: usize| {
            let mask = vld1q_u32(LANES.as_ptr().add(from));
            vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(x), mask))
        };
        for row in buf.chunks_exact_mut(row_len) {
            let p = row.as_mut_ptr();
            let max = vdupq_n_f32(max_of(p, row_len));
            let head = p.align_offset(16).min(row_len);
            let sum = if row_len < 4 {
                let mut xs = [f32::NEG_INFINITY; 4];
                xs[..row_len].copy_from_slice(row);
                let ys = simplex_exp_ps(vsubq_f32(vld1q_f32(xs.as_ptr()), max));
                vst1q_f32(xs.as_mut_ptr(), ys);
                row.copy_from_slice(&xs[..row_len]);
                vaddvq_f32(lanes(ys, 8 - head)) + vaddvq_f32(lanes(ys, 4 - head))
            } else {
                let tail = (row_len - head) % 4;
                let last = p.add(row_len - 4);
                let first_ys = simplex_exp_ps(vsubq_f32(vld1q_f32(p), max));
                let last_ys = simplex_exp_ps(vsubq_f32(vld1q_f32(last), max));
                let mut sum = vaddvq_f32(lanes(first_ys, 8 - head));
                sum += vaddvq_f32(exp_sum(p.add(head), row_len - head - tail, max));
                let last_lanes = lanes(last_ys, tail);
                sum += vaddvq_f32(vextq_f32::<1>(last_lanes, last_lanes));
                vst1q_f32(p, first_ys);
                vst1q_f32(last, last_ys);
                sum
            };
            let scale = sum.recip();
            row.iter_mut().for_each(|x| *x *= scale);
        }
    }
}

/// Softmax in place over each `row_len` row of `buf`, `row_len` non-zero: per row, the row max,
/// `exp(x - max)`, summed in the order of the generic `Softmax2` kernel's NEON path, then a
/// multiply by `1 / sum`; a row holding a NaN comes out all NaN, as through the per-row kernels.
/// Rows under 64 values go in pairs, so that two exp chains overlap.
#[cfg(target_arch = "aarch64")]
pub fn softmax_rows_f32(buf: &mut [f32], row_len: usize) {
    use std::arch::aarch64::*;
    debug_assert!(row_len > 0);
    if row_len % 4 != 0 {
        unsafe { softmax_rows_odd_f32(buf, row_len) };
        return;
    }

    let num_rows = buf.len() / row_len;
    let mut row_idx = 0;

    while row_len < 64 && row_idx + 1 < num_rows {
        unsafe {
            let p1 = buf.as_mut_ptr().add(row_idx * row_len);
            let p2 = buf.as_mut_ptr().add((row_idx + 1) * row_len);

            let mut vmax1a = vdupq_n_f32(f32::NEG_INFINITY);
            let mut vmax1b = vdupq_n_f32(f32::NEG_INFINITY);
            let mut vmax2a = vdupq_n_f32(f32::NEG_INFINITY);
            let mut vmax2b = vdupq_n_f32(f32::NEG_INFINITY);
            let mut i = 0;
            while i + 8 <= row_len {
                vmax1a = vmaxq_f32(vmax1a, vld1q_f32(p1.add(i)));
                vmax1b = vmaxq_f32(vmax1b, vld1q_f32(p1.add(i + 4)));
                vmax2a = vmaxq_f32(vmax2a, vld1q_f32(p2.add(i)));
                vmax2b = vmaxq_f32(vmax2b, vld1q_f32(p2.add(i + 4)));
                i += 8;
            }
            while i < row_len {
                vmax1a = vmaxq_f32(vmax1a, vld1q_f32(p1.add(i)));
                vmax2a = vmaxq_f32(vmax2a, vld1q_f32(p2.add(i)));
                i += 4;
            }
            let m1 = vdupq_n_f32(vmaxvq_f32(vmaxq_f32(vmax1a, vmax1b)));
            let m2 = vdupq_n_f32(vmaxvq_f32(vmaxq_f32(vmax2a, vmax2b)));

            let mut vsum1 = vdupq_n_f32(0.0);
            let mut vsum2 = vdupq_n_f32(0.0);
            i = 0;
            while i + 4 <= row_len {
                let y1 = simplex_exp_ps(vsubq_f32(vld1q_f32(p1.add(i)), m1));
                let y2 = simplex_exp_ps(vsubq_f32(vld1q_f32(p2.add(i)), m2));
                vst1q_f32(p1.add(i), y1);
                vst1q_f32(p2.add(i), y2);
                vsum1 = vaddq_f32(vsum1, y1);
                vsum2 = vaddq_f32(vsum2, y2);
                i += 4;
            }
            let r1 = vdupq_n_f32(1.0 / vaddvq_f32(vsum1));
            let r2 = vdupq_n_f32(1.0 / vaddvq_f32(vsum2));

            i = 0;
            while i + 8 <= row_len {
                vst1q_f32(p1.add(i), vmulq_f32(vld1q_f32(p1.add(i)), r1));
                vst1q_f32(p1.add(i + 4), vmulq_f32(vld1q_f32(p1.add(i + 4)), r1));
                vst1q_f32(p2.add(i), vmulq_f32(vld1q_f32(p2.add(i)), r2));
                vst1q_f32(p2.add(i + 4), vmulq_f32(vld1q_f32(p2.add(i + 4)), r2));
                i += 8;
            }
            while i < row_len {
                vst1q_f32(p1.add(i), vmulq_f32(vld1q_f32(p1.add(i)), r1));
                vst1q_f32(p2.add(i), vmulq_f32(vld1q_f32(p2.add(i)), r2));
                i += 4;
            }
        }
        row_idx += 2;
    }

    for row in buf[row_idx * row_len..].chunks_exact_mut(row_len) {
        unsafe {
            let p = row.as_mut_ptr();
            let max = vdupq_n_f32(max_of(p, row_len));
            let scale = 1.0 / vaddvq_f32(exp_sum(p, row_len, max));
            row.iter_mut().for_each(|x| *x *= scale);
        }
    }
}

bail_stub!(aarch64; pub fn softmax_rows_f32(&mut [f32], usize));

submit_routine!(aarch64; SoftmaxRowsF32, SoftmaxRows, "arm64simd_softmax_rows_f32", softmax_rows_f32);

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::routines::Func;

    /// The per-row kernels the softmax op runs without this one.
    fn per_row(buf: &mut [f32], row_len: usize) {
        let max = Func::ReduceMax.reduce_f32().unwrap();
        let exp_sum = Func::Softmax2.map_reduce_f32().unwrap();
        let scale = Func::MulByScalar.ew_f32_param().unwrap();
        for row in buf.chunks_mut(row_len) {
            let m = max.run(row).unwrap();
            let s = exp_sum.run_with_params(row, m).unwrap();
            scale.run_with_params(row, s.recip()).unwrap();
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn matches_the_per_row_kernels_bit_for_bit() {
        for row_len in (4..=128).step_by(4) {
            for rows in [1usize, 2, 3, 5, 7, 8, 9, 15, 16, 17] {
                let base: Vec<f32> =
                    (0..rows * row_len).map(|i| ((i as f32) * 0.37).sin() * 6.0).collect();
                let mut want = base.clone();
                per_row(&mut want, row_len);
                let mut got = base.clone();
                softmax_rows_f32(&mut got, row_len);
                assert_eq!(bits(&got), bits(&want), "rows={rows} row_len={row_len}");
            }
        }
    }

    /// NaN, a fully masked row and an infinite logit come out as through the per-row kernels.
    #[test]
    fn edge_rows_match_the_per_row_kernels() {
        let row_len = 12;
        let mut base: Vec<f32> = (0..4 * row_len).map(|i| (i as f32 * 0.21).cos()).collect();
        base[3] = f32::NAN;
        base[row_len..2 * row_len].fill(f32::NEG_INFINITY);
        base[2 * row_len + 5] = f32::INFINITY;
        base[3 * row_len + 2..][..5].fill(f32::NEG_INFINITY);
        let mut want = base.clone();
        per_row(&mut want, row_len);
        let mut got = base.clone();
        softmax_rows_f32(&mut got, row_len);
        assert!(got[..row_len].iter().all(|x| x.is_nan()));
        for r in 1..4 {
            let (g, w) = (&got[r * row_len..][..row_len], &want[r * row_len..][..row_len]);
            assert!(
                g.iter()
                    .zip(w)
                    .all(|(g, w)| g.to_bits() == w.to_bits() || g.is_nan() && w.is_nan()),
                "row {r}: {g:?} vs {w:?}"
            );
        }
    }

    #[test]
    fn odd_row_lengths_match_the_per_row_kernels() {
        for row_len in [1usize, 2, 3, 5, 6, 7, 13, 17, 57, 63, 519, 1081] {
            for rows in [1usize, 2, 3, 5] {
                let base: Vec<f32> =
                    (0..rows * row_len).map(|i| ((i as f32) * 0.37).sin() * 6.0).collect();
                let mut want = base.clone();
                per_row(&mut want, row_len);
                let mut got = base.clone();
                softmax_rows_f32(&mut got, row_len);
                assert_eq!(bits(&got), bits(&want), "rows={rows} row_len={row_len}");
            }
        }
    }

    #[test]
    fn registered_as_this_hosts_row_softmax() {
        assert!(crate::routines::softmax_rows_f32().is_some());
    }
}
