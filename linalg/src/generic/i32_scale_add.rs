/// See [`I32ScaleAddF32`](crate::routines::I32ScaleAddF32).
#[inline(always)]
pub fn i32_scale_add(values: &mut [f32], scale: f32, others: &[f32]) {
    values.iter_mut().zip(others).for_each(|(x, y)| *x = x.to_bits() as i32 as f32 * scale + y);
}

submit_routine!(I32ScaleAddF32, I32ScaleAdd, "generic", i32_scale_add);

#[cfg(test)]
pub(crate) mod tests {
    use crate::routines::I32ScaleAddF32;

    pub fn check(kernel: I32ScaleAddF32) {
        let values = |ix: usize| (ix as i32).wrapping_mul(1_234_567_891) >> (ix % 31);
        let ints: Vec<f32> = (0..5000).map(|ix| f32::from_bits(values(ix) as u32)).collect();
        let others: Vec<f32> = (0..5000).map(|ix| (ix as f32 - 2500.) * 1.7).collect();
        for len in (0..100).chain([4096, 4999]) {
            for start in [0, 1] {
                let mut found = ints[start..][..len].to_vec();
                kernel(&mut found, 0.0123, &others[..len]);
                for (ix, found) in found.iter().enumerate() {
                    let scaled = values(start + ix) as f32 * 0.0123;
                    assert_eq!(found.to_bits(), (scaled + others[ix]).to_bits(), "{ix} of {len}");
                }
            }
        }
    }

    #[test]
    fn generic() {
        check(super::i32_scale_add);
    }
}
