#[cfg(target_arch = "x86_64")]
pub fn avx2_i32_scale_add(values: &mut [f32], scale: f32, others: &[f32]) {
    #[target_feature(enable = "avx2")]
    fn run(values: &mut [f32], scale: f32, others: &[f32]) {
        crate::generic::i32_scale_add::i32_scale_add(values, scale, others)
    }
    unsafe { run(values, scale, others) }
}

bail_stub!(x86_64; pub fn avx2_i32_scale_add(&mut [f32], f32, &[f32]));

submit_routine!(x86_64; I32ScaleAddF32, I32ScaleAdd, "avx2_i32_scale_add", avx2_i32_scale_add,
    isa(X86_64Avx2));

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    #[test]
    fn avx2() {
        if is_x86_feature_detected!("avx2") {
            crate::generic::i32_scale_add::tests::check(super::avx2_i32_scale_add);
        }
    }
}
