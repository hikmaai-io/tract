/// Operands at any alignment: a row of `b` is read where it is, whatever the offset of `a`.
macro_rules! avx_unicast_f32 {
    ($ker:ident, $op:ident, |$a:ident, $b:ident| $expr:expr) => {
        routine_unicast_rust!(x86_64;
            f32,
            $ker,
            8,
            1,
            fn run(a: &mut [f32], b: &[f32]) {
                #[target_feature(enable = "avx")]
                unsafe fn run_avx(a: &mut [f32], b: &[f32]) {
                    a.iter_mut().zip(b).for_each(|($a, $b)| *$a = $expr)
                }
                debug_assert!(a.len() == b.len());
                debug_assert!(a.len() % Self::nr() == 0);
                unsafe { run_avx(a, b) }
            },
            op($op),
            isa(X86_64Avx)
        );
    };
}

avx_unicast_f32!(x86_64_avx_f32_unicast_add_8n, Add, |a, b| *a + *b);
avx_unicast_f32!(x86_64_avx_f32_unicast_mul_8n, Mul, |a, b| *a * *b);
avx_unicast_f32!(x86_64_avx_f32_unicast_sub_8n, Sub, |a, b| *a - *b);
avx_unicast_f32!(x86_64_avx_f32_unicast_subf_8n, SubF, |a, b| *b - *a);
