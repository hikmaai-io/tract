/// See [`SumBytes`](crate::routines::SumBytes).
pub fn sum_bytes(bytes: &[u8], mask: u8) -> u32 {
    bytes.iter().fold(0, |sum: u32, byte| sum.wrapping_add((byte ^ mask) as u32))
}

submit_routine!(SumBytes, SumBytes, "generic", sum_bytes);

#[cfg(test)]
pub(crate) mod tests {
    use crate::routines::SumBytes;

    pub fn check(kernel: SumBytes) {
        let bytes: Vec<u8> = (0..70_000).map(|i| (i * 31 + i / 7) as u8).collect();
        let all = vec![255u8; 70_000];
        for len in (0..300).chain([4095, 8192, 69_999]) {
            for start in [0, 1] {
                for bytes in [&bytes[start..][..len], &all[start..][..len]] {
                    for mask in [0, 128] {
                        let expected: u32 = bytes.iter().map(|b| (b ^ mask) as u32).sum();
                        assert_eq!(kernel(bytes, mask), expected, "len {len} mask {mask}");
                    }
                }
            }
        }
    }

    #[test]
    fn generic() {
        check(super::sum_bytes);
    }
}
