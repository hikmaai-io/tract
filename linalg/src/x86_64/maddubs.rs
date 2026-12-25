use tract_data::internal::*;

use crate::WeightType;
use crate::frame::mmm::EagerPackedInput;
use crate::frame::mmm::MMMInputFormat;
use crate::frame::mmm::MMMInputValue;
use crate::frame::mmm::PackedExoticFact;
use crate::frame::mmm::PackedMatrixStorage;
use crate::frame::pack::pack_k_groups;

const R: usize = 8;

/// Panels of 8 i8 rows for VPMADDUBSW, which multiplies them by u8 values and sums the products by
/// pairs in i16.
///
/// Each panel has the layout of [`PackedI8K4`](crate::pack::PackedI8K4), blocks of 4 K for each of
/// its rows, followed by:
/// * 8 i32, for each row 128 times the sum of its values in the blocks that are not wide: what
///   offsetting the other operand from i8 to u8 adds to the products,
/// * a byte per block, not zero if the block is wide: a pair of its values can overflow an i16,
/// * zeros up to a multiple of 32 bytes.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct PackedI8K4Maddubs;

impl PackedI8K4Maddubs {
    fn values_len(&self, k: usize) -> usize {
        k.next_multiple_of(4) * R
    }

    pub fn single_panel_len(&self, k: usize) -> usize {
        (self.values_len(k) + R * 4 + k.div_ceil(4)).next_multiple_of(32)
    }

    pub fn pack_view(
        &self,
        t: &TensorView,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<Box<dyn MMMInputValue>> {
        ensure!(k_axis != mn_axis, "k_axis and mn_axis must differ (both are {k_axis})");
        let k = t.shape()[k_axis];
        let mn = t.shape()[mn_axis];
        let panel_bytes = self.single_panel_len(k);
        let len = mn.div_ceil(R) * panel_bytes;
        let mut blob = unsafe { Blob::new_for_size_and_align(len, 32) };
        pack_k_groups::<4>(t, k_axis, mn_axis, R, panel_bytes, blob.as_bytes_mut(), |_| ())?;
        for panel in blob.as_bytes_mut().chunks_exact_mut(panel_bytes) {
            let (values, rest) = panel.split_at_mut(self.values_len(k));
            let (biases, wide) = rest.split_at_mut(R * 4);
            wide.fill(0);
            let sums = if is_x86_feature_detected!("avx2") {
                unsafe { mark_wide_blocks_avx2(values, wide) }
            } else {
                mark_wide_blocks(values, wide)
            };
            for (bias, sum) in biases.chunks_exact_mut(4).zip(sums) {
                bias.copy_from_slice(&(128 * sum).to_ne_bytes());
            }
        }
        Ok(Box::new(EagerPackedInput {
            fact: PackedExoticFact { format: Box::new(self.clone()), mn: mn.to_dim(), k },
            packed: blob.into(),
            panel_bytes,
            mn,
        }))
    }
}

/// Sets the byte in `wide` of each wide block of `values`. Returns the sums of the rows over the
/// others.
#[target_feature(enable = "avx2")]
fn mark_wide_blocks_avx2(values: &[u8], wide: &mut [u8]) -> [i32; R] {
    use std::arch::x86_64::*;
    let mut sums = _mm256_setzero_si256();
    for (block, wide) in values.as_chunks::<{ R * 4 }>().0.iter().zip(wide) {
        let block = unsafe { _mm256_loadu_si256(block.as_ptr() as *const __m256i) };
        let pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), block);
        let over = _mm256_cmpgt_epi16(_mm256_abs_epi16(pairs), _mm256_set1_epi16(128));
        *wide = (_mm256_testz_si256(over, over) == 0) as u8;
        if *wide == 0 {
            sums = _mm256_add_epi32(sums, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
        }
    }
    unsafe { std::mem::transmute(sums) }
}

fn mark_wide_blocks(values: &[u8], wide: &mut [u8]) -> [i32; R] {
    let mut sums = [0i32; R];
    for (block, wide) in values.as_chunks::<{ R * 4 }>().0.iter().zip(wide) {
        let pairs: [i16; R * 2] =
            std::array::from_fn(|i| block[2 * i] as i8 as i16 + block[2 * i + 1] as i8 as i16);
        *wide = pairs.iter().any(|pair| pair.abs() > 128) as u8;
        if *wide == 0 {
            for (sum, pairs) in sums.iter_mut().zip(pairs.as_chunks::<2>().0) {
                *sum += pairs[0] as i32 + pairs[1] as i32;
            }
        }
    }
    sums
}

impl std::fmt::Display for PackedI8K4Maddubs {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "I8K4Maddubs[{R}]")
    }
}

impl MMMInputFormat for PackedI8K4Maddubs {
    fn prepare_tensor(&self, t: &Tensor, k_axis: usize, mn_axis: usize) -> TractResult<Tensor> {
        Ok(PackedMatrixStorage::new(self.prepare_one(t, k_axis, mn_axis)?)
            .into_tensor(t.datum_type()))
    }

    fn prepare_one_view(
        &self,
        t: &TensorView,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<Box<dyn MMMInputValue>> {
        self.pack_view(t, k_axis, mn_axis)
    }

    fn precursor(&self) -> WeightType {
        WeightType::Plain(i8::datum_type())
    }

    fn r(&self) -> usize {
        R
    }

    fn k_alignment(&self) -> usize {
        4
    }

    fn mem_size(&self, k: TDim, mn: TDim) -> TDim {
        mn.divceil(R) * self.single_panel_len(k.to_usize().unwrap_or(0))
    }

    fn extract_at_mn_f16(&self, _: &EagerPackedInput, _: usize, _: &mut [f16]) -> TractResult<()> {
        bail!("no f16 extract")
    }

    fn extract_at_mn_f32(&self, _: &EagerPackedInput, _: usize, _: &mut [f32]) -> TractResult<()> {
        bail!("no f32 extract")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_blocks_are_the_same_with_avx2() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let values: Vec<u8> = (0..R * 4 * 500)
            .map(|i| if i / 32 % 3 == 0 { i * 37 / 8 } else { i * 7 % 129 + 192 } as u8)
            .collect();
        let (mut wide, mut wide_avx2) = (vec![0; 500], vec![0; 500]);
        let sums = mark_wide_blocks(&values, &mut wide);
        assert_eq!(unsafe { mark_wide_blocks_avx2(&values, &mut wide_avx2) }, sums);
        assert_eq!(wide, wide_avx2);
        assert!(wide.contains(&0) && wide.contains(&1));
    }
}
