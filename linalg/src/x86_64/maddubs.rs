use tract_data::internal::*;

use crate::WeightType;
use crate::frame::mmm::EagerPackedInput;
use crate::frame::mmm::MMMInputFormat;
use crate::frame::mmm::MMMInputValue;
use crate::frame::mmm::PackedExoticFact;
use crate::frame::mmm::PackedMatrixStorage;
use crate::frame::pack::pack_k_groups;

const R: usize = 8;

/// The sum of two pairs, one of this block and one of the next, fits.
const JOINED: u8 = 0;
/// A pair fits.
const ALONE: u8 = 1;
/// A pair may not fit.
const WIDE: u8 = 2;

/// Panels of 8 i8 rows for VPMADDUBSW, which multiplies them by u8 values and sums the products by
/// pairs in i16.
///
/// Each panel has the layout of [`PackedI8K4`](crate::pack::PackedI8K4), blocks of 4 K for each of
/// its rows, followed by:
/// * 8 i32, for each row 128 times the sum of its values: what packing the other operand offset by
///   128, as u8, adds to the products,
/// * a byte per block, that says which sums of products fit in an i16 whatever the u8 values are:
///   [`JOINED`], [`ALONE`] or [`WIDE`],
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
        pack_k_groups::<4>(t, k_axis, mn_axis, R, panel_bytes, blob.as_bytes_mut(), |panel| {
            let (values, rest) = panel.split_at_mut(self.values_len(k));
            let (biases, kinds) = rest.split_at_mut(R * 4);
            kinds.fill(0);
            let kinds = &mut kinds[..k.div_ceil(4)];
            let sums = if is_x86_feature_detected!("avx2") {
                unsafe { classify_blocks_avx2(values, kinds) }
            } else {
                classify_blocks(values, kinds)
            };
            join_if_worth(kinds);
            for (bias, sum) in biases.chunks_exact_mut(4).zip(sums) {
                bias.copy_from_slice(&sum.wrapping_mul(128).to_ne_bytes());
            }
        })?;
        Ok(Box::new(EagerPackedInput {
            fact: PackedExoticFact { format: Box::new(self.clone()), mn: mn.to_dim(), k },
            packed: blob.into(),
            panel_bytes,
            mn,
        }))
    }
}

/// The most that the positive values of a pair, and the negative ones, can sum to: 255 * 128 fits
/// in an i16.
const BOUND: i16 = 128;

/// Sets the kind of each block of `values`. Returns the sums of the rows.
#[target_feature(enable = "avx2")]
fn classify_blocks_avx2(values: &[u8], kinds: &mut [u8]) -> [i32; R] {
    use std::arch::x86_64::*;
    let (zero, one, bound) =
        (_mm256_setzero_si256(), _mm256_set1_epi8(1), _mm256_set1_epi16(BOUND));
    let over = |positive, negative| {
        let over = _mm256_cmpgt_epi16(_mm256_max_epi16(positive, negative), bound);
        _mm256_testz_si256(over, over) == 0
    };
    let mut sums = zero;
    let mut next = (_mm256_set1_epi16(BOUND + 1), zero);
    for (block, kind) in values.as_chunks::<{ R * 4 }>().0.iter().zip(kinds).rev() {
        let block = unsafe { _mm256_loadu_si256(block.as_ptr() as *const __m256i) };
        let positive = _mm256_maddubs_epi16(_mm256_max_epi8(block, zero), one);
        let negative = _mm256_maddubs_epi16(_mm256_abs_epi8(_mm256_min_epi8(block, zero)), one);
        *kind = if over(positive, negative) {
            WIDE
        } else if over(_mm256_add_epi16(positive, next.0), _mm256_add_epi16(negative, next.1)) {
            ALONE
        } else {
            JOINED
        };
        next = (positive, negative);
        let pairs = _mm256_sub_epi16(positive, negative);
        sums = _mm256_add_epi32(sums, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
    }
    unsafe { std::mem::transmute(sums) }
}

fn classify_blocks(values: &[u8], kinds: &mut [u8]) -> [i32; R] {
    let mut sums = [0i32; R];
    let mut next = ([BOUND + 1; R * 2], [0; R * 2]);
    for (block, kind) in values.as_chunks::<{ R * 4 }>().0.iter().zip(kinds).rev() {
        let pairs = |of: fn(i16) -> i16| -> [i16; R * 2] {
            std::array::from_fn(|i| {
                of(block[2 * i] as i8 as i16) + of(block[2 * i + 1] as i8 as i16)
            })
        };
        let (positive, negative) = (pairs(|v| v.max(0)), pairs(|v| -v.min(0)));
        let over = |i: usize, next: &([i16; R * 2], [i16; R * 2])| {
            (positive[i] + next.0[i]).max(negative[i] + next.1[i]) > BOUND
        };
        *kind = if (0..R * 2).any(|i| over(i, &([0; R * 2], [0; R * 2]))) {
            WIDE
        } else if (0..R * 2).any(|i| over(i, &next)) {
            ALONE
        } else {
            JOINED
        };
        next = (positive, negative);
        for i in 0..R * 2 {
            sums[i / 2] = sums[i / 2].wrapping_add((positive[i] - negative[i]) as i32);
        }
    }
    sums
}

/// Joins no block if more than one out of eight can not be: the kernel would mispredict too many
/// branches.
fn join_if_worth(kinds: &mut [u8]) {
    let joined = kinds.iter().filter(|kind| **kind == JOINED).count();
    if (kinds.len() - joined).saturating_sub(1) > kinds.len() / 8 {
        kinds.iter_mut().for_each(|kind| *kind = (*kind).max(ALONE));
    }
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

    fn classify(values: &[i8]) -> Vec<u8> {
        let values: Vec<u8> = values.iter().map(|value| *value as u8).collect();
        let blocks = values.len() / (R * 4);
        let (mut kinds, mut kinds_avx2) = (vec![9; blocks], vec![9; blocks]);
        let sums = classify_blocks(&values, &mut kinds);
        if is_x86_feature_detected!("avx2") {
            assert_eq!(unsafe { classify_blocks_avx2(&values, &mut kinds_avx2) }, sums);
            assert_eq!(kinds, kinds_avx2);
        }
        for (row, sum) in sums.iter().enumerate() {
            let blocks = values.chunks_exact(R * 4);
            let values = blocks.flat_map(|block| &block[row * 4..][..4]);
            assert_eq!(*sum, values.map(|value| *value as i8 as i32).sum::<i32>());
        }
        kinds
    }

    #[test]
    fn blocks_are_the_same_with_avx2() {
        let mut state = 1u32;
        for bits in 0..8 {
            let values: Vec<i8> = (0..R * 4 * 500)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state >> 24) as i8 >> bits
                })
                .collect();
            classify(&values);
        }
    }

    #[test]
    fn blocks_at_the_bound() {
        let kinds = |rows: &[[i8; 4]]| {
            let mut values = vec![0i8; R * 4 * rows.len()];
            for (block, row) in values.chunks_exact_mut(R * 4).zip(rows) {
                block[12..16].copy_from_slice(row);
            }
            classify(&values)
        };
        assert_eq!(kinds(&[[0; 4]]), [ALONE]);
        assert_eq!(kinds(&[[0; 4], [0; 4], [0; 4]]), [JOINED, JOINED, ALONE]);
        assert_eq!(kinds(&[[127, 1, 0, 0], [0; 4]]), [JOINED, ALONE]);
        assert_eq!(kinds(&[[127, 2, 0, 0], [0; 4]]), [WIDE, ALONE]);
        assert_eq!(kinds(&[[0, 0, -128, 127], [0; 4]]), [JOINED, ALONE]);
        assert_eq!(kinds(&[[0, 0, -128, -1], [0; 4]]), [WIDE, ALONE]);
        assert_eq!(kinds(&[[64, -64, 0, 0], [64, -64, 0, 0]]), [JOINED, ALONE]);
        assert_eq!(kinds(&[[64, -64, 0, 0], [64, -65, 0, 0]]), [ALONE, ALONE]);
        assert_eq!(kinds(&[[64, 0, 0, 0], [0, 65, 0, 0]]), [ALONE, ALONE]);
        assert_eq!(kinds(&[[64, 0, 0, 0], [0, 0, 65, 0]]), [JOINED, ALONE]);
    }
}
