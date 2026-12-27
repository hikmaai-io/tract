use std::arch::x86_64::*;

use tract_data::internal::*;

use crate::WeightType;
use crate::frame::mmm::EagerPackedInput;
use crate::frame::mmm::MMMInputFormat;
use crate::frame::mmm::MMMInputValue;
use crate::frame::mmm::PackedExoticFact;
use crate::frame::mmm::PackedMatrixStorage;
use crate::frame::pack::pack_k_groups;

const R: usize = 8;

/// The most that the positive values of a pair, and the negative ones, can sum to over a group:
/// 255 * 128 fits in an i16.
const BOUND: u8 = 128;
/// The most blocks in a group.
const GROUP: usize = 3;
/// How many groups wait at once for a block that fits them.
const OPEN: usize = 8;
/// The bytes of a block, 4 K for each row, and of the matching one in a panel of the other operand.
const BLOCK: usize = R * 4;

/// Panels of 8 i8 rows for VPMADDUBSW, which multiplies u8 values by i8 ones and sums the products
/// by pairs in i16. The other operand is offset by 128, as u8.
///
/// The blocks of each panel, 4 K for each of its rows, are not in the order of K but by groups whose
/// products can be summed in i16, whatever the other operand is: groups of 3 blocks, of 2, then
/// single blocks, then turned ones, where a pair of products may not even fit alone.
///
/// The products of a turned block are the ones of the magnitudes of its values by the i8 values of
/// the other operand, whose bits are flipped where the value is negative. A pair of these products
/// always fits, from -128 * 256 to 127 * 256. As `!b == -b - 1`, they lack the magnitude of each
/// negative value.
///
/// The blocks come after:
/// * 8 i32, for each row what to subtract from the sum of the products: 128 times its values that
///   are not in turned blocks, minus the magnitudes of the negative ones that are,
/// * 4 u32, the number of groups of each sort,
/// * a u32 per block, the offset in bytes of the block of the same K in a panel of the other
///   operand, [`PackedI8K4`](crate::pack::PackedI8K4) of 8 columns,
/// * zeros up to a multiple of 32 bytes.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct PackedI8K4Maddubs;

impl PackedI8K4Maddubs {
    fn values_len(&self, k: usize) -> usize {
        k.next_multiple_of(4) * R
    }

    pub fn single_panel_len(&self, k: usize) -> usize {
        (R * 4 + 4 * 4 + k.div_ceil(4) * 4).next_multiple_of(BLOCK) + self.values_len(k)
    }

    pub fn pack_view(
        &self,
        t: &TensorView,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<Box<dyn MMMInputValue>> {
        ensure!(k_axis != mn_axis, "k_axis and mn_axis must differ (both are {k_axis})");
        ensure!(is_x86_feature_detected!("avx2"), "{self} needs AVX2");
        let k = t.shape()[k_axis];
        let mn = t.shape()[mn_axis];
        ensure!(u32::try_from(self.values_len(k)).is_ok(), "k is too large ({k})");
        let panel_bytes = self.single_panel_len(k);
        let len = mn.div_ceil(R) * panel_bytes;
        let mut blob = unsafe { Blob::new_for_size_and_align(len, 32) };
        pack_k_groups::<4>(
            t,
            k_axis,
            mn_axis,
            R,
            R,
            panel_bytes,
            blob.as_bytes_mut(),
            |panel| unsafe { group_blocks(panel, self.values_len(k)) },
        )?;
        Ok(Box::new(EagerPackedInput {
            fact: PackedExoticFact { format: Box::new(self.clone()), mn: mn.to_dim(), k },
            packed: blob.into(),
            panel_bytes,
            mn,
        }))
    }
}

/// The blocks of a panel by sort: groups of 3, groups of 2, single ones, and turned ones.
struct Sorts {
    blocks: Vec<u32>,
    capacity: usize,
    lens: [usize; 4],
}

impl Sorts {
    fn push(&mut self, sort: usize, blocks: &[u32]) {
        let end = sort * self.capacity + self.lens[sort];
        self.blocks[end..][..blocks.len()].copy_from_slice(blocks);
        self.lens[sort] += blocks.len();
    }

    fn push_group(&mut self, group: &Group) {
        self.push(GROUP - group.len, &group.blocks[..group.len]);
    }
}

/// A group that a block fitting it can still enter.
#[derive(Clone, Copy)]
struct Group {
    sums: __m256i,
    blocks: [u32; GROUP],
    len: usize,
}

/// Orders by groups the blocks at the start of `panel`, `values_len` bytes in the order of K, and
/// moves them after what comes first in the panel. A block enters the oldest of the open groups that
/// it fits in.
#[target_feature(enable = "avx2")]
fn group_blocks(panel: &mut [u8], values_len: usize) {
    let blocks = panel[..values_len].as_chunks::<BLOCK>().0.to_vec();
    let capacity = blocks.len();
    let mut sorts = Sorts { blocks: vec![0; capacity * 4], capacity, lens: [0; 4] };
    let zero = _mm256_setzero_si256();
    let mut open = [Group { sums: zero, blocks: [0; GROUP], len: 0 }; OPEN];
    let mut opened = 0;
    let mut biases = zero;
    'blocks: for (ix, block) in blocks.iter().enumerate() {
        let ix = ix as u32;
        let block = unsafe { _mm256_loadu_si256(block.as_ptr() as *const __m256i) };
        let (positives, negatives) = sum_pairs(block);
        let sums = _mm256_packus_epi16(positives, negatives);
        if !fits(sums) {
            let missing = _mm256_madd_epi16(negatives, _mm256_set1_epi16(1));
            biases = _mm256_sub_epi32(biases, missing);
            sorts.push(GROUP, &[ix]);
            continue;
        }
        let pairs = _mm256_sub_epi16(positives, negatives);
        biases = _mm256_add_epi32(biases, _mm256_madd_epi16(pairs, _mm256_set1_epi16(128)));
        for (i, group) in open[..opened].iter_mut().enumerate() {
            let with = _mm256_adds_epu8(group.sums, sums);
            if fits(with) {
                group.sums = with;
                group.blocks[group.len] = ix;
                group.len += 1;
                if group.len == GROUP {
                    sorts.push(0, &group.blocks);
                    open[i..opened].rotate_left(1);
                    opened -= 1;
                }
                continue 'blocks;
            }
        }
        if opened == OPEN {
            sorts.push_group(&open[0]);
            open.rotate_left(1);
            opened -= 1;
        }
        open[opened] = Group { sums, blocks: [ix, 0, 0], len: 1 };
        opened += 1;
    }
    for group in &open[..opened] {
        sorts.push_group(group);
    }

    let (header, values) = panel.split_at_mut(panel.len() - values_len);
    let (bias_bytes, rest) = header.split_at_mut(R * 4);
    let bias_bytes = bias_bytes.as_mut_ptr() as *mut __m256i;
    unsafe { _mm256_storeu_si256(bias_bytes, biases) };
    rest.fill(0);
    let (counts, offsets) = rest.split_at_mut(4 * 4);
    let mut slots = values.as_chunks_mut().0.iter_mut().zip(offsets.as_chunks_mut().0);
    for (sort, count) in counts.as_chunks_mut().0.iter_mut().enumerate() {
        let len = sorts.lens[sort];
        *count = ((len / [3, 2, 1, 1][sort]) as u32).to_ne_bytes();
        for (ix, (value, offset)) in sorts.blocks[sort * capacity..][..len].iter().zip(&mut slots) {
            *value = blocks[*ix as usize];
            *offset = (*ix * BLOCK as u32).to_ne_bytes();
        }
    }
}

/// For each pair of values of a block, the sum of the positive ones, and the one of the magnitudes
/// of the negative ones.
#[target_feature(enable = "avx2")]
fn sum_pairs(block: __m256i) -> (__m256i, __m256i) {
    let (zero, ones) = (_mm256_setzero_si256(), _mm256_set1_epi8(1));
    let negatives = _mm256_abs_epi8(_mm256_min_epi8(block, zero));
    (
        _mm256_maddubs_epi16(_mm256_max_epi8(block, zero), ones),
        _mm256_maddubs_epi16(negatives, ones),
    )
}

/// Whether these u8 are all within [`BOUND`].
#[target_feature(enable = "avx2")]
fn fits(sums: __m256i) -> bool {
    let over = _mm256_subs_epu8(sums, _mm256_set1_epi8(BOUND as i8));
    _mm256_testz_si256(over, over) == 1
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

    /// Checks a panel against the values it was made from. Returns the number of groups of each
    /// sort.
    fn group(values: &[i8]) -> [u32; 4] {
        let original: Vec<u8> = values.iter().map(|value| *value as u8).collect();
        let mut panel = original.clone();
        panel.resize(PackedI8K4Maddubs.single_panel_len(original.len() / R), 9);
        unsafe { group_blocks(&mut panel, original.len()) };
        let (header, values) = panel.split_at(panel.len() - original.len());
        let words: Vec<u32> =
            header.as_chunks().0.iter().map(|word| u32::from_ne_bytes(*word)).collect();
        let (original, values) = (original.as_chunks::<BLOCK>().0, values.as_chunks::<BLOCK>().0);
        let counts: [u32; 4] = words[R..][..4].try_into().unwrap();
        let mut left = values.iter().zip(&words[R + 4..]);
        let mut seen = vec![false; original.len()];
        let mut biases = [0i32; R];
        for ((count, len), turned) in
            counts.iter().zip([3, 2, 1, 1]).zip([false, false, false, true])
        {
            for _ in 0..*count {
                let mut extremes = [[0i32; 2]; R * 2];
                for (value, offset) in left.by_ref().take(len) {
                    let ix = *offset as usize / BLOCK;
                    assert!(!std::mem::replace(&mut seen[ix], true));
                    assert_eq!(*value, original[ix]);
                    for (pair, values) in value.as_chunks::<2>().0.iter().enumerate() {
                        for value in values.map(|v| v as i8 as i32) {
                            let ends = if turned {
                                biases[pair / 2] += value.min(0);
                                [value.abs() * -128, value.abs() * 127]
                            } else {
                                biases[pair / 2] += value * 128;
                                [value.min(0) * 255, value.max(0) * 255]
                            };
                            extremes[pair][0] += ends[0];
                            extremes[pair][1] += ends[1];
                        }
                    }
                }
                assert!(extremes.iter().flatten().all(|v| i16::try_from(*v).is_ok()));
            }
        }
        assert!(seen.iter().all(|seen| *seen));
        assert_eq!(biases.map(|bias| bias as u32), words[..R]);
        counts
    }

    #[test]
    fn panels_of_all_magnitudes() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut state = 1u32;
        for bits in 0..8 {
            for blocks in [1, 2, 3, 4, 17, 500] {
                let values: Vec<i8> = (0..BLOCK * blocks)
                    .map(|_| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        (state >> 24) as i8 >> bits
                    })
                    .collect();
                group(&values);
            }
        }
    }

    #[test]
    fn blocks_at_the_bound() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let group = |rows: &[[i8; 4]]| {
            let mut values = vec![0i8; BLOCK * rows.len()];
            for (block, row) in values.chunks_exact_mut(BLOCK).zip(rows) {
                block[12..16].copy_from_slice(row);
            }
            group(&values)
        };
        assert_eq!(group(&[[0; 4]]), [0, 0, 1, 0]);
        assert_eq!(group(&[[0; 4]; 7]), [2, 0, 1, 0]);
        assert_eq!(group(&[[0; 4]; 8]), [2, 1, 0, 0]);
        assert_eq!(group(&[[-128; 4]]), [0, 0, 0, 1]);
        assert_eq!(group(&[[127, 1, 0, 0]]), [0, 0, 1, 0]);
        assert_eq!(group(&[[127, 2, 0, 0]]), [0, 0, 0, 1]);
        assert_eq!(group(&[[0, 0, -128, 127]]), [0, 0, 1, 0]);
        assert_eq!(group(&[[0, 0, -128, -1]]), [0, 0, 0, 1]);
        assert_eq!(group(&[[64, -64, 0, 0], [64, -64, 0, 0]]), [0, 1, 0, 0]);
        assert_eq!(group(&[[64, -64, 0, 0], [64, -65, 0, 0]]), [0, 0, 2, 0]);
        assert_eq!(group(&[[64, 0, 0, 0], [0, 65, 0, 0]]), [0, 0, 2, 0]);
        assert_eq!(group(&[[64, 0, 0, 0], [0, 0, 65, 0]]), [0, 1, 0, 0]);
        assert_eq!(group(&[[100, 0, 0, 0], [127, 9, 0, 0], [28, 0, 0, 0]]), [0, 1, 0, 1]);
        let full_group_then_pair =
            [[64, 0, 0, 0], [65, 0, 0, 0], [64, 0, 0, 0], [0; 4], [63, 0, 0, 0]];
        assert_eq!(group(&full_group_then_pair), [1, 1, 0, 0]);
    }
}
