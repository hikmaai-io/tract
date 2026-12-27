use tract_data::internal::*;

use crate::WeightType;
use crate::frame::mmm::EagerPackedInput;
use crate::frame::mmm::MMMInputFormat;
use crate::frame::mmm::MMMInputValue;
use crate::frame::mmm::PackedExoticFact;
use crate::frame::mmm::PackedMatrixStorage;
use crate::frame::pack::pack_k_groups;

#[cfg(target_arch = "x86_64")]
use super::maddubs_groups::group_blocks;

/// Panels of i8 rows for VPMADDUBSW, which multiplies u8 values by i8 ones and sums the products by
/// pairs in i16. The other operand is offset by 128, as u8.
///
/// A panel is a sequence of parts of [`lanes`](Self::lanes) rows. The blocks of a part, 4 K for each
/// of its rows, are not in the order of K but by groups whose products can be summed in i16, whatever
/// the other operand is: groups of 3 blocks, of 2, then single blocks, then turned ones, where a pair
/// of products may not even fit alone.
///
/// The products of a turned block are the ones of the magnitudes of its values by the i8 values of
/// the other operand, whose bits are flipped where the value is negative. A pair of these products
/// always fits, from -128 * 256 to 127 * 256. As `!b == -b - 1`, they lack the magnitude of each
/// negative value.
///
/// The blocks of a part come after:
/// * an i32 for each row, what to subtract from the sum of the products: 128 times its values that
///   are not in turned blocks, minus the magnitudes of the negative ones that are,
/// * 4 u32, the number of groups of each sort,
/// * a u32 per block, the offset in bytes of the block of the same K in a panel of the other
///   operand, [`PackedI8K4`](crate::pack::PackedI8K4) of [`columns`](Self::columns) columns,
/// * zeros up to a multiple of the bytes of a block.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct PackedI8K4Maddubs {
    /// The rows of a panel, a multiple of `lanes`.
    pub r: usize,
    /// The i32 lanes of the vectors of the kernel, 8 or 16.
    pub lanes: usize,
    pub columns: usize,
}

impl PackedI8K4Maddubs {
    fn values_len(&self, k: usize) -> usize {
        k.next_multiple_of(4) * self.lanes
    }

    fn part_len(&self, k: usize) -> usize {
        let header = self.lanes * 4 + 4 * 4 + k.div_ceil(4) * 4;
        header.next_multiple_of(self.lanes * 4) + self.values_len(k)
    }

    pub fn single_panel_len(&self, k: usize) -> usize {
        self.r / self.lanes * self.part_len(k)
    }

    #[cfg(target_arch = "x86_64")]
    fn group_blocks(&self) -> TractResult<unsafe fn(&mut [u8], usize, usize)> {
        ensure!(is_x86_feature_detected!("avx2"), "{self} needs AVX2");
        Ok(match self.lanes {
            8 => group_blocks::<1>,
            16 => group_blocks::<2>,
            lanes => bail!("no blocks of {lanes} rows"),
        })
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn group_blocks(&self) -> TractResult<unsafe fn(&mut [u8], usize, usize)> {
        bail!("{self} needs AVX2")
    }

    pub fn pack_view(
        &self,
        t: &TensorView,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<Box<dyn MMMInputValue>> {
        ensure!(k_axis != mn_axis, "k_axis and mn_axis must differ (both are {k_axis})");
        let finish = self.group_blocks()?;
        let k = t.shape()[k_axis];
        let mn = t.shape()[mn_axis];
        let (values_len, stride) = (self.values_len(k), self.columns * 4);
        ensure!(u32::try_from(k * stride).is_ok(), "k is too large ({k})");
        let panel_bytes = self.single_panel_len(k);
        let part_len = self.part_len(k);
        let len = mn.div_ceil(self.r) * panel_bytes;
        let mut blob = unsafe { Blob::new_for_size_and_align(len, self.lanes * 4) };
        let (parts, missing) = blob.as_bytes_mut().split_at_mut(mn.div_ceil(self.lanes) * part_len);
        pack_k_groups::<4>(
            t,
            k_axis,
            mn_axis,
            self.lanes,
            self.lanes,
            part_len,
            parts,
            |part| unsafe { finish(part, values_len, stride) },
        )?;
        missing.fill(0);
        Ok(Box::new(EagerPackedInput {
            fact: PackedExoticFact { format: Box::new(self.clone()), mn: mn.to_dim(), k },
            packed: blob.into(),
            panel_bytes,
            mn,
        }))
    }
}

impl std::fmt::Display for PackedI8K4Maddubs {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "I8K4Maddubs[{}]", self.r)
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
        self.r
    }

    fn k_alignment(&self) -> usize {
        4
    }

    fn mem_size(&self, k: TDim, mn: TDim) -> TDim {
        mn.divceil(self.r) * self.single_panel_len(k.to_usize().unwrap_or(0))
    }

    fn extract_at_mn_f16(&self, _: &EagerPackedInput, _: usize, _: &mut [f16]) -> TractResult<()> {
        bail!("no f16 extract")
    }

    fn extract_at_mn_f32(&self, _: &EagerPackedInput, _: usize, _: &mut [f32]) -> TractResult<()> {
        bail!("no f32 extract")
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    const FORMATS: [PackedI8K4Maddubs; 2] = [
        PackedI8K4Maddubs { r: 8, lanes: 8, columns: 8 },
        PackedI8K4Maddubs { r: 32, lanes: 16, columns: 12 },
    ];

    /// Checks a part against the values it was made from. Returns the number of groups of each
    /// sort.
    fn group(format: &PackedI8K4Maddubs, values: &[i8]) -> [u32; 4] {
        let block_len = format.lanes * 4;
        let original: Vec<u8> = values.iter().map(|value| *value as u8).collect();
        let mut part = original.clone();
        part.resize(format.part_len(original.len() / format.lanes), 9);
        let group_blocks = if format.lanes == 8 { group_blocks::<1> } else { group_blocks::<2> };
        unsafe { group_blocks(&mut part, original.len(), format.columns * 4) };
        let (header, values) = part.split_at(part.len() - original.len());
        assert_eq!(header.len() % block_len, 0);
        let words: Vec<u32> =
            header.as_chunks().0.iter().map(|word| u32::from_ne_bytes(*word)).collect();
        let counts: [u32; 4] = words[format.lanes..][..4].try_into().unwrap();
        let mut left = values.chunks_exact(block_len).zip(&words[format.lanes + 4..]);
        let mut seen = vec![false; original.len() / block_len];
        let mut biases = vec![0i32; format.lanes];
        for ((count, len), turned) in
            counts.iter().zip([3, 2, 1, 1]).zip([false, false, false, true])
        {
            for _ in 0..*count {
                let mut extremes = vec![[0i32; 2]; format.lanes * 2];
                for (value, offset) in left.by_ref().take(len) {
                    let ix = *offset as usize / (format.columns * 4);
                    assert!(!std::mem::replace(&mut seen[ix], true));
                    assert_eq!(value, &original[ix * block_len..][..block_len]);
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
        assert!(biases.iter().zip(&words).all(|(bias, word)| *bias as u32 == *word));
        counts
    }

    #[test]
    fn parts_of_all_magnitudes() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut state = 1u32;
        for format in FORMATS {
            for bits in 0..8 {
                for blocks in [1, 2, 3, 4, 17, 500] {
                    let values: Vec<i8> = (0..format.lanes * 4 * blocks)
                        .map(|_| {
                            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                            (state >> 24) as i8 >> bits
                        })
                        .collect();
                    group(&format, &values);
                }
            }
        }
    }

    #[test]
    fn blocks_at_the_bound() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        for format in FORMATS {
            let group = |rows: &[[i8; 4]]| {
                let block_len = format.lanes * 4;
                let mut values = vec![0i8; block_len * rows.len()];
                for (block, row) in values.chunks_exact_mut(block_len).zip(rows) {
                    block[block_len - 8..][..4].copy_from_slice(row);
                }
                group(&format, &values)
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
}
