use std::arch::x86_64::*;

/// The most that the positive values of a pair, and the negative ones, can sum to over a group:
/// 255 * 128 fits in an i16.
const BOUND: u8 = 128;
/// The most blocks in a group.
const GROUP: usize = 3;
/// How many groups wait at once for a block that fits them.
const OPEN: usize = 8;
/// The bytes of a [`__m256i`].
const VECTOR: usize = 32;

/// The blocks of a part by sort: groups of 3, groups of 2, single ones, and turned ones.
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

    fn push_group<const V: usize>(&mut self, group: &Group<V>) {
        self.push(GROUP - group.len, &group.blocks[..group.len]);
    }
}

/// A group that a block fitting it can still enter.
#[derive(Clone, Copy)]
struct Group<const V: usize> {
    sums: [__m256i; V],
    blocks: [u32; GROUP],
    len: usize,
}

/// Orders by groups the blocks of `V` vectors at the start of `part`, `values_len` bytes in the
/// order of K, and moves them after what comes first in the part. A block enters the oldest of the
/// open groups that it fits in. The blocks of a panel of the other operand are `stride` bytes apart.
#[target_feature(enable = "avx2")]
pub(super) fn group_blocks<const V: usize>(part: &mut [u8], values_len: usize, stride: usize) {
    let block_len = V * VECTOR;
    let blocks = part[..values_len].to_vec();
    let capacity = values_len / block_len;
    let mut sorts = Sorts { blocks: vec![0; capacity * 4], capacity, lens: [0; 4] };
    let zero = [_mm256_setzero_si256(); V];
    let mut open = [Group { sums: zero, blocks: [0; GROUP], len: 0 }; OPEN];
    let mut opened = 0;
    let mut biases = zero;
    'blocks: for (ix, block) in blocks.chunks_exact(block_len).enumerate() {
        let ix = ix as u32;
        let (mut positives, mut negatives, mut sums) = (zero, zero, zero);
        for (v, vector) in block.chunks_exact(VECTOR).enumerate() {
            let vector = unsafe { _mm256_loadu_si256(vector.as_ptr() as *const __m256i) };
            (positives[v], negatives[v]) = sum_pairs(vector);
            sums[v] = _mm256_packus_epi16(positives[v], negatives[v]);
        }
        if !fits(&sums) {
            for (bias, negatives) in biases.iter_mut().zip(negatives) {
                let missing = _mm256_madd_epi16(negatives, _mm256_set1_epi16(1));
                *bias = _mm256_sub_epi32(*bias, missing);
            }
            sorts.push(GROUP, &[ix]);
            continue;
        }
        for v in 0..V {
            let pairs = _mm256_sub_epi16(positives[v], negatives[v]);
            let offset = _mm256_madd_epi16(pairs, _mm256_set1_epi16(128));
            biases[v] = _mm256_add_epi32(biases[v], offset);
        }
        for (i, group) in open[..opened].iter_mut().enumerate() {
            let mut with = group.sums;
            for (with, sums) in with.iter_mut().zip(sums) {
                *with = _mm256_adds_epu8(*with, sums);
            }
            if fits(&with) {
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

    let (header, values) = part.split_at_mut(part.len() - values_len);
    header.fill(0);
    let (bias_bytes, rest) = header.split_at_mut(block_len);
    for (bytes, bias) in bias_bytes.chunks_exact_mut(VECTOR).zip(biases) {
        unsafe { _mm256_storeu_si256(bytes.as_mut_ptr() as *mut __m256i, bias) };
    }
    let (counts, offsets) = rest.split_at_mut(4 * 4);
    let mut slots = values.chunks_exact_mut(block_len).zip(offsets.as_chunks_mut().0);
    for (sort, count) in counts.as_chunks_mut().0.iter_mut().enumerate() {
        let len = sorts.lens[sort];
        *count = ((len / [3, 2, 1, 1][sort]) as u32).to_ne_bytes();
        for (ix, (value, offset)) in sorts.blocks[sort * capacity..][..len].iter().zip(&mut slots) {
            value.copy_from_slice(&blocks[*ix as usize * block_len..][..block_len]);
            *offset = (*ix * stride as u32).to_ne_bytes();
        }
    }
}

/// For each pair of values of a vector, the sum of the positive ones, and the one of the magnitudes
/// of the negative ones.
#[target_feature(enable = "avx2")]
fn sum_pairs(vector: __m256i) -> (__m256i, __m256i) {
    let (zero, ones) = (_mm256_setzero_si256(), _mm256_set1_epi8(1));
    let negatives = _mm256_abs_epi8(_mm256_min_epi8(vector, zero));
    (
        _mm256_maddubs_epi16(_mm256_max_epi8(vector, zero), ones),
        _mm256_maddubs_epi16(negatives, ones),
    )
}

/// Whether these u8 are all within [`BOUND`].
#[target_feature(enable = "avx2")]
fn fits(sums: &[__m256i]) -> bool {
    let mut over = _mm256_setzero_si256();
    for sums in sums {
        over = _mm256_or_si256(over, _mm256_subs_epu8(*sums, _mm256_set1_epi8(BOUND as i8)));
    }
    _mm256_testz_si256(over, over) == 1
}
