//! The 32x32 int8 AMX kernel. Its accumulators are more than the vector registers hold: the product
//! goes to memory from four tiles, and the 16x16 kernel computes the other steps on each quarter.

use std::arch::x86_64::*;
use std::mem::MaybeUninit;
use std::sync::OnceLock;

use tract_data::internal::tract_smallvec::SmallVec;

use crate::ace::detect::imp::cpuid;
use crate::frame::mmm::{FusedKerSpec, OutputStoreKer};

extern_kernel!(fn avx512amx_product_i32_32x32(
    a: *const u8, b: *const u8, chunks: usize, second_block: usize, live_columns: usize,
    quarters: *mut i32, ask: u32
) -> bool);
extern_kernel!(fn avx512amx_stay_awake() -> ());
extern_kernel!(fn avx512amx_mmm_i32_16x16(op: *const FusedKerSpec<i32>) -> isize);

/// The rows and the columns of a quarter.
const HALF: usize = 16;

/// The product of a 32x32 tile: rows 0 to 16 by columns 0 to 16, by columns 16 to 32, then rows 16
/// to 32 alike, each quarter row-major.
#[repr(C)]
struct Quarters([Quarter; 4]);

#[repr(C, align(64))]
struct Quarter([[i32; HALF]; HALF]);

/// The rows and the columns of a tile that a product computes, from bits 8 and 16 of its packing.
#[derive(Clone, Copy)]
struct Live {
    rows: usize,
    columns: usize,
}

impl Live {
    const ALL: Live = Live { rows: 2 * HALF, columns: 2 * HALF };

    fn of(packing: usize) -> Live {
        let count = |bits: usize| if bits & 0xff == 0 { 2 * HALF } else { bits & 0xff };
        let live = Live { rows: count(packing >> 8), columns: count(packing >> 16) };
        debug_assert!(live.rows <= 2 * HALF && live.columns <= 2 * HALF);
        live
    }

    fn min(self, other: Live) -> Live {
        Live { rows: self.rows.min(other.rows), columns: self.columns.min(other.columns) }
    }

    /// The first row, the first column and the live part of each quarter that has one.
    fn quarters(self) -> impl Iterator<Item = (usize, usize, Live)> {
        [(0, 0), (0, HALF), (HALF, 0), (HALF, HALF)]
            .into_iter()
            .filter(move |(m, n)| *m < self.rows && *n < self.columns)
            .map(move |(m, n)| {
                let live =
                    Live { rows: HALF.min(self.rows - m), columns: HALF.min(self.columns - n) };
                (m, n, live)
            })
    }
}

/// A product of int8, corrected by terms of the rows and of the columns and stored as i32: the steps
/// of a quantized product, short enough for the calls to another kernel to outweigh them.
struct QuantizedTile<'a> {
    k: usize,
    a: *const u8,
    b: *const u8,
    packing: usize,
    corrections: &'a [FusedKerSpec<i32>],
    store: OutputStoreKer,
}

impl QuantizedTile<'_> {
    /// `ops` ends with `Done`.
    unsafe fn of(mut ops: *const FusedKerSpec<i32>) -> Option<Self> {
        use FusedKerSpec::*;
        unsafe {
            while *ops == Clear {
                ops = ops.add(1);
            }
            let AddMatMul { k, pa: a, pb: b, packing } = *ops else { return None };
            let first = ops.add(1);
            let mut len = 0;
            while let PerRowAdd(_)
            | PerRowSubF(_)
            | PerColAdd(_)
            | PerColSubF(_)
            | AddRowColProducts(..) = *first.add(len)
            {
                len += 1;
            }
            let (Store(store), Done) = (*first.add(len), *first.add(len + 1)) else { return None };
            let contiguous = store.row_byte_stride == 4 || store.col_byte_stride == 4;
            (packing & 0xff == 1 && k > 0 && store.item_size == 4 && contiguous).then(|| {
                QuantizedTile {
                    k,
                    a,
                    b,
                    packing,
                    corrections: std::slice::from_raw_parts(first, len),
                    store,
                }
            })
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn run(&self) {
        unsafe {
            let mut quarters = MaybeUninit::<Quarters>::uninit();
            let configured = product(self.k, self.a, self.b, self.packing, quarters.as_mut_ptr());
            let quarters = quarters.as_mut_ptr() as *mut [__m512i; HALF];
            for (m, n, live) in Live::of(self.packing).quarters() {
                // The core puts its tile multiplier to sleep after a third of a microsecond without
                // work, about what a tile takes here, and as much is lost to wake it up.
                if configured && (m, n) == (HALF, 0) {
                    avx512amx_stay_awake();
                }
                let quarter = &mut *quarters.add((m * 2 + n) / HALF);
                self.correct(quarter, m, n);
                self.store(quarter, m, n, live);
            }
        }
    }

    /// Corrects the quarter that starts at row `m` and column `n`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn correct(&self, tile: &mut [__m512i; HALF], m: usize, n: usize) {
        use FusedKerSpec::*;
        unsafe {
            let of_row = |v: *const i32, row| _mm512_set1_epi32(*v.add(m + row));
            let of_columns = |v: *const i32| _mm512_loadu_si512(v.add(n) as _);
            for op in self.corrections {
                match *op {
                    PerRowAdd(v) => {
                        for (row, tile) in tile.iter_mut().enumerate() {
                            *tile = _mm512_add_epi32(*tile, of_row(v, row));
                        }
                    }
                    PerRowSubF(v) => {
                        for (row, tile) in tile.iter_mut().enumerate() {
                            *tile = _mm512_sub_epi32(*tile, of_row(v, row));
                        }
                    }
                    PerColAdd(v) => {
                        let v = of_columns(v);
                        tile.iter_mut().for_each(|tile| *tile = _mm512_add_epi32(*tile, v));
                    }
                    PerColSubF(v) => {
                        let v = of_columns(v);
                        tile.iter_mut().for_each(|tile| *tile = _mm512_sub_epi32(*tile, v));
                    }
                    AddRowColProducts(rows, columns) => {
                        let columns = of_columns(columns);
                        for (row, tile) in tile.iter_mut().enumerate() {
                            let product = _mm512_mullo_epi32(of_row(rows, row), columns);
                            *tile = _mm512_add_epi32(*tile, product);
                        }
                    }
                    _ => unreachable!("not a correction: {op:?}"),
                }
            }
        }
    }

    /// Stores the live part of the quarter that starts at row `m` and column `n`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn store(&self, tile: &mut [__m512i; HALF], m: usize, n: usize, live: Live) {
        unsafe {
            let mask = |count| 0xffffu16 >> (HALF - count);
            let OutputStoreKer { ptr, row_byte_stride, col_byte_stride, .. } = self.store;
            let ptr = ptr.offset(m as isize * row_byte_stride).offset(n as isize * col_byte_stride);
            if col_byte_stride == 4 {
                for (row, values) in tile.iter().take(live.rows).enumerate() {
                    let ptr = ptr.offset(row as isize * row_byte_stride);
                    _mm512_mask_storeu_epi32(ptr as _, mask(live.columns), *values);
                }
            } else {
                transpose(tile);
                for (column, values) in tile.iter().take(live.columns).enumerate() {
                    let ptr = ptr.offset(column as isize * col_byte_stride);
                    _mm512_mask_storeu_epi32(ptr as _, mask(live.rows), *values);
                }
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn transpose(rows: &mut [__m512i; HALF]) {
    let mut other = [_mm512_setzero_si512(); HALF];
    for i in 0..HALF / 2 {
        other[2 * i] = _mm512_unpacklo_epi32(rows[2 * i], rows[2 * i + 1]);
        other[2 * i + 1] = _mm512_unpackhi_epi32(rows[2 * i], rows[2 * i + 1]);
    }
    // `rows[4 * i + j]`: in each lane of four columns the j-th, of the rows 4i to 4i + 3.
    for i in 0..HALF / 4 {
        let [a, b, c, d] = [other[4 * i], other[4 * i + 1], other[4 * i + 2], other[4 * i + 3]];
        rows[4 * i] = _mm512_unpacklo_epi64(a, c);
        rows[4 * i + 1] = _mm512_unpackhi_epi64(a, c);
        rows[4 * i + 2] = _mm512_unpacklo_epi64(b, d);
        rows[4 * i + 3] = _mm512_unpackhi_epi64(b, d);
    }
    for j in 0..HALF / 4 {
        let [a, b, c, d] = [rows[j], rows[4 + j], rows[8 + j], rows[12 + j]];
        other[j] = _mm512_shuffle_i32x4::<0x88>(a, b);
        other[4 + j] = _mm512_shuffle_i32x4::<0xdd>(a, b);
        other[8 + j] = _mm512_shuffle_i32x4::<0x88>(c, d);
        other[12 + j] = _mm512_shuffle_i32x4::<0xdd>(c, d);
    }
    for j in 0..HALF / 4 {
        rows[j] = _mm512_shuffle_i32x4::<0x88>(other[j], other[8 + j]);
        rows[4 + j] = _mm512_shuffle_i32x4::<0x88>(other[4 + j], other[12 + j]);
        rows[8 + j] = _mm512_shuffle_i32x4::<0xdd>(other[j], other[8 + j]);
        rows[12 + j] = _mm512_shuffle_i32x4::<0xdd>(other[4 + j], other[12 + j]);
    }
}

/// What a product asks memory for ahead of its reads.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Ask {
    /// The rows of A that come a page later.
    PageLater = 0,
    /// The rows of A that come two steps later, on to the next panel.
    InOrder = 1,
    /// The next panel of A, in several places at once.
    SeveralPlaces = 2,
}

impl Ask {
    fn of(packing: usize) -> Ask {
        static NEXT_PANEL: OnceLock<Ask> = OnceLock::new();
        if packing & (1 << 24) == 0 {
            return Ask::PageLater;
        }
        // From Granite Rapids on, the first one with AMX-FP16, the cores load tiles faster in order.
        *NEXT_PANEL.get_or_init(|| {
            let amx_fp16 = cpuid(7, 1).eax & (1 << 21) != 0;
            if amx_fp16 { Ask::InOrder } else { Ask::SeveralPlaces }
        })
    }
}

/// Returns whether the tiles stay configured.
unsafe fn product(k: usize, a: *const u8, b: *const u8, packing: usize, to: *mut Quarters) -> bool {
    let live = Live::of(packing);
    let chunks = k.div_ceil(64);
    let second_block = if live.rows > HALF { chunks * 64 * HALF } else { 0 };
    let ask = Ask::of(packing) as u32;
    unsafe { avx512amx_product_i32_32x32(a, b, chunks, second_block, live.columns, to as _, ask) }
}

/// # Safety
///
/// `ops` ends with `Done` and points to valid operands for a 32x32 tile, on a core with AMX int8.
pub unsafe fn kernel(ops: *const FusedKerSpec<i32>) -> isize {
    unsafe {
        if let Some(tile) = QuantizedTile::of(ops) {
            tile.run();
            return 0;
        }
        by_quarters(
            ops,
            |k, a, b, packing, quarters| _ = product(k, a, b, packing, quarters),
            |ops| avx512amx_mmm_i32_16x16(ops),
        )
    }
}

/// Runs `ops` with `product` for the int8 products, from K, A, B and their packing, and `quarter`,
/// a 16x16 kernel, for all the rest.
unsafe fn by_quarters(
    ops: *const FusedKerSpec<i32>,
    product: impl Fn(usize, *const u8, *const u8, usize, *mut Quarters),
    quarter: impl Fn(*const FusedKerSpec<i32>) -> isize,
) -> isize {
    use FusedKerSpec::*;
    unsafe {
        let mut first = MaybeUninit::<Quarters>::uninit();
        let mut others: Vec<Box<MaybeUninit<Quarters>>> = vec![];
        let mut products = 0;
        let mut live = Live::ALL;
        let mut len = 0;
        while *ops.add(len) != Done {
            if let AddMatMul { k, pa, pb, packing } = *ops.add(len) {
                let quarters = if products == 0 {
                    first.as_mut_ptr()
                } else {
                    others.push(Box::new(MaybeUninit::uninit()));
                    others[products - 1].as_mut_ptr()
                };
                products += 1;
                live = live.min(Live::of(packing));
                if packing & 0xff == 0 || k == 0 {
                    i32_product(k, pa as _, pb as _, quarters);
                } else {
                    product(k, pa, pb, packing, quarters);
                }
            }
            len += 1;
        }
        let ops = std::slice::from_raw_parts(ops, len);
        for (m, n, live) in live.quarters() {
            let partial = live.rows < HALF || live.columns < HALF;
            let mut stored = MaybeUninit::<Quarter>::uninit();
            let corner = |store: OutputStoreKer| OutputStoreKer {
                ptr: store
                    .ptr
                    .offset(m as isize * store.row_byte_stride)
                    .offset(n as isize * store.col_byte_stride),
                ..store
            };
            let add_i32 = |ptr: *const i32, row_byte_stride, col_byte_stride| {
                AddUnicast(OutputStoreKer {
                    ptr: ptr as _,
                    row_byte_stride,
                    col_byte_stride,
                    item_size: 4,
                })
            };
            let mut products =
                std::iter::once(first.as_ptr()).chain(others.iter().map(|other| other.as_ptr()));
            let mut quarter_ops = SmallVec::<[FusedKerSpec<i32>; 16]>::new();
            for op in ops {
                if matches!(op, LoadTile(..)) {
                    quarter_ops.push(Clear);
                }
                quarter_ops.push(match *op {
                    AddMatMul { .. } => {
                        let quarters = products.next().unwrap() as *const i32;
                        add_i32(quarters.add((m * 2 + n) * HALF), 64, 4)
                    }
                    LoadTile(col_major, _) => add_i32(col_major.add(n * 2 * HALF + m), 4, 128),
                    PerRowMin(v) => PerRowMin(v.add(m)),
                    PerRowMax(v) => PerRowMax(v.add(m)),
                    PerRowAdd(v) => PerRowAdd(v.add(m)),
                    PerRowMul(v) => PerRowMul(v.add(m)),
                    PerRowSub(v) => PerRowSub(v.add(m)),
                    PerRowSubF(v) => PerRowSubF(v.add(m)),
                    PerColMin(v) => PerColMin(v.add(n)),
                    PerColMax(v) => PerColMax(v.add(n)),
                    PerColAdd(v) => PerColAdd(v.add(n)),
                    PerColMul(v) => PerColMul(v.add(n)),
                    PerColSub(v) => PerColSub(v.add(n)),
                    PerColSubF(v) => PerColSubF(v.add(n)),
                    AddRowColProducts(rows, cols) => AddRowColProducts(rows.add(m), cols.add(n)),
                    AddUnicast(store) => AddUnicast(corner(store)),
                    Store(store) if partial => Store(OutputStoreKer {
                        ptr: stored.as_mut_ptr() as _,
                        row_byte_stride: 64,
                        col_byte_stride: 4,
                        ..store
                    }),
                    Store(store) => Store(corner(store)),
                    Done
                    | Clear
                    | ScalarMin(_)
                    | ScalarMax(_)
                    | ScalarAdd(_)
                    | ScalarMul(_)
                    | ScalarSub(_)
                    | ScalarSubF(_)
                    | LeakyRelu(_)
                    | QScale(..)
                    | RoundingShiftRight(..)
                    | ShiftLeft(_) => *op,
                });
            }
            quarter_ops.push(Done);
            let error = quarter(quarter_ops.as_ptr());
            if error != 0 {
                return error;
            }
            if let Some(Store(store)) = ops.last()
                && partial
            {
                let OutputStoreKer { ptr, row_byte_stride, col_byte_stride, item_size } =
                    corner(*store);
                for (m, n) in (0..live.rows).flat_map(|m| (0..live.columns).map(move |n| (m, n))) {
                    let from = (stored.as_ptr() as *const u8).add(m * 64 + n * 4);
                    ptr.offset(m as isize * row_byte_stride)
                        .offset(n as isize * col_byte_stride)
                        .copy_from_nonoverlapping(from, item_size);
                }
            }
        }
        0
    }
}

/// The product of i32 operands, 32 rows and 32 columns packed by K.
unsafe fn i32_product(k: usize, a: *const i32, b: *const i32, quarters: *mut Quarters) {
    unsafe {
        quarters.write_bytes(0, 1);
        let quarters = &mut (*quarters).0;
        for ik in 0..k {
            for m in 0..2 * HALF {
                let a = *a.add(ik * 2 * HALF + m);
                for n in 0..2 * HALF {
                    let c = &mut quarters[m / HALF * 2 + n / HALF].0[m % HALF][n % HALF];
                    *c = c.wrapping_add(a.wrapping_mul(*b.add(ik * 2 * HALF + n)));
                }
            }
        }
    }
}
