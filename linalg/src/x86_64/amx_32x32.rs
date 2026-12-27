//! The 32x32 int8 AMX kernel. Its accumulators are more than the vector registers hold: the product
//! goes to memory from four tiles, and the 16x16 kernel computes the other steps on each quarter.

use std::mem::MaybeUninit;

use tract_data::internal::tract_smallvec::SmallVec;

use crate::frame::mmm::{FusedKerSpec, OutputStoreKer};

extern_kernel!(fn avx512amx_product_i32_32x32(
    a: *const u8, b: *const u8, chunks: usize, block: usize, live_columns: usize, quarters: *mut i32
) -> ());
extern_kernel!(fn avx512amx_mmm_i32_16x16(op: *const FusedKerSpec<i32>) -> isize);

/// The rows and the columns of a quarter.
const HALF: usize = 16;

/// The product of a 32x32 tile: rows 0 to 16 by columns 0 to 16, by columns 16 to 32, then rows 16
/// to 32 alike, each quarter row-major.
#[repr(C, align(64))]
struct Quarters([[[i32; HALF]; HALF]; 4]);

/// # Safety
///
/// `ops` ends with `Done` and points to valid operands for a 32x32 tile, on a core with AMX int8.
pub unsafe fn kernel(ops: *const FusedKerSpec<i32>) -> isize {
    unsafe {
        by_quarters(
            ops,
            |k, a, b, live_columns, quarters| {
                let chunks = k.div_ceil(64);
                let block = chunks * 64 * HALF;
                avx512amx_product_i32_32x32(a, b, chunks, block, live_columns, quarters as _)
            },
            |ops| avx512amx_mmm_i32_16x16(ops),
        )
    }
}

/// Runs `ops` with `product` for the int8 products, from K, A, B and the live columns, and
/// `quarter`, a 16x16 kernel, for all the rest.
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
        let mut columns = 2;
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
                let live_columns = (packing >> 16) & 0xff;
                debug_assert!(live_columns <= 2 * HALF);
                let live_quarters = if live_columns == 0 { 2 } else { live_columns.div_ceil(HALF) };
                debug_assert!(products == 1 || live_quarters == columns);
                columns = live_quarters;
                if packing & 0xff == 0 || k == 0 {
                    i32_product(k, pa as _, pb as _, quarters);
                } else {
                    product(k, pa, pb, live_columns, quarters);
                }
            }
            len += 1;
        }
        let ops = std::slice::from_raw_parts(ops, len);
        for row in 0..2 {
            for column in 0..columns {
                let (m, n) = (row * HALF, column * HALF);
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
                let mut products = std::iter::once(first.as_ptr())
                    .chain(others.iter().map(|other| other.as_ptr()));
                let mut quarter_ops = SmallVec::<[FusedKerSpec<i32>; 16]>::new();
                for op in ops {
                    if matches!(op, LoadTile(..)) {
                        quarter_ops.push(Clear);
                    }
                    quarter_ops.push(match *op {
                        AddMatMul { .. } => {
                            let quarters = products.next().unwrap() as *const i32;
                            add_i32(quarters.add((row * 2 + column) * HALF * HALF), 64, 4)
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
                        AddRowColProducts(rows, cols) => {
                            AddRowColProducts(rows.add(m), cols.add(n))
                        }
                        AddUnicast(store) => AddUnicast(corner(store)),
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
                    let c = &mut quarters[m / HALF * 2 + n / HALF][m % HALF][n % HALF];
                    *c = c.wrapping_add(a.wrapping_mul(*b.add(ik * 2 * HALF + n)));
                }
            }
        }
    }
}
