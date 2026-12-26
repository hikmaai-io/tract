//! Products by cuBLASLt, with a bias or not, and the choice among the algorithms it proposes for them.

use std::collections::HashMap;
use std::ffi::c_int;
use std::ffi::c_void;

use cudarc::cublas::sys::cublasOperation_t;
use cudarc::cublaslt::result;
use cudarc::cublaslt::sys;
use cudarc::driver::CudaSlice;
use cudarc::driver::CudaStream;
use cudarc::driver::DevicePtr;
use cudarc::driver::sys::CUdeviceptr;
use tract_core::internal::*;

tract_core::declare_knob!(
    global TRACT_DISABLE_CUDA_GEMM_LARGE_TILES,
    bool,
    false,
    "Run every cuBLASLt product by the algorithm the library ranks first, instead of preferring \
     larger tiles for the large products on compute capability 12.1."
);

/// Algorithms asked for a product.
const MAX_PROPOSED: usize = 8;
/// Elements of the activations and of the output together from which larger tiles run faster on
/// compute capability 12.1.
const LARGE_PRODUCT: usize = 1_500_000;
/// Products kept ready to launch. Inputs of varying sizes make them grow without a bound.
const MAX_READY: usize = 1024;

/// The product `D[m, n] = alpha * op(A)[m, k] * B[k, n] [+ bias[m]]`, column-major. `A` is
/// transposed when `transa`. In a batch, one bias serves all its items.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Product {
    pub dt: DatumType,
    pub transa: bool,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub batch: Option<Batch>,
    pub bias: bool,
}

/// Items of a batch and the elements between two of them in A, B and D.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Batch {
    pub len: usize,
    pub strides: [usize; 3],
}

impl Product {
    /// Which of the `proposed` algorithms to run, best ranked first, on a card of this compute
    /// capability.
    ///
    /// On 12.1 cuBLASLt ranks tiles up to 64x64 first where larger ones run faster. One of those
    /// replaces the first only if it splits and reduces `k` alike, so that the products add up in
    /// the same order. The choice depends on nothing but the arguments.
    fn choose(&self, capability: (i32, i32), proposed: &[Algorithm]) -> usize {
        let elements = self.m.saturating_add(self.k).saturating_mul(self.n);
        let large = self.batch.is_none() && elements >= LARGE_PRODUCT;
        let Some(first) = proposed.first().filter(|it| it.has_small_tiles()) else { return 0 };
        if capability != (12, 1) || !large {
            return 0;
        }
        let alike = |it: &Algorithm| (it.splits, it.reduction) == (first.splits, first.reduction);
        proposed.iter().position(|it| it.has_large_tiles() && alike(it)).unwrap_or(0)
    }
}

/// What the choice of an algorithm looks at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Algorithm {
    tile: c_int,
    splits: c_int,
    reduction: c_int,
}

impl Algorithm {
    const LARGE_TILES: std::ops::Range<c_int> =
        sys::cublasLtMatmulTile_t::CUBLASLT_MATMUL_TILE_64x128 as c_int
            ..sys::cublasLtMatmulTile_t::CUBLASLT_MATMUL_TILE_64x96 as c_int;

    fn new(algo: &sys::cublasLtMatmulAlgo_t) -> TractResult<Algorithm> {
        use sys::cublasLtMatmulAlgoConfigAttributes_t::*;
        let get = |attribute| -> TractResult<c_int> {
            let mut value: c_int = 0;
            let mut written = 0;
            unsafe {
                sys::cublasLtMatmulAlgoConfigGetAttribute(
                    algo,
                    attribute,
                    &raw mut value as *mut c_void,
                    size_of::<c_int>(),
                    &mut written,
                )
            }
            .result()?;
            Ok(value)
        };
        Ok(Algorithm {
            tile: get(CUBLASLT_ALGO_CONFIG_TILE_ID)?,
            splits: get(CUBLASLT_ALGO_CONFIG_SPLITK_NUM)?,
            reduction: get(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME)?,
        })
    }

    /// Whether the tiles are of 64x64 or less, among those `cublasLtMatmulTile_t` lists by area.
    fn has_small_tiles(&self) -> bool {
        (1..Self::LARGE_TILES.start).contains(&self.tile)
    }

    /// Whether the tiles are of 64x128 to 512x64.
    fn has_large_tiles(&self) -> bool {
        Self::LARGE_TILES.contains(&self.tile)
    }
}

struct Layout(sys::cublasLtMatrixLayout_t);

impl Layout {
    fn new(
        dt: sys::cudaDataType,
        [rows, cols]: [usize; 2],
        batch: Option<(usize, usize)>,
    ) -> TractResult<Layout> {
        let layout =
            Layout(result::create_matrix_layout(dt, rows as u64, cols as u64, rows as i64)?);
        if let Some((len, stride)) = batch {
            use sys::cublasLtMatrixLayoutAttribute_t::*;
            let (len, stride) = (c_int::try_from(len)?, stride as i64);
            let set = |attribute, value: *const c_void, size| unsafe {
                result::set_matrix_layout_attribute(layout.0, attribute, value, size)
            };
            set(CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &raw const len as _, size_of::<c_int>())?;
            set(
                CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                &raw const stride as _,
                size_of::<i64>(),
            )?;
        }
        Ok(layout)
    }
}

impl Drop for Layout {
    fn drop(&mut self) {
        let _ = unsafe { result::destroy_matrix_layout(self.0) };
    }
}

struct Description(sys::cublasLtMatmulDesc_t);

impl Description {
    fn set<T>(&self, attribute: sys::cublasLtMatmulDescAttributes_t, value: T) -> TractResult<()> {
        let value: *const T = &value;
        Ok(unsafe {
            result::set_matmul_desc_attribute(self.0, attribute, value as _, size_of::<T>())
        }?)
    }
}

impl Drop for Description {
    fn drop(&mut self) {
        let _ = unsafe { result::destroy_matmul_desc(self.0) };
    }
}

struct Preference(sys::cublasLtMatmulPreference_t);

impl Drop for Preference {
    fn drop(&mut self) {
        let _ = unsafe { result::destroy_matmul_pref(self.0) };
    }
}

/// A product ready to launch, with the algorithm chosen for it.
struct ReadyProduct {
    a: Layout,
    b: Layout,
    d: Layout,
    description: Description,
    algo: sys::cublasLtMatmulAlgo_t,
}

impl ReadyProduct {
    fn new(
        handle: sys::cublasLtHandle_t,
        capability: (i32, i32),
        workspace: usize,
        product: &Product,
        bias: Option<CUdeviceptr>,
    ) -> TractResult<ReadyProduct> {
        use sys::cublasLtMatmulDescAttributes_t::*;
        let dt = match product.dt {
            DatumType::F16 => sys::cudaDataType_t::CUDA_R_16F,
            DatumType::BF16 => sys::cudaDataType_t::CUDA_R_16BF,
            dt => bail!("No cuBLASLt product in {dt:?}"),
        };
        let &Product { transa, m, n, k, .. } = product;
        let batch = |ix: usize| product.batch.as_ref().map(|b| (b.len, b.strides[ix]));
        let a = Layout::new(dt, if transa { [k, m] } else { [m, k] }, batch(0))?;
        let b = Layout::new(dt, [k, n], batch(1))?;
        let d = Layout::new(dt, [m, n], batch(2))?;
        let description = Description(result::create_matmul_desc(
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            sys::cudaDataType_t::CUDA_R_32F,
        )?);
        let transa =
            if transa { cublasOperation_t::CUBLAS_OP_T } else { cublasOperation_t::CUBLAS_OP_N };
        description.set(CUBLASLT_MATMUL_DESC_TRANSA, transa)?;
        if let Some(bias) = bias {
            let epilogue = sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS;
            description.set(CUBLASLT_MATMUL_DESC_EPILOGUE, epilogue)?;
            description.set(CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias)?;
            if product.batch.is_some() {
                description.set(CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE, 0i64)?;
            }
        }
        let preference = Preference(result::create_matmul_pref()?);
        unsafe {
            result::set_matmul_pref_attribute(
                preference.0,
                sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &raw const workspace as _,
                size_of::<usize>(),
            )
        }?;
        let mut proposed: Vec<sys::cublasLtMatmulHeuristicResult_t> =
            Vec::with_capacity(MAX_PROPOSED);
        let mut len = 0;
        unsafe {
            sys::cublasLtMatmulAlgoGetHeuristic(
                handle,
                description.0,
                a.0,
                b.0,
                d.0,
                d.0,
                preference.0,
                MAX_PROPOSED as c_int,
                proposed.as_mut_ptr(),
                &mut len,
            )
            .result()?;
            proposed.set_len(usize::try_from(len)?.min(MAX_PROPOSED));
        }
        proposed.retain(|it| it.state == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS);
        ensure!(!proposed.is_empty(), "cuBLASLt has no algorithm for {product:?}");
        let choice = if TRACT_DISABLE_CUDA_GEMM_LARGE_TILES.get() {
            0
        } else {
            let algorithms: TVec<Algorithm> =
                proposed.iter().map(|it| Algorithm::new(&it.algo)).collect::<TractResult<_>>()?;
            product.choose(capability, &algorithms)
        };
        Ok(ReadyProduct { a, b, d, description, algo: proposed[choice].algo })
    }
}

/// A cuBLASLt handle and its workspace, for the launches of one stream.
pub struct CublasLt {
    handle: sys::cublasLtHandle_t,
    capability: (i32, i32),
    workspace: CudaSlice<u8>,
    /// By product and alignment of the bias, if any, which the algorithms proposed depend on.
    ready: HashMap<(Product, u32), ReadyProduct>,
}

impl Drop for CublasLt {
    fn drop(&mut self) {
        self.ready.clear();
        let _ = unsafe { result::destroy_handle(self.handle) };
    }
}

impl CublasLt {
    /// The workspace has the size NVIDIA recommends: 32 MiB from compute capability 9.0, 4 MiB
    /// below.
    pub fn new(stream: &Arc<CudaStream>, capability: (i32, i32)) -> TractResult<CublasLt> {
        let size = if capability.0 >= 9 { 32 << 20 } else { 4 << 20 };
        let workspace = stream.alloc_zeros::<u8>(size)?;
        let handle = result::create_handle()?;
        Ok(CublasLt { handle, capability, workspace, ready: HashMap::new() })
    }

    /// Launch `product` on `stream`, with the bias it calls for.
    ///
    /// # Safety
    /// The pointers must be to live buffers of the card that hold the operands of `product`.
    pub unsafe fn launch(
        &mut self,
        stream: &Arc<CudaStream>,
        product: Product,
        alpha: f32,
        [a, b, d]: [CUdeviceptr; 3],
        bias: Option<CUdeviceptr>,
    ) -> TractResult<()> {
        ensure!(product.bias == bias.is_some());
        let key = (product, bias.map_or(0, |bias| bias.trailing_zeros().min(8)));
        if !self.ready.contains_key(&key) {
            let workspace = self.workspace.len();
            let ready = ReadyProduct::new(self.handle, self.capability, workspace, &key.0, bias)?;
            if self.ready.len() >= MAX_READY {
                self.ready.clear();
            }
            self.ready.insert(key.clone(), ready);
        }
        let ready = &self.ready[&key];
        if let Some(bias) = bias {
            let pointer = sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER;
            ready.description.set(pointer, bias)?;
        }
        let (workspace, _guard) = self.workspace.device_ptr(stream);
        let beta = 0f32;
        unsafe {
            result::matmul(
                self.handle,
                ready.description.0,
                &raw const alpha as _,
                &raw const beta as _,
                a as _,
                ready.a.0,
                b as _,
                ready.b.0,
                d as _,
                ready.d.0,
                d as _,
                ready.d.0,
                &ready.algo,
                workspace as _,
                self.workspace.len(),
                stream.cu_stream() as _,
            )
        }?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn algorithm(tile: c_int, splits: c_int) -> Algorithm {
        Algorithm { tile, splits, reduction: 3 }
    }

    fn product(n: usize) -> Product {
        Product {
            dt: f16::datum_type(),
            transa: false,
            m: 3072,
            n,
            k: 1024,
            batch: None,
            bias: true,
        }
    }

    #[test]
    fn large_products_take_larger_tiles_that_split_alike() {
        let proposed = [algorithm(15, 1), algorithm(20, 2), algorithm(24, 1), algorithm(20, 1)];
        assert_eq!(product(512).choose((12, 1), &proposed), 2);
        assert_eq!(product(512).choose((12, 1), &proposed[..2]), 0);
        assert_eq!(product(256).choose((12, 1), &proposed), 0);
        assert_eq!(product(512).choose((8, 9), &proposed), 0);
        assert_eq!(product(512).choose((12, 1), &[algorithm(23, 1), algorithm(24, 1)]), 0);
        assert_eq!(product(512).choose((12, 1), &[algorithm(15, 1), algorithm(48, 1)]), 0);
        assert_eq!(product(512).choose((12, 1), &[algorithm(0, 1), algorithm(24, 1)]), 0);
    }
}
