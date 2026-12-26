use cudarc::cublas::CudaBlas;
use cudarc::cudnn::Cudnn;
use cudarc::nvrtc::Ptx;
use cudarc::runtime::result::device::get_device_prop;
use cudarc::runtime::sys::cudaDeviceProp;
use tract_gpu::device::DeviceContext;
use tract_gpu::tensor::{DeviceTensor, OwnedDeviceTensor};

use std::cell::{Cell, RefCell, RefMut};
use std::mem::MaybeUninit;
use std::ops::Deref;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError, RwLock};

use tract_core::internal::*;

use cudarc::driver::result;
use cudarc::driver::result::mem_pool;
use cudarc::driver::sys::{CUevent_flags, CUmemPool_attribute};
use cudarc::driver::{CudaContext, CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream};

use crate::kernels::matmul::cublaslt::CublasLt;
use crate::kernels::{COMMON_H, LibraryName, cubin_dir};
use crate::ops::ConvScratch;
use crate::tensor::{CudaTensor, UploadStaging};

use cudarc::nvrtc::result::{compile_program, destroy_program, get_program_log};
use cudarc::nvrtc::sys::{
    nvrtcCreateProgram, nvrtcGetCUBIN, nvrtcGetCUBINSize, nvrtcProgram, nvrtcResult, nvrtcVersion,
};
use std::ffi::{CStr, CString, c_char, c_int};
use std::hash::BuildHasher;
use std::hash::Hasher;
use std::io::Write;
use std::path::{Path, PathBuf};

tract_core::declare_knob!(
    global TRACT_CUDA_POOL_RELEASE_THRESHOLD,
    usize,
    2 << 30,
    "Bytes of freed device memory CUDA keeps for the next allocations when a turn is \
     synchronized, rather than giving them back to the driver, where other processes find them. \
     0 leaves the pool to CUDA, which keeps none. Without a bound, inputs of varying sizes make the \
     memory kept grow."
);

tract_core::declare_knob!(
    global TRACT_CUDA_WAKE_LEAD,
    usize,
    0,
    "Launches ahead of the end of a turn at which the thread waiting for it wakes up. It sleeps \
     until then, and holds its processor from there to the end. 0 holds the processor all along, \
     which ends long turns sooner."
);

pub fn cuda_context() -> &'static TractCudaContext {
    static INSTANCE: OnceLock<TractCudaContext> = OnceLock::new();
    INSTANCE.get_or_init(|| {
        let ctxt = TractCudaContext::new().expect("Could not create CUDA context");
        tract_gpu::device::set_context(Box::new(ctxt.clone())).expect("Could not set CUDA context");
        ctxt
    })
}

thread_local! {
    /// The stream lent to the outermost [`with_cuda_stream`] running on this thread.
    static LENT_STREAM: RefCell<Option<Rc<TractCudaStream>>> = const { RefCell::new(None) };
}

/// The streams nobody runs on. There are as many streams as calls ever overlapped.
static IDLE_STREAMS: StreamPool = StreamPool(Mutex::new(Vec::new()));

/// The streams lent to all threads.
static RUNNING_STREAMS: Mutex<Vec<Arc<CudaStream>>> = Mutex::new(Vec::new());

/// Runs `f` on a CUDA stream no other thread runs on. Nested calls get the same one, so a turn holds
/// one stream from beginning to end, and two turns, on one thread or two, may get different ones.
///
/// The stream goes back to the pool however `f` ends, once the card is through with its work: what
/// `f` wrote is there for any stream to read.
pub fn with_cuda_stream<R>(f: impl FnOnce(&TractCudaStream) -> TractResult<R>) -> TractResult<R> {
    if let Some(stream) = lent_stream() {
        return f(&stream);
    }
    let loan = IDLE_STREAMS.lend()?;
    let result = lent_stream().context("No CUDA stream was lent").and_then(|stream| f(&stream))?;
    loan.give_back()?;
    Ok(result)
}

/// The stream this thread is running on, if any.
fn lent_stream() -> Option<Rc<TractCudaStream>> {
    LENT_STREAM.try_with(|stream| stream.borrow().clone()).ok().flatten()
}

/// Whether `stream` is the one this thread is running on.
pub fn runs_on(stream: &Arc<CudaStream>) -> bool {
    LENT_STREAM
        .try_with(|lent| lent.borrow().as_ref().is_some_and(|it| Arc::ptr_eq(&it.inner, stream)))
        .unwrap_or(false)
}

/// Makes `stream` wait for what the others are running now. A buffer allocated on `stream` is then
/// safe to free: no thread takes it up any more, but a turn on another stream may have launched work
/// on it.
pub fn wait_for_running_streams(stream: &Arc<CudaStream>) -> TractResult<()> {
    let running = lock(&RUNNING_STREAMS).clone();
    let mut waited = Ok(());
    for other in running.iter().filter(|it| !Arc::ptr_eq(it, stream)) {
        waited = waited.and(stream.join(other));
    }
    Ok(waited?)
}

/// Calls `f` on every stream this thread may touch: the one it runs on and the idle ones.
pub fn for_streams_at_hand(f: impl Fn(&TractCudaStream)) {
    if let Some(stream) = lent_stream() {
        f(&stream);
    }
    lock(&IDLE_STREAMS.0).iter().for_each(f);
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A stack: a stream that has just run has its workspaces and its products ready.
struct StreamPool(Mutex<Vec<TractCudaStream>>);

impl StreamPool {
    /// Lends this thread the last stream given back, or a new one, until the loan is dropped.
    fn lend(&self) -> TractResult<StreamLoan<'_>> {
        let idle = lock(&self.0).pop();
        let stream = match idle {
            Some(stream) => {
                stream.context().bind_to_thread()?;
                stream
            }
            None => TractCudaStream::new()?,
        };
        let inner = stream.inner.clone();
        LENT_STREAM.try_with(|lent| lent.replace(Some(Rc::new(stream))))?;
        lock(&RUNNING_STREAMS).push(inner);
        Ok(StreamLoan(self))
    }
}

struct StreamLoan<'a>(&'a StreamPool);

impl StreamLoan<'_> {
    /// Waits for the work of the stream and puts it back. A stream that fails to finish is dropped.
    fn give_back(&self) -> TractResult<()> {
        let Some(stream) = LENT_STREAM.take().and_then(Rc::into_inner) else { return Ok(()) };
        stream.profile_log.take();
        let finished = stream.synchronize();
        lock(&RUNNING_STREAMS).retain(|it| !Arc::ptr_eq(it, &stream.inner));
        finished.context("A CUDA stream did not finish its work")?;
        lock(&self.0.0).push(stream);
        Ok(())
    }
}

impl Drop for StreamLoan<'_> {
    fn drop(&mut self) {
        if let Err(e) = self.give_back() {
            log::warn!("tract-cuda: {e:?}");
        }
    }
}

#[derive(Debug, Clone)]
pub struct TractCudaContext {
    inner: Arc<CudaContext>,
    device_properties: cudaDeviceProp,
    cubin_dir: PathBuf,
    cubin_target: String,
    cached_modules: Arc<RwLock<HashMap<LibraryName, Arc<CudaModule>>>>,
    #[allow(clippy::type_complexity)]
    cached_pipelines: Arc<RwLock<HashMap<(LibraryName, String), Arc<CudaFunction>>>>,
    /// Streams allocate from a memory pool whose release threshold was left to tract.
    trims_pool: bool,
}

fn pool_attribute(context: &CudaContext, attribute: CUmemPool_attribute) -> TractResult<u64> {
    let mut value = 0u64;
    unsafe {
        let pool = result::device::get_mem_pool(context.cu_device())?;
        mem_pool::get_attribute(pool, attribute, (&raw mut value).cast())?;
    }
    Ok(value)
}

/// Makes the memory pool streams allocate from keep freed memory until it is trimmed, unless the
/// application has set the release threshold of that pool. Returns whether it did. Mapping memory
/// again costs more than running a small model.
fn take_over_pool(context: &CudaContext) -> TractResult<bool> {
    let release_threshold = CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD;
    if TRACT_CUDA_POOL_RELEASE_THRESHOLD.get() == 0
        || pool_attribute(context, release_threshold)? != 0
    {
        return Ok(false);
    }
    let mut threshold = u64::MAX;
    unsafe {
        let pool = result::device::get_mem_pool(context.cu_device())?;
        mem_pool::set_attribute(pool, release_threshold, (&raw mut threshold).cast())?;
    }
    Ok(true)
}

/// Gives back what the pool holds beyond `freed` bytes over the memory in use. CUDA would compare a
/// release threshold to all the memory of the pool, the weights of the models included. Does
/// nothing once the application sets that threshold.
fn trim_pool(context: &CudaContext, freed: usize) -> TractResult<()> {
    if pool_attribute(context, CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD)? != u64::MAX
    {
        return Ok(());
    }
    let reserved =
        pool_attribute(context, CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?;
    let used = pool_attribute(context, CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?;
    let kept = used.saturating_add(freed as u64);
    if reserved > kept {
        unsafe {
            let pool = result::device::get_mem_pool(context.cu_device())?;
            mem_pool::trim_to(pool, kept as usize)?;
        }
    }
    Ok(())
}

impl Deref for TractCudaContext {
    type Target = Arc<CudaContext>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl TractCudaContext {
    pub fn new() -> TractResult<Self> {
        let context =
            CudaContext::new(0).with_context(|| "Could not find system default CUDA device")?;

        // Each turn runs on its own stream over its own tensors; shared weights are read-only, and
        // `with_cuda_stream` waits for the turn before another stream reads what it wrote. cudarc's
        // automatic cross-stream SyncOnDrop event tracking (a CudaEvent per buffer use) is
        // therefore pure overhead.
        unsafe { context.disable_event_tracking() };
        let trims_pool = context.has_async_alloc()
            && take_over_pool(&context).unwrap_or_else(|e| {
                log::warn!("tract-cuda: memory is given back to the driver at each turn: {e:?}");
                false
            });

        let prop = get_device_prop(0)?;

        // Log device identity so users diagnosing a bad deploy can tell what their code actually
        // found. cudaDeviceProp::name is a C char array; be defensive about odd bytes.
        let name_bytes: Vec<u8> =
            prop.name.iter().take_while(|c| **c != 0).map(|c| *c as u8).collect();
        let device_name = String::from_utf8_lossy(&name_bytes);
        log::info!(
            "tract-cuda: device 0 = {:?}, compute capability {}.{}, {} MiB global mem",
            device_name,
            prop.major,
            prop.minor,
            prop.totalGlobalMem / (1024 * 1024),
        );

        if let Ok(rt) = cudarc::runtime::result::version::get_runtime_version() {
            let (ma, mi) = (rt / 1000, (rt % 1000) / 10);
            log::info!("tract-cuda: CUDA runtime (cudart) version {ma}.{mi}");
        } else {
            log::warn!("tract-cuda: cudaRuntimeGetVersion failed");
        }

        let (nvrtc_major, nvrtc_minor) = nvrtc_version()?;
        log::info!("tract-cuda: NVRTC version {nvrtc_major}.{nvrtc_minor}");
        let nvrtc = format!("nvrtc-{nvrtc_major}.{nvrtc_minor}");

        let ctxt = Self {
            inner: context,
            cubin_dir: cubin_dir().join(format!("sm_{}{}", prop.major, prop.minor)).join(&nvrtc),
            cubin_target: format!("{} {nvrtc}", nvrtc_target_opts(&prop).join(" ")),
            device_properties: prop,
            cached_modules: Arc::new(RwLock::new(HashMap::new())),
            cached_pipelines: Arc::new(RwLock::new(HashMap::new())),
            trims_pool,
        };
        ctxt.compile_cubins()?;
        ctxt.preload_pipelines()?;
        Ok(ctxt)
    }

    pub fn properties(&self) -> &cudaDeviceProp {
        &self.device_properties
    }

    fn cubin_path(&self, lib: LibraryName) -> PathBuf {
        lib.cubin_path(&self.cubin_dir, &self.cubin_target)
    }

    pub fn compile_cubins(&self) -> TractResult<()> {
        let capability = (self.device_properties.major, self.device_properties.minor);
        for lib in LibraryName::EAGER.into_iter().filter(|lib| lib.compiles_for(capability)) {
            self.compile_cubin(lib)?;
        }
        Ok(())
    }

    fn compile_cubin(&self, lib: LibraryName) -> TractResult<()> {
        if !self.cubin_dir.exists() {
            log::info!("Creating cache folder for CUDA cubins at {}", self.cubin_dir.display());
            std::fs::create_dir_all(&self.cubin_dir)
                .with_context(|| format!("Failed to create {}", self.cubin_dir.display()))?;
        }

        let out_path = self.cubin_path(lib);
        if out_path.exists() {
            return Ok(());
        }

        log::info!("Compiling {:?} to {}…", lib, out_path.display());

        let c_src =
            CString::new(lib.content()).context("Failed to make CString from CUDA source")?;
        let prog = unsafe {
            let mut prog = MaybeUninit::uninit();
            nvrtcCreateProgram(
                prog.as_mut_ptr(),
                c_src.as_ptr(),
                std::ptr::null(),
                1,
                &CString::new(COMMON_H)
                    .context("Failed to make CString from CUDA header")?
                    .as_ptr(),
                &CString::new("common.cuh")
                    .context("Failed to make CString from CUDA header name")?
                    .as_ptr(),
            )
            .result()?;
            prog.assume_init()
        };

        let nvrtc_opts = self.build_nvrtc_opts()?;
        if let Err(_e) = unsafe { compile_program::<String>(prog, &nvrtc_opts) } {
            let log = self.read_nvrtc_log(prog).unwrap_or_else(|_| "<no log>".into());
            let _ = unsafe { destroy_program(prog) };
            return Err(anyhow!("NVRTC compilation failed for {:?}:\n{}", lib, log));
        }

        let cubin = unsafe { self.get_cubin_bytes(prog) }
            .with_context(|| format!("Failed to extract CUBIN for {:?}", lib))?;

        unsafe { destroy_program(prog) }.context("nvrtcDestroyProgram failed")?;

        write_atomically(&out_path, &cubin)
    }

    /// Build NVRTC options: GPU arch + include paths for the CUDA toolkit's host/device
    /// headers and the CCCL (libcudacxx) tree. Both are required because NVRTC in
    /// CUDA 13 does not intercept `<cuda_fp16.h>`, `<math_constants.h>`, or any of
    /// the libcudacxx headers — they have to be reachable on disk via `-I`. On
    /// Debian/Ubuntu the matching packages are `cuda-cccl-<ver>` and
    /// `cuda-cudart-dev-<ver>`.
    fn build_nvrtc_opts(&self) -> TractResult<Vec<String>> {
        let cuda_inc = resolve_toolkit_include_dir()?;
        log::info!("tract-cuda: toolkit include dir {}", cuda_inc.display());

        let cccl_root = find_cccl_root(&cuda_inc)?;
        log::info!("tract-cuda: CCCL root {}", cccl_root.display());

        // `cuda_fp16.h` is already checked as the sentinel in resolve_toolkit_include_dir.
        // Check the other non-CCCL header we rely on for the same fail-fast reason.
        let math_hdr = cuda_inc.join("math_constants.h");
        if !math_hdr.exists() {
            bail!(
                "Required header {} not found. Install cuda-cudart-dev-{}.",
                math_hdr.display(),
                cuda_pkg_suffix(),
            );
        }

        let mut opts = nvrtc_target_opts(&self.device_properties);
        opts.push(format!("-I{}", cuda_inc.display()));
        opts.push(format!("-I{}", cccl_root.display()));
        log::info!("tract-cuda: NVRTC opts = {opts:?}");
        Ok(opts)
    }

    /// Read the NVRTC program log as String.
    fn read_nvrtc_log(&self, prog: nvrtcProgram) -> TractResult<String> {
        let buf: Vec<c_char> =
            unsafe { get_program_log(prog).context("nvrtcGetProgramLog failed") }?;

        let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len()) };

        match CStr::from_bytes_until_nul(bytes) {
            Ok(cstr) => Ok(cstr.to_string_lossy().into_owned()),
            Err(_) => Ok(String::from_utf8_lossy(bytes).into_owned()),
        }
    }

    /// Extract CUBIN bytes from an NVRTC program.
    unsafe fn get_cubin_bytes(&self, prog: nvrtcProgram) -> TractResult<Vec<u8>> {
        let mut len: usize = 0;
        let res = unsafe { nvrtcGetCUBINSize(prog, &mut len as *mut usize) };
        if res != nvrtcResult::NVRTC_SUCCESS {
            return Err(anyhow!("nvrtcGetCUBINSize failed ({:?})", res));
        }

        let mut cubin = vec![0u8; len];
        let res = unsafe { nvrtcGetCUBIN(prog, cubin.as_mut_ptr() as *mut c_char) };
        if res != nvrtcResult::NVRTC_SUCCESS {
            return Err(anyhow!("nvrtcGetCUBIN failed ({:?})", res));
        }
        Ok(cubin)
    }

    pub fn preload_pipelines(&self) -> TractResult<()> {
        for ew_func in crate::kernels::element_wise::all_functions() {
            let _ = self.load_pipeline(LibraryName::ElementWise, ew_func);
        }
        for func in crate::kernels::silu_mul::SiluMul::all_functions() {
            let _ = self.load_pipeline(LibraryName::ElementWise, func);
        }
        for func in crate::kernels::biased_gelu::BiasedGelu::all_functions() {
            let _ = self.load_pipeline(LibraryName::ElementWise, func);
        }

        for bin_func in crate::kernels::binary::all_functions() {
            let _ = self.load_pipeline(LibraryName::Binary, bin_func);
        }

        for arr_func in crate::kernels::array::all_functions() {
            let _ = self.load_pipeline(LibraryName::Array, arr_func);
        }

        for nn_func in crate::kernels::nn::all_functions() {
            let _ = self.load_pipeline(LibraryName::NN, nn_func);
        }

        Ok(())
    }

    pub fn load_library(&self, name: &LibraryName) -> TractResult<Arc<CudaModule>> {
        {
            let cache = self.cached_modules.read().map_err(|e| anyhow!("{:?}", e))?;
            if let Some(module) = cache.get(name) {
                return Ok(module.clone());
            }
        }

        let mut cache = self.cached_modules.write().map_err(|e| anyhow!("{:?}", e))?;
        if let Some(module) = cache.get(name) {
            return Ok(module.clone());
        }
        self.compile_cubin(*name)?;
        let module = self.inner.load_module(Ptx::from_file(self.cubin_path(*name)))?;
        cache.insert(*name, module.clone());

        Ok(module)
    }

    pub fn load_pipeline(
        &self,
        library_name: LibraryName,
        func_name: String,
    ) -> TractResult<Arc<CudaFunction>> {
        self.load_pipeline_with(library_name, func_name, |_| Ok(()))
    }

    /// Like `load_pipeline`, running `prepare` once on the function when it is first loaded,
    /// before any caller can launch it: the place to set per-function driver attributes, which
    /// persist for the process.
    pub fn load_pipeline_with(
        &self,
        library_name: LibraryName,
        func_name: String,
        prepare: impl FnOnce(&CudaFunction) -> TractResult<()>,
    ) -> TractResult<Arc<CudaFunction>> {
        // Check pipeline cache
        let key = (library_name, func_name.to_string());
        {
            let cache = self.cached_pipelines.read().map_err(|e| anyhow!("{:?}", e))?;
            if let Some(f) = cache.get(&key) {
                return Ok(f.clone());
            }
        }

        // Load module + function
        let module = self.load_library(&library_name)?;
        let func =
            module.load_function(&func_name).map_err(|e| anyhow!("{e}")).with_context(|| {
                format!(
                    "Failed to load function `{func_name}` from library `{}`",
                    self.cubin_path(library_name).display()
                )
            })?;

        prepare(&func)?;
        let func = Arc::new(func);

        // Store in cache
        let mut cache = self.cached_pipelines.write().map_err(|e| anyhow!("{:?}", e))?;
        cache.insert(key, func.clone());

        Ok(func)
    }
}

impl DeviceContext for TractCudaContext {
    fn eager_readback_bytes(&self) -> usize {
        128 << 10
    }

    fn synchronize(&self) -> TractResult<()> {
        with_cuda_stream(|stream| stream.synchronize())?;
        if self.trims_pool {
            trim_pool(self, TRACT_CUDA_POOL_RELEASE_THRESHOLD.get())?;
        }
        Ok(())
    }

    fn tensor_to_device(&self, tensor: TValue) -> TractResult<Box<dyn OwnedDeviceTensor>> {
        ensure!(crate::kernels::is_cuda_dt(tensor.datum_type()));
        Ok(Box::new(CudaTensor::from_tensor(&tensor)?))
    }

    fn uninitialized_device_tensor(
        &self,
        shape: &[usize],
        dt: DatumType,
    ) -> TractResult<Box<dyn OwnedDeviceTensor>> {
        Ok(Box::new(CudaTensor::uninitialized_dt(shape, dt)?))
    }

    fn uninitialized_device_exotic_tensor(
        &self,
        exotic_fact: Box<dyn ExoticFact>,
    ) -> TractResult<Box<dyn OwnedDeviceTensor>> {
        Ok(Box::new(CudaTensor::uninitialized_exotic(exotic_fact)?))
    }

    fn copy_nd(
        &self,
        input: &DeviceTensor,
        input_offset: usize,
        input_strides: &[isize],
        output: &DeviceTensor,
        output_offset: usize,
        output_shape: &[usize],
        output_strides: &[isize],
    ) -> TractResult<()> {
        crate::kernels::array::cuda_copy_nd_dispatch(
            input,
            input_offset,
            input_strides,
            output,
            output_offset,
            output_shape,
            output_strides,
        )
    }
}

/// A recorded GPU kernel timing entry: start/end events tagged with a node_id.
pub struct GpuProfileEntry {
    pub node_id: usize,
    pub start: CudaEvent,
    pub end: CudaEvent,
}

pub struct TractCudaStream {
    inner: Arc<CudaStream>,
    cublas: CudaBlas,
    cublas_lt: RefCell<Option<CublasLt>>,
    cudnn: Arc<Cudnn>,
    /// When Some, kernel launches record start/end events here.
    profile_log: RefCell<Option<Vec<GpuProfileEntry>>>,
    /// The node_id currently being evaluated (set by the profiling harness).
    current_node_id: Cell<usize>,
    cudnn_workspace: RefCell<Option<CudaSlice<u8>>>,
    upload_staging: RefCell<Option<UploadStaging>>,
    pub(crate) conv_scratch: RefCell<ConvScratch>,
    turn: TurnProgress,
}

/// How far the launches of the turn a stream runs are.
#[derive(Default)]
struct TurnProgress {
    /// None out of a turn.
    launches: Cell<Option<usize>>,
    /// The launch after which a waiting thread wakes up.
    wake_after: Cell<Option<usize>>,
    wake: RefCell<Option<CudaEvent>>,
    is_wake_ahead: Cell<bool>,
}

/// Leaves the turn when dropped, whether it ends, fails or panics.
struct StopCounting<'a>(&'a TurnProgress);

impl Drop for StopCounting<'_> {
    fn drop(&mut self) {
        self.0.launches.set(None);
    }
}

// SAFETY: the stream comes with the handles of cuDNN and cuBLASLt made for it, and with all that
// refers to them: products and descriptors ready to launch. None holds state of the thread that made
// it, and NVIDIA only asks that no two threads use a handle at the same time. The pool lends a stream
// to one thread at a time, and nothing outside it keeps a handle between two loans.
unsafe impl Send for TractCudaStream {}

impl TractCudaStream {
    fn new() -> TractResult<TractCudaStream> {
        let stream = cuda_context().new_stream().context("Could not create a CUDA stream")?;
        let cublas = CudaBlas::new(stream.clone()).context(
            "CudaBlas::new failed: libcublas loaded but the handle could not be created",
        )?;
        let cudnn = Cudnn::new(stream.clone()).context(
            "Cudnn::new failed: libcudnn loaded but the handle could not be created. \
             Version mismatch between libcudnn and the CUDA runtime is the most common cause.",
        )?;

        log_library_versions_once();

        Ok(TractCudaStream {
            inner: stream,
            cublas,
            cublas_lt: RefCell::new(None),
            cudnn,
            profile_log: RefCell::new(None),
            current_node_id: Cell::new(0),
            cudnn_workspace: RefCell::new(None),
            upload_staging: RefCell::new(None),
            conv_scratch: RefCell::default(),
            turn: TurnProgress::default(),
        })
    }

    /// Runs a turn expected to make as many launches as `launches` holds, and leaves there how many
    /// it made. A turn within another one is part of it.
    pub(crate) fn run_turn(
        &self,
        launches: &AtomicUsize,
        turn: impl FnOnce() -> TractResult<()>,
    ) -> TractResult<()> {
        if self.turn.launches.get().is_some() {
            return turn();
        }
        let lead = TRACT_CUDA_WAKE_LEAD.get();
        let expected = launches.load(Ordering::Relaxed);
        self.turn.wake_after.set((lead > 0 && expected / 4 >= lead).then(|| expected - lead));
        self.turn.is_wake_ahead.set(false);
        self.turn.launches.set(Some(0));
        let _count = StopCounting(&self.turn);
        turn()?;
        launches.store(self.turn.launches.get().unwrap_or(0), Ordering::Relaxed);
        Ok(())
    }

    /// To call after each launch.
    pub(crate) fn count_launch(&self) -> TractResult<()> {
        let Some(launches) = self.turn.launches.get().map(|it| it + 1) else { return Ok(()) };
        self.turn.launches.set(Some(launches));
        if self.turn.wake_after.get() == Some(launches) {
            let mut wake = self.turn.wake.borrow_mut();
            if wake.is_none() {
                let flags = Some(CUevent_flags::CU_EVENT_BLOCKING_SYNC);
                *wake = Some(self.inner.context().new_event(flags)?);
            }
            wake.as_ref().unwrap().record(&self.inner)?;
            self.turn.is_wake_ahead.set(true);
        }
        Ok(())
    }

    /// Waits for all that was launched, asleep as long as [`TRACT_CUDA_WAKE_LEAD`] allows.
    pub fn synchronize(&self) -> TractResult<()> {
        if self.turn.is_wake_ahead.take()
            && let Some(wake) = &*self.turn.wake.borrow()
        {
            wake.synchronize()?;
        }
        Ok(self.inner.synchronize()?)
    }

    /// The pinned buffers weights are uploaded through, allocated on first use and kept until
    /// [`release_upload_staging`](Self::release_upload_staging).
    pub fn upload_staging(&self) -> TractResult<RefMut<'_, UploadStaging>> {
        let mut staging = self.upload_staging.borrow_mut();
        if staging.is_none() {
            *staging = Some(UploadStaging::new(self.inner.context())?);
        }
        Ok(RefMut::map(staging, |s| s.as_mut().unwrap()))
    }

    /// Frees the upload staging once its copies have completed.
    pub fn release_upload_staging(&self) {
        self.upload_staging.borrow_mut().take();
    }

    pub fn cublas(&self) -> &CudaBlas {
        &self.cublas
    }

    /// The stream's cuBLASLt handle, with its workspace, created on first use.
    pub fn cublas_lt(&self) -> TractResult<RefMut<'_, CublasLt>> {
        let mut lt = self.cublas_lt.borrow_mut();
        if lt.is_none() {
            let properties = cuda_context().properties();
            let capability = (properties.major, properties.minor);
            *lt = Some(CublasLt::new(&self.inner, capability).context("No cuBLASLt handle")?);
        }
        Ok(RefMut::map(lt, |lt| lt.as_mut().unwrap()))
    }

    pub(crate) fn cudnn(&self) -> &Arc<Cudnn> {
        &self.cudnn
    }

    /// Scratch for cuDNN calls, shared by every op on this stream: stream ordering
    /// serializes its users. Grows to the largest `size` requested and is kept.
    /// `None` when `size` is 0.
    pub fn cudnn_workspace(&self, size: usize) -> TractResult<Option<RefMut<'_, CudaSlice<u8>>>> {
        if size == 0 {
            return Ok(None);
        }
        let mut ws = self.cudnn_workspace.borrow_mut();
        if ws.as_ref().is_none_or(|ws| ws.len() < size) {
            // Free the old buffer first so the peak is not old + new.
            *ws = None;
            *ws = Some(self.inner.alloc_zeros::<u8>(size)?);
        }
        Ok(Some(RefMut::map(ws, |ws| ws.as_mut().unwrap())))
    }

    /// Enable GPU profiling, until the stream goes back to the pool. Kernel launches will record
    /// timing events.
    pub fn enable_profiling(&self) {
        *self.profile_log.borrow_mut() = Some(Vec::new());
    }

    /// Set the current node being evaluated (used by the profiling harness).
    pub fn set_current_node(&self, node_id: usize) {
        self.current_node_id.set(node_id);
    }

    /// Returns true if profiling is active.
    pub fn is_profiling(&self) -> bool {
        self.profile_log.borrow().is_some()
    }

    /// Record a start/end event pair around a kernel launch.
    /// Call this from `TractLaunchArgs::launch()` when profiling is active.
    pub fn record_profile_events(&self) -> TractResult<Option<(CudaEvent, CudaEvent)>> {
        rule_if!(self.is_profiling());
        let flags = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
        let start = self.inner.record_event(flags)?;
        Ok(Some((start, self.inner.context().new_event(flags)?)))
    }

    /// Finish recording a profile entry (call after kernel launch).
    pub fn finish_profile_entry(&self, start: CudaEvent, end: CudaEvent) -> TractResult<()> {
        end.record(&self.inner)?;
        let node_id = self.current_node_id.get();
        self.profile_log.borrow_mut().as_mut().unwrap().push(GpuProfileEntry {
            node_id,
            start,
            end,
        });
        Ok(())
    }

    /// Drain all recorded profile entries. Caller should synchronize first.
    pub fn drain_profile(&self) -> Option<Vec<GpuProfileEntry>> {
        self.profile_log.borrow_mut().as_mut().map(std::mem::take)
    }
}

impl Deref for TractCudaStream {
    type Target = Arc<CudaStream>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// Write `bytes` to `path` so that readers, possibly on other machines sharing the
/// filesystem, see either no file or the complete one: the cache trusts any cubin it finds.
fn write_atomically(path: &Path, bytes: &[u8]) -> TractResult<()> {
    let nonce = std::hash::RandomState::new().build_hasher().finish();
    let tmp_path = path.with_extension(format!("{nonce:016x}.tmp"));
    let written = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .and_then(|mut f| f.write_all(bytes).and_then(|_| f.sync_all()))
        .and_then(|_| std::fs::rename(&tmp_path, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    written.with_context(|| format!("Failed to write {}", path.display()))
}

fn nvrtc_version() -> TractResult<(c_int, c_int)> {
    let (mut major, mut minor) = (0, 0);
    unsafe { nvrtcVersion(&mut major, &mut minor) }.result()?;
    Ok((major, minor))
}

/// NVRTC options that shape the generated code, as opposed to where headers are found.
fn nvrtc_target_opts(prop: &cudaDeviceProp) -> Vec<String> {
    vec!["--std=c++17".into(), format!("--gpu-architecture=sm_{}{}", prop.major, prop.minor)]
}

/// Resolve a CUDA toolkit root containing an `include/` directory, if any is available.
/// Returns `None` on runtime-only deploys where the toolkit isn't installed — callers are
/// expected to rely on NVRTC's built-in headers in that case and may still succeed.
fn resolve_cuda_home() -> Option<(&'static str, PathBuf)> {
    if let Some(v) = std::env::var_os("CUDA_HOME") {
        let p = PathBuf::from(v);
        log::debug!("tract-cuda: CUDA_HOME env var set, using {}", p.display());
        return Some(("CUDA_HOME env", p));
    }
    if let Some(v) = std::env::var_os("CUDA_PATH") {
        let p = PathBuf::from(v);
        log::debug!("tract-cuda: CUDA_PATH env var set, using {}", p.display());
        return Some(("CUDA_PATH env", p));
    }
    let default = Path::new("/usr/local/cuda");
    if default.exists() {
        log::debug!("tract-cuda: /usr/local/cuda exists, using that as CUDA_HOME");
        return Some(("default /usr/local/cuda", default.to_path_buf()));
    }
    if let Ok(nvcc) = std::process::Command::new("which").arg("nvcc").output()
        && nvcc.status.success()
    {
        let stdout = String::from_utf8_lossy(&nvcc.stdout);
        let p = Path::new(stdout.trim());
        if let Some(root) = p.parent().and_then(|bin| bin.parent()) {
            log::debug!(
                "tract-cuda: inferred CUDA_HOME {} from nvcc at {}",
                root.display(),
                p.display()
            );
            return Some(("inferred from `which nvcc`", root.to_path_buf()));
        }
    }
    log::debug!(
        "tract-cuda: no CUDA_HOME found (env vars unset, /usr/local/cuda absent, nvcc not in PATH)"
    );
    None
}

/// Resolve the toolkit include dir — the directory that holds `cuda_fp16.h`. CUDA 13
/// ships headers under `<root>/targets/<arch>-<os>/include/` and usually symlinks
/// `<root>/include/` to it, but minimal installs can skip that symlink; probe both.
fn resolve_toolkit_include_dir() -> TractResult<PathBuf> {
    let Some((_, cuda_home)) = resolve_cuda_home() else {
        let ver = cuda_pkg_suffix();
        bail!(
            "No CUDA toolkit root found. Tract's NVRTC kernels need the toolkit's \
             host/device headers (apt: cuda-cudart-dev-{ver}) plus CCCL (apt: \
             cuda-cccl-{ver}). Set CUDA_HOME if the toolkit is installed somewhere \
             other than /usr/local/cuda."
        );
    };

    let sentinel = "cuda_fp16.h";
    let mut candidates = vec![cuda_home.join("include")];
    let targets = cuda_home.join("targets");
    if targets.exists()
        && let Ok(entries) = std::fs::read_dir(&targets)
    {
        for entry in entries.flatten() {
            candidates.push(entry.path().join("include"));
        }
    }

    let mut tried: Vec<PathBuf> = Vec::new();
    for cand in &candidates {
        let probe = cand.join(sentinel);
        let found = probe.exists();
        log::debug!("tract-cuda: toolkit-inc probe {} exists={found}", probe.display());
        tried.push(probe);
        if found {
            return Ok(cand.clone());
        }
    }

    bail!(
        "Could not find a toolkit include dir containing {sentinel}. Tried:\n  - {}\nInstall \
         cuda-cudart-dev-{}.",
        tried.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join("\n  - "),
        cuda_pkg_suffix(),
    )
}

/// Locate the CCCL (libcudacxx) include root that contains `cuda/std/cstdint`. Probes
/// under the given toolkit include dir: `cccl/`, `libcudacxx/include/`, then the dir
/// itself (pre-13 layout).
fn find_cccl_root(cuda_inc: &Path) -> TractResult<PathBuf> {
    let sentinel = Path::new("cuda").join("std").join("cstdint");
    let mut tried: Vec<PathBuf> = Vec::new();

    for cand in
        [cuda_inc.join("cccl"), cuda_inc.join("libcudacxx").join("include"), cuda_inc.to_path_buf()]
    {
        let probe_path = cand.join(&sentinel);
        let found = probe_path.exists();
        log::debug!("tract-cuda: CCCL probe {} exists={found}", probe_path.display());
        tried.push(probe_path);
        if found {
            return Ok(cand);
        }
    }

    bail!(
        "CCCL/libcudacxx headers not found. Tract's NVRTC kernels need <cuda/std/cstdint> and \
         <cuda/std/type_traits>. Tried:\n  - {}\nInstall the CCCL headers (apt: cuda-cccl-{}).",
        tried.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join("\n  - "),
        cuda_pkg_suffix(),
    )
}

/// Package suffix used by the NVIDIA apt repo, e.g. `13-0` for cudart 13.0. We prefer the
/// runtime's actual cudart version when it's already loaded (via cudarc) — that aligns with
/// whatever is installed on this host — and fall back to the feature-gated minimum
/// (`REQUIRED_CUDA_API`) otherwise.
fn cuda_pkg_suffix() -> String {
    let v = cudarc::runtime::result::version::get_runtime_version()
        .unwrap_or(crate::utils::REQUIRED_CUDA_API);
    format!("{}-{}", v / 1000, (v % 1000) / 10)
}

/// Log cuBLAS / cuDNN / cudart versions and device property summary at INFO level, exactly once
/// per process. Called from every `TractCudaStream::new`, but the `OnceLock` guard ensures we
/// don't spam the log.
fn log_library_versions_once() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        let cudnn_v = cudarc::cudnn::result::get_version();
        log::info!(
            "tract-cuda: cuDNN version {}.{}.{} (raw {cudnn_v})",
            cudnn_v / 1000,
            (cudnn_v % 1000) / 100,
            cudnn_v % 100,
        );

        // cuBLAS exposes cublasGetVersion_v2(handle, *int). We don't plumb a handle here, but
        // cublasGetCudartVersion is no-arg and reports the cudart version cuBLAS was built
        // against — which is the interesting diagnostic when debugging a cuBLAS/cudart mismatch.
        let cublas_cudart = unsafe { cudarc::cublas::sys::cublasGetCudartVersion() };
        log::info!(
            "tract-cuda: cuBLAS was built against cudart {}.{}",
            cublas_cudart / 1000,
            (cublas_cudart % 1000) / 10,
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use tract_gpu::tensor::IntoDevice;

    fn lent_to(pool: &StreamPool) -> TractResult<usize> {
        let _loan = pool.lend()?;
        Ok(lent_stream().context("Nothing lent")?.cu_stream() as usize)
    }

    #[test]
    fn a_stream_goes_from_one_thread_to_the_next() -> TractResult<()> {
        cuda_context();
        let pool = StreamPool(Mutex::new(vec![]));
        let first = lent_to(&pool)?;
        std::thread::scope(|scope| {
            for _ in 0..3 {
                let other = scope.spawn(|| lent_to(&pool)).join().unwrap()?;
                ensure!(other == first);
            }
            TractResult::Ok(())
        })?;
        let overlapping = {
            let _loan = pool.lend()?;
            std::thread::scope(|scope| scope.spawn(|| lent_to(&pool)).join().unwrap())?
        };
        assert_ne!(overlapping, first);
        assert_eq!(lock(&pool.0).len(), 2);
        assert_eq!(lent_to(&pool)?, first);
        Ok(())
    }

    #[test]
    fn a_stream_comes_back_from_an_error_and_from_a_panic() -> TractResult<()> {
        cuda_context();
        let nested = |fail: &dyn Fn() -> TractResult<()>| {
            with_cuda_stream(|_| {
                let outer = lent_stream().context("Nothing lent")?;
                with_cuda_stream(|inner| {
                    ensure!(Arc::ptr_eq(inner, &outer));
                    fail()
                })
            })
        };
        assert!(nested(&|| bail!("failed")).is_err());
        assert!(lent_stream().is_none());
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            nested(&|| panic!("a kernel panicked"))
        }));
        assert!(panicked.is_err());
        assert!(lent_stream().is_none());
        nested(&|| Ok(()))
    }

    /// A turn records its wake-up when it goes on at least as long as the one before, less the lead.
    #[test]
    fn a_turn_wakes_its_thread_ahead_of_the_end() -> TractResult<()> {
        let scope = tract_core::knobs::KnobScope::for_tests([("TRACT_CUDA_WAKE_LEAD", "16")])?;
        scope.enter(|| {
            with_cuda_stream(|stream| {
                let expected = AtomicUsize::new(0);
                for (launches, wakes) in
                    [(80, false), (80, true), (70, true), (40, false), (80, false), (80, true)]
                {
                    stream.run_turn(&expected, || {
                        stream.run_turn(&AtomicUsize::new(80), || Ok(()))?;
                        (0..launches).try_for_each(|_| stream.count_launch())
                    })?;
                    ensure!(expected.load(Ordering::Relaxed) == launches);
                    ensure!(stream.turn.is_wake_ahead.get() == wakes);
                    stream.synchronize()?;
                    ensure!(!stream.turn.is_wake_ahead.get());
                }
                let failed = stream.run_turn(&expected, || {
                    (0..70).try_for_each(|_| stream.count_launch())?;
                    bail!("failed")
                });
                ensure!(failed.is_err() && stream.turn.is_wake_ahead.get());
                ensure!(expected.load(Ordering::Relaxed) == 80);
                let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    stream.run_turn(&expected, || panic!("a kernel panicked"))
                }));
                ensure!(panicked.is_err());
                ensure!(!stream.turn.is_wake_ahead.get() && stream.turn.launches.get().is_none());
                Ok(())
            })
        })
    }

    /// A buffer one stream allocated drops while another still copies it: its memory must not serve
    /// the next allocation of the first before the copies are over, whichever thread drops it.
    #[test]
    fn a_buffer_outlives_the_copies_of_another_stream() -> TractResult<()> {
        cuda_context();
        let (first, second) = (StreamPool(Mutex::new(vec![])), StreamPool(Mutex::new(vec![])));
        let len = 8 << 20;
        let on_first = |value: u8| -> TractResult<DeviceTensor> {
            let _loan = first.lend()?;
            tensor1(&vec![value; len]).into_device()
        };
        let copy = |from: &DeviceTensor| -> TractResult<DeviceTensor> {
            let to = DeviceTensor::uninitialized_dt(from.datum_type(), from.shape())?;
            cuda_context().copy_nd(from, 0, &[1], &to, 0, &[len], &[1])?;
            Ok(to)
        };
        let twos = on_first(2)?;
        let overwrite = || {
            let _loan = first.lend()?;
            copy(&twos).map(|_| ())
        };
        let drop_here = |state: DeviceTensor| drop(state);
        let drop_without_a_stream = |state: DeviceTensor| {
            std::thread::scope(|scope| scope.spawn(|| drop(state)).join().unwrap())
        };
        let drop_on_first = |state: DeviceTensor| {
            let drop_in_a_loan = || {
                let _loan = first.lend().unwrap();
                drop(state);
            };
            std::thread::scope(|scope| scope.spawn(drop_in_a_loan).join().unwrap())
        };
        let drops: [&dyn Fn(DeviceTensor); 3] =
            [&drop_here, &drop_without_a_stream, &drop_on_first];
        for drop_state in drops {
            let state = on_first(1)?;
            let _loan = second.lend()?;
            for _ in 0..320 {
                copy(&state)?;
            }
            let copied = copy(&state)?;
            drop_state(state);
            std::thread::scope(|scope| scope.spawn(overwrite).join().unwrap())?;
            ensure!(copied.to_host()?.to_plain_array_view::<u8>()?.iter().all(|it| *it == 1));
        }
        Ok(())
    }

    /// The tests running at the same time take from the same pool between the free and the reads,
    /// far less than half of `size`.
    #[test]
    fn freed_memory_is_kept_up_to_a_bound() -> TractResult<()> {
        let context = cuda_context();
        if !context.trims_pool {
            return Ok(());
        }
        let size = 256 << 20;
        let read = |attribute| pool_attribute(context, attribute);
        let held_after_free = |freed: usize| -> TractResult<u64> {
            with_cuda_stream(|stream| {
                drop(context.uninitialized_device_tensor(&[size], u8::datum_type())?);
                Ok(stream.synchronize()?)
            })?;
            trim_pool(context, freed)?;
            let reserved = read(CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?;
            let used = read(CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?;
            Ok(reserved.saturating_sub(used))
        };
        ensure!(held_after_free(usize::MAX)? >= size as u64 / 2);
        ensure!(held_after_free(0)? < size as u64 / 2);
        Ok(())
    }

    /// The kernels a context needs to start compile for the cards before sm_80.
    #[test]
    fn eager_libraries_compile_for_turing() -> TractResult<()> {
        let mut context = cuda_context().clone();
        (context.device_properties.major, context.device_properties.minor) = (7, 5);
        context.cubin_dir =
            std::env::temp_dir().join(format!("tract-cuda-sm75-{}", std::process::id()));
        let compiled = context.compile_cubins();
        let _ = std::fs::remove_dir_all(&context.cubin_dir);
        compiled
    }
}
