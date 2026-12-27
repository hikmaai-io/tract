use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex};

#[cfg(feature = "multithread-mm")]
use crate::spin_pool::SpinPool;
#[cfg(feature = "multithread-mm")]
use rayon::{ThreadPool, ThreadPoolBuilder};

use tract_data::internal::vector_size;
use tract_data::internal::{Tensor, TensorView, TensorViewMut, TractResult, bail, ensure};

use crate::BinFn;

#[derive(Debug, Clone, Default)]
pub enum Executor {
    #[default]
    SingleThread,
    #[cfg(feature = "multithread-mm")]
    MultiThread(Arc<ThreadPool>),
    /// Use rayon's GLOBAL thread pool — the one set up by
    /// `wasm_bindgen_rayon::init_thread_pool` on `wasm32-unknown-unknown`,
    /// or rayon's auto-initialised default on native.
    ///
    /// Exists because `Arc<rayon::ThreadPool>` cannot be constructed on
    /// `wasm32-unknown-unknown`: rayon's default `spawn_handler` calls
    /// `std::thread::spawn`, which is unsupported there. The only working
    /// route is rayon's global pool, accessed via `into_par_iter` directly.
    #[cfg(feature = "multithread-mm")]
    RayonGlobal,
    /// A [`SpinPool`]: persistent workers that spin between regions, the
    /// calling thread taking part in each one.
    #[cfg(feature = "multithread-mm")]
    Spin(Arc<SpinPool>),
}

impl Executor {
    #[cfg(feature = "multithread-mm")]
    pub fn multithread(n: usize) -> Executor {
        Executor::multithread_with_name(n, "tract-default")
    }

    /// A private `n`-thread rayon pool.
    ///
    /// On wasm targets that cannot spawn threads (`wasm32-wasip1`,
    /// `wasm32-unknown-unknown`) this quietly returns [`Executor::RayonGlobal`]
    /// instead: the pool `wasm_bindgen_rayon` set up if there is one, else
    /// rayon's current-thread fallback, so callers need no wasm special case.
    #[cfg(feature = "multithread-mm")]
    pub fn multithread_with_name(n: usize, name: &str) -> Executor {
        Self::try_multithread_with_name(n, name).unwrap_or_else(|e| panic!("{e:?}"))
    }

    /// [`Executor::multithread_with_name`], with an error when the threads cannot be started.
    #[cfg(feature = "multithread-mm")]
    pub fn try_multithread_with_name(n: usize, name: &str) -> TractResult<Executor> {
        let name = name.to_string();
        match ThreadPoolBuilder::new()
            .thread_name(move |n| format!("{name}-{n}"))
            .num_threads(n)
            .build()
        {
            Ok(pool) => Ok(Executor::MultiThread(Arc::new(pool))),
            Err(_) if cfg!(target_family = "wasm") => Ok(Executor::RayonGlobal),
            Err(e) => bail!("Failed to build a {n}-thread pool: {e}"),
        }
    }

    /// An `n`-thread [`SpinPool`]: the caller plus `n - 1` workers.
    ///
    /// Unless `TRACT_SPIN_POOL_SPIN_US` fixes the spin, building the pool
    /// times a mid-size f32 matmul on one thread and on the pool, and moves the
    /// pool to [`SpinPool::narrow_spin`] when the split is less than 1.3 times
    /// faster.
    ///
    /// On wasm targets that cannot spawn threads this returns
    /// [`Executor::RayonGlobal`], as [`Executor::multithread_with_name`] does.
    #[cfg(feature = "multithread-mm")]
    pub fn spin(n: usize) -> Executor {
        match SpinPool::new(n, "tract-spin") {
            Ok(pool) => {
                let pool = Arc::new(pool);
                if n > 1
                    && !pool.spin_is_fixed()
                    && split_matmul_speedup(Executor::Spin(pool.clone())).is_some_and(|s| s < 1.3)
                {
                    pool.narrow_spin();
                }
                Executor::Spin(pool)
            }
            Err(_) if cfg!(target_family = "wasm") => Executor::RayonGlobal,
            Err(e) => panic!("Failed to build a {n}-thread spin pool: {e}"),
        }
    }

    /// Threads a parallel region of this executor runs on.
    pub fn threads(&self) -> usize {
        match self {
            Executor::SingleThread => 1,
            #[cfg(feature = "multithread-mm")]
            Executor::MultiThread(pool) => pool.current_num_threads().max(1),
            #[cfg(feature = "multithread-mm")]
            Executor::RayonGlobal => rayon::current_num_threads().max(1),
            #[cfg(feature = "multithread-mm")]
            Executor::Spin(pool) => pool.threads(),
        }
    }

    /// [`current_threading_element_threshold`] as it applies to this executor.
    #[cfg(feature = "multithread-mm")]
    fn element_threshold(&self) -> usize {
        match self {
            Executor::Spin(_) => least_element_threshold(),
            _ => current_threading_element_threshold(),
        }
    }
}

static DEFAULT_EXECUTOR: Mutex<Executor> = Mutex::new(Executor::SingleThread);
// Mirrors `DEFAULT_EXECUTOR` being `SingleThread`, so the common case reads no lock.
static DEFAULT_IS_SINGLE_THREAD: AtomicBool = AtomicBool::new(true);

thread_local! {
    static TLS_EXECUTOR_OVERRIDE: RefCell<Option<Executor>> = Default::default();
}

/// Threads in the executor that will run an op. One when tract is single-threaded.
///
/// Read at kernel-pick time, which is before the rayon install at dispatch, so
/// the Apple matrix policy can score a kernel by the pool that will run it.
pub fn current_executor_threads() -> usize {
    current_tract_executor().threads()
}

pub fn current_tract_executor() -> Executor {
    if let Some(over_ride) = TLS_EXECUTOR_OVERRIDE.with_borrow(|tls| tls.clone()) {
        over_ride
    } else if DEFAULT_IS_SINGLE_THREAD.load(Ordering::Acquire) {
        Executor::SingleThread
    } else {
        DEFAULT_EXECUTOR.lock().unwrap().clone()
    }
}

pub fn set_default_executor(executor: Executor) {
    let mut default = DEFAULT_EXECUTOR.lock().unwrap();
    DEFAULT_IS_SINGLE_THREAD.store(matches!(executor, Executor::SingleThread), Ordering::Release);
    *default = executor;
}

/// How many times faster a 128x768x768 f32 matmul runs on `executor` than on
/// one thread, from the best of three runs each, or `None` where no kernel
/// or packing is available.
#[cfg(feature = "multithread-mm")]
fn split_matmul_speedup(executor: Executor) -> Option<f64> {
    use crate::mmm::AsInputValue;
    use crate::mmm::FusedSpec;
    use tract_data::internal::DatumType;
    let (m, k, n) = (128, 768, 768);
    let mmm =
        crate::MmmDispatch::native().preferred_kernel(DatumType::F32, Some(m), Some(k), Some(n))?;
    let packing = mmm.packings().first()?;
    let pa = packing.0.prepare_one(&Tensor::zero::<f32>(&[m, k]).ok()?, 1, 0).ok()?;
    let pb = packing.1.prepare_one(&Tensor::zero::<f32>(&[k, n]).ok()?, 0, 1).ok()?;
    let mut c = Tensor::zero::<f32>(&[m, n]).ok()?;
    let mut scratch = unsafe { mmm.allocate_scratch_space() };
    let mut best = |executor: Executor| -> Option<std::time::Duration> {
        multithread_tract_scope(executor, || {
            (0..4)
                .map(|_| {
                    let start = std::time::Instant::now();
                    // SAFETY: `c` is an m x n f32 tensor matching the kernel's
                    // store view, and `pa` / `pb` were packed by this kernel's
                    // own first packing for the same m, k, n.
                    let run = unsafe {
                        let specs = [
                            FusedSpec::AddMatMul {
                                a: AsInputValue::Borrowed(&*pa),
                                b: AsInputValue::Borrowed(&*pb),
                                packing: 0,
                            },
                            FusedSpec::Store(mmm.c_view(Some(0), Some(1)).wrap(&mut c.view_mut())),
                        ];
                        mmm.run_with_scratch_space(m, n, scratch.as_mut(), &specs)
                    };
                    run.ok().map(|_| start.elapsed())
                })
                .skip(1)
                .try_fold(std::time::Duration::MAX, |acc, t| t.map(|t| acc.min(t)))
        })
    };
    let one = best(Executor::SingleThread)?;
    let split = best(executor)?;
    let speedup = one.as_secs_f64() / split.as_secs_f64().max(1e-9);
    log::debug!("spin pool: split matmul speedup {speedup:.2}");
    Some(speedup)
}

/// Run `f` with `pool` as this thread's executor, then restore the previous one, also when `f`
/// panics.
pub fn multithread_tract_scope<R, F: FnOnce() -> R>(pool: Executor, f: F) -> R {
    struct Restore(Option<Executor>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TLS_EXECUTOR_OVERRIDE.set(self.0.take());
        }
    }
    let _restore = Restore(TLS_EXECUTOR_OVERRIDE.replace(Some(pool)));
    f()
}

/// Threshold (in panels) below which the rayon MMM dispatcher skips
/// parallelism and runs inline single-threaded. Below this size,
/// per-call dispatch overhead (~5 µs native, ~50 µs wasm-bindgen-rayon
/// worker) exceeds the parallel speedup.
///
/// Default `64`. Tune higher for many-small-MMM workloads (mobile vision,
/// streaming RNN) or lower for transformer-class workloads where every MMM
/// is large. `0` disables the gate entirely (always thread).
static THREADING_PANEL_THRESHOLD: AtomicUsize = AtomicUsize::new(64);

/// Read the current MMM panel-count threshold for the rayon path.
pub fn current_threading_panel_threshold() -> usize {
    THREADING_PANEL_THRESHOLD.load(Ordering::Relaxed)
}

/// Set the MMM panel-count threshold for the rayon path. Default is `64`.
/// Pass `0` to thread regardless of size.
#[cfg(feature = "multithread-mm")]
pub fn set_threading_panel_threshold(panels: usize) {
    THREADING_PANEL_THRESHOLD.store(panels, Ordering::Relaxed);
}

/// Multiply-accumulate count at or above which the rayon MMM dispatcher
/// threads a matrix-vector product even when it has fewer panels than
/// [`current_threading_panel_threshold`]: a long-`k` GEMV over few panels
/// carries enough work per panel to amortise the dispatch. A matrix-matrix
/// product needs four times the count. It only ever adds threading on top of
/// the panel gate.
///
/// Default `2^21` on native targets; `usize::MAX` (off) on wasm, where the
/// per-dispatch cost is an order of magnitude higher.
static THREADING_MAC_THRESHOLD: AtomicUsize =
    AtomicUsize::new(if cfg!(target_family = "wasm") { usize::MAX } else { 1 << 21 });

/// Read the current MMM multiply-accumulate threshold for the rayon path.
pub fn current_threading_mac_threshold() -> usize {
    THREADING_MAC_THRESHOLD.load(Ordering::Relaxed)
}

/// Set the MMM multiply-accumulate threshold for the rayon path. Pass
/// `usize::MAX` to leave the decision to the panel gate alone.
#[cfg(feature = "multithread-mm")]
pub fn set_threading_mac_threshold(macs: usize) {
    THREADING_MAC_THRESHOLD.store(macs, Ordering::Relaxed);
}

/// Threshold (in tensor elements) below which [`par_chunks_mut`] skips
/// parallelism and runs its body inline single-threaded. Below this much work,
/// per-dispatch overhead exceeds the parallel speedup. Distinct from
/// `THREADING_PANEL_THRESHOLD`: this counts elements of work, not MMM panels. A spin pool
/// parallelises from a quarter of it.
///
/// Default `32768`. `0` disables the gate entirely (always thread).
static THREADING_ELEMENT_THRESHOLD: AtomicUsize = AtomicUsize::new(32768);

/// Read the current element-count threshold for the row-parallel path.
pub fn current_threading_element_threshold() -> usize {
    THREADING_ELEMENT_THRESHOLD.load(Ordering::Relaxed)
}

/// How many times cheaper than a rayon one the launch of a region is on a [`SpinPool`], whose
/// workers are awake between the regions of a run.
#[cfg(feature = "multithread-mm")]
const SPIN_LAUNCH_GAIN: usize = 4;

#[cfg(feature = "multithread-mm")]
fn least_element_threshold() -> usize {
    current_threading_element_threshold().div_ceil(SPIN_LAUNCH_GAIN)
}

/// Set the element-count threshold for the row-parallel path. Default is
/// `32768`. Pass `0` to thread regardless of size.
#[cfg(feature = "multithread-mm")]
pub fn set_threading_element_threshold(elements: usize) {
    THREADING_ELEMENT_THRESHOLD.store(elements, Ordering::Relaxed);
}

/// Split `0..n` into at most `groups` contiguous ranges of near-equal length and
/// run `f` on each, across the executor installed by [`multithread_tract_scope`].
/// Runs `f(0..n)` inline when the executor is single-threaded, or when there would
/// be fewer than two ranges. Ranges are disjoint and cover `0..n`; their order of
/// execution is unspecified. The first error returned is the one reported.
pub fn par_ranges(
    n: usize,
    groups: usize,
    f: impl Fn(std::ops::Range<usize>) -> TractResult<()> + Sync + Send,
) -> TractResult<()> {
    #[cfg(feature = "multithread-mm")]
    {
        use rayon::prelude::*;
        let groups = groups.min(n);
        if groups >= 2 {
            let len = n.div_ceil(groups);
            let groups = n.div_ceil(len);
            let run =
                || (0..groups).into_par_iter().try_for_each(|g| f(g * len..((g + 1) * len).min(n)));
            match current_tract_executor() {
                Executor::MultiThread(pool) if pool.current_num_threads() > 1 => {
                    return pool.install(run);
                }
                Executor::RayonGlobal => return run(),
                Executor::Spin(pool) if pool.threads() > 1 => {
                    return pool.run(groups, |g| f(g * len..((g + 1) * len).min(n)));
                }
                _ => (),
            }
        }
    }
    #[cfg(not(feature = "multithread-mm"))]
    let _ = groups;
    f(0..n)
}

/// Process `out` in parallel over its outer (row) axis, dispatching across the
/// executor installed by [`multithread_tract_scope`]. Falls back to a single
/// inline `f(0, out)` when the executor is single-threaded (including a
/// one-thread pool), when there are fewer than two rows, or when `total_elems`
/// is below [`current_threading_element_threshold`].
///
/// `out` is viewed as `out.len() / row_len` contiguous rows of `row_len`
/// elements (`row_len` must divide `out.len()`). Work is split only on row
/// boundaries, never inside a row, so any per-row reduction the closure runs
/// keeps its accumulation order and the output is bit-identical to the inline
/// path regardless of thread count.
///
/// The closure receives `(first_row, chunk)`: `chunk` is a contiguous block of
/// whole rows and `first_row` is the index of its first row within `out`, used
/// to index sibling buffers captured from the caller (e.g. an out-of-place
/// reduce whose input row is `reduced_dim` wide while `out` rows are width 1).
/// For such callers `total_elems` is the size of the data actually read, which
/// can exceed `out.len()`.
///
/// The signature is identical with or without the `multithread-mm` feature so
/// callers compile unchanged; without the feature the body is just `f(0, out)`.
///
/// A launch needs two full [`current_threading_element_threshold`]s of work. A
/// tensor that only just cleared one used to be cut into `4 * threads` pieces,
/// and that launch was slower than doing the work on the caller. Once launched,
/// the split gives every thread a chunk, since the launch is already paid and an
/// idle core is the larger loss on slow cores, and grows with the work up to
/// `4 * threads` for load balance.
pub fn par_chunks_mut<T: Send>(
    out: &mut [T],
    row_len: usize,
    total_elems: usize,
    f: impl Fn(usize, &mut [T]) -> TractResult<()> + Sync + Send,
) -> TractResult<()> {
    #[cfg(feature = "multithread-mm")]
    {
        debug_assert!(row_len >= 1 && out.len() % row_len == 0);
        // Checked before the executor lock. Hundreds of nodes sit under the threshold.
        if out.len() / row_len >= 2 && total_elems >= least_element_threshold().saturating_mul(2) {
            return launch_chunks_mut(out, row_len, total_elems, &f);
        }
    }
    #[cfg(not(feature = "multithread-mm"))]
    let _ = (row_len, total_elems);
    f(0, out)
}

/// What [`par_chunks_mut`] does past its first check. `f` is behind a pointer to compile the code
/// of the executors once for each `T`, not for each caller.
#[cfg(feature = "multithread-mm")]
fn launch_chunks_mut<T: Send>(
    out: &mut [T],
    row_len: usize,
    total_elems: usize,
    f: &(dyn Fn(usize, &mut [T]) -> TractResult<()> + Sync),
) -> TractResult<()> {
    use rayon::prelude::*;
    let n_rows = out.len() / row_len;
    let executor = current_tract_executor();
    let threads = executor.threads().max(1);
    let threshold = executor.element_threshold();
    if total_elems < threshold.saturating_mul(2) {
        return f(0, out);
    }
    let n_chunks = total_elems
        .checked_div(threshold)
        .map_or_else(|| n_rows.min(threads), |work| work.max(threads).min(4 * threads).min(n_rows));
    if n_chunks < 2 {
        return f(0, out);
    }
    let chunk_rows = n_rows.div_ceil(n_chunks);
    let run = |out: &mut [T]| -> TractResult<()> {
        out.par_chunks_mut(chunk_rows * row_len)
            .enumerate()
            .try_for_each(|(i, chunk)| f(i * chunk_rows, chunk))
    };
    match executor {
        Executor::MultiThread(pool) if pool.current_num_threads() > 1 => pool.install(|| run(out)),
        Executor::RayonGlobal => run(out),
        Executor::Spin(pool) if pool.threads() > 1 => pool
            .for_each_owned(out.chunks_mut(chunk_rows * row_len).collect(), |i, chunk| {
                f(i * chunk_rows, chunk)
            }),
        // SingleThread, or a one-thread pool, runs inline serially.
        _ => f(0, out),
    }
}

/// How `b` maps onto the blocks [`par_bin`] splits `a` into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BShare {
    /// `b` is one `period`-element row that every block of `a` consumes in
    /// lockstep, as the unicast kernels do. Requires `b.len() == period`.
    Lockstep,
    /// `b` holds one scalar per block of `a`, as the by-scalar kernels do:
    /// block `i` reads `b[i]`. Requires `b.len() == a.len() / period`.
    PerBlock,
}

/// Apply the linalg binary kernel `eval_fn` to `a` in place, splitting the work
/// across the executor installed by [`multithread_tract_scope`].
///
/// `a` is `a.len() / period` blocks of `period` elements; `share` says how `b`
/// lines up with those blocks. Serially it is a single kernel call over all of `a`, which matches the
/// [`BinFn`] contract under both shares. A parallel split hands each call several whole
/// blocks, or where they are too few one piece of one block, cut on
/// `vector_size()`-element boundaries, which keeps `a`'s and `b`'s offsets congruent
/// modulo the kernel alignment.
///
/// An empty `a` is a no-op: the kernels cannot take one, as `as_slice_mut` would
/// build a slice from the null data pointer.
///
/// Both tensors must have natural C-order strides, which the callers' stride
/// guards establish, and plain storage, which holds because no linalg binary
/// kernel is registered for a datum type that lacks it. The byte offsets computed
/// here are only correct under both.
///
/// These kernels are pure elementwise, so no chunk boundary can change a result:
/// the output is bit-identical to the serial path at any thread count.
pub fn par_bin(
    eval_fn: &BinFn,
    a: &mut Tensor,
    b: &Tensor,
    period: usize,
    share: BShare,
) -> TractResult<()> {
    if a.len() == 0 {
        return Ok(());
    }
    ensure!(
        a.len().is_multiple_of(period),
        "par_bin: period {period} does not divide a.len() {}",
        a.len()
    );
    let n_blocks = a.len() / period;
    match share {
        BShare::Lockstep => ensure!(
            b.len() == period,
            "par_bin: Lockstep wants b.len() {} == period {period}",
            b.len()
        ),
        BShare::PerBlock => ensure!(
            b.len() == n_blocks,
            "par_bin: PerBlock wants b.len() {} == {n_blocks} blocks",
            b.len()
        ),
    }

    #[cfg(feature = "multithread-mm")]
    {
        use rayon::prelude::*;
        let dt = a.datum_type();
        let a_item = dt.size_of();
        let b_item = b.datum_type().size_of();
        // `a_part` is a piece of a block, or whole blocks, from element `start` of `a`. Both
        // tensors are naturally strided.
        let call = |start: usize, a_part: &mut [u8]| -> TractResult<()> {
            static STRIDES: [isize; 1] = [1];
            let len = a_part.len() / a_item;
            let a_shape = [len];
            let (b_offset, b_shape) = match share {
                BShare::Lockstep => (start % period, [len.min(period)]),
                BShare::PerBlock => (start / period, [len.div_ceil(period)]),
            };
            let mut a_view = TensorViewMut::from_pod_bytes(dt, a_part, &a_shape, &STRIDES)?;
            let b_view = TensorView::from_bytes(b, b_offset * b_item, &b_shape, &STRIDES)?;
            eval_fn(&mut a_view, &b_view)
        };
        // Threshold first: reading the executor may take a global lock, and a graph
        // has hundreds of these nodes sitting below the threshold.
        if a.len() >= least_element_threshold().saturating_mul(2) {
            let executor = current_tract_executor();
            let nth = executor.threads();
            let threshold = executor.element_threshold();
            // Two full thresholds, or the launch is larger than the work.
            if nth > 1 && a.len() >= threshold.saturating_mul(2) {
                // Every thread gets a piece once launched; more with the work, up to `4 * nth`.
                let by_work =
                    a.len().checked_div(threshold).map_or(nth, |w| w.max(nth).min(4 * nth));
                let blocks = n_blocks.div_ceil(by_work);
                let span = blocks * period;
                let chunk = if blocks > 1 {
                    span
                } else {
                    let per_block = by_work.div_ceil(n_blocks);
                    period.div_ceil(per_block).next_multiple_of(vector_size()).min(period)
                };
                if a.len() > chunk {
                    a.try_as_plain_ram_mut()?;
                    let parts: Vec<(usize, &mut [u8])> = a
                        .as_bytes_mut()
                        .chunks_mut(span * a_item)
                        .enumerate()
                        .flat_map(|(s, span_bytes)| {
                            span_bytes
                                .chunks_mut(chunk * a_item)
                                .enumerate()
                                .map(move |(c, part)| (s * span + c * chunk, part))
                        })
                        .collect();
                    if let Executor::Spin(pool) = &executor {
                        return pool.for_each_owned(parts, |_, (start, part)| call(start, part));
                    }
                    let run =
                        || parts.into_par_iter().try_for_each(|(start, part)| call(start, part));
                    return match executor {
                        Executor::MultiThread(pool) => pool.install(run),
                        _ => run(),
                    };
                }
            }
        }
    }

    eval_fn(&mut a.view_mut(), &b.view())
}

/// One kernel application inside a [`par_bin_chain`] walk, with `b`, `period`
/// and `share` carrying the same contract as the [`par_bin`] arguments.
pub struct BinChainStep<'a> {
    pub eval_fn: &'a BinFn,
    pub b: &'a Tensor,
    pub period: usize,
    pub share: BShare,
}

/// What ends a [`par_bin_chain`]: a function in place over one or more whole rows of `a`, `len`
/// elements each, such as a Softmax.
pub struct BinChainRows<'a> {
    pub eval_fn: &'a (dyn Fn(&mut TensorViewMut) -> TractResult<()> + Send + Sync),
    pub len: usize,
}

fn chain_workers(len: usize) -> usize {
    #[cfg(feature = "multithread-mm")]
    {
        // Threshold first: reading the executor may take a global lock.
        if len < least_element_threshold() {
            return 1;
        }
        let executor = current_tract_executor();
        if len < executor.element_threshold() { 1 } else { executor.threads() }
    }
    #[cfg(not(feature = "multithread-mm"))]
    {
        let _ = len;
        1
    }
}

/// Apply every step of `steps`, then `rows`, to `a` in place, chunk by chunk, so each chunk
/// of `a` is still cache-hot when the next step's kernel runs over it instead
/// of streaming the whole tensor once per step. A chunk holds up to `CHAIN_CHUNK`
/// elements, fewer if that splits `a` into `4 * threads` pieces. It may start or end
/// inside a period: the operand mapping is the one of `par_bin` and the result is
/// bit-identical. With `rows` it holds whole ones, one at least if there are enough for
/// the threads, and longer rows get a pass of their own.
pub fn par_bin_chain(
    steps: &[BinChainStep],
    rows: Option<BinChainRows>,
    a: &mut Tensor,
) -> TractResult<()> {
    /// Largest chunk that keeps `a` plus one operand slice inside L1/L2.
    const CHAIN_CHUNK: usize = 16384;
    if (steps.is_empty() && rows.is_none()) || a.len() == 0 {
        return Ok(());
    }
    let a_len = a.len();
    let a_item = a.datum_type().size_of();
    for s in steps {
        ensure!(
            a_len.is_multiple_of(s.period),
            "par_bin_chain: period {} does not divide a.len() {}",
            s.period,
            a_len
        );
        match s.share {
            BShare::Lockstep => ensure!(
                s.b.len() == s.period,
                "par_bin_chain: Lockstep wants b.len() {} == period {}",
                s.b.len(),
                s.period
            ),
            BShare::PerBlock => ensure!(
                s.b.len() == a_len / s.period,
                "par_bin_chain: PerBlock wants b.len() {} == {} blocks",
                s.b.len(),
                a_len / s.period
            ),
        }
    }
    if let Some(rows) = &rows {
        ensure!(
            rows.len > 0 && a_len.is_multiple_of(rows.len),
            "par_bin_chain: rows of {} do not divide a.len() {}",
            rows.len,
            a_len
        );
    }
    let workers = chain_workers(a_len);
    let max_chunk = if workers > 1 { CHAIN_CHUNK.min(a_len / (4 * workers)) } else { CHAIN_CHUNK };
    let max_chunk = max_chunk.max(4 * vector_size());
    let max_chunk = match &rows {
        Some(rows) if rows.len <= CHAIN_CHUNK && a_len / rows.len >= workers => {
            max_chunk.max(rows.len)
        }
        _ => max_chunk,
    };
    let dt = a.datum_type();
    a.try_as_plain_ram_mut()?;
    if let Some(rows) = &rows {
        if rows.len > max_chunk && !steps.is_empty() {
            par_bin_chain(steps, None, a)?;
            return par_chunks_mut(a.as_bytes_mut(), rows.len * a_item, a_len, |_, part| {
                let shape = [part.len() / a_item];
                (rows.eval_fn)(&mut TensorViewMut::from_pod_bytes(dt, part, &shape, &[1])?)
            });
        }
    }
    let granule = rows.as_ref().map_or(vector_size(), |rows| rows.len);
    let chunk = (max_chunk / granule).max(1) * granule;
    let a_bytes = a.as_bytes_mut();
    let chunk_bytes = chunk * a_item;
    // Each call gets the whole periods it can, or the piece of one the chunk starts or ends with.
    let call = |ix: usize, a_chunk: &mut [u8]| -> TractResult<()> {
        static STRIDES: [isize; 1] = [1];
        let chunk_len = a_chunk.len() / a_item;
        for s in steps {
            let b_item = s.b.datum_type().size_of();
            let mut pos = 0;
            while pos < chunk_len {
                let start = ix * chunk + pos;
                let offset = start % s.period;
                let rest = chunk_len - pos;
                let len = if offset == 0 && rest >= s.period {
                    rest - rest % s.period
                } else {
                    (s.period - offset).min(rest)
                };
                let (b_offset, b_shape) = match s.share {
                    BShare::Lockstep => (offset, [len.min(s.period)]),
                    BShare::PerBlock => (start / s.period, [len.div_ceil(s.period)]),
                };
                let a_shape = [len];
                let a_part = &mut a_chunk[pos * a_item..(pos + len) * a_item];
                let mut a_view = TensorViewMut::from_pod_bytes(dt, a_part, &a_shape, &STRIDES)?;
                let b_view = TensorView::from_bytes(s.b, b_offset * b_item, &b_shape, &STRIDES)?;
                (s.eval_fn)(&mut a_view, &b_view)?;
                pos += len;
            }
        }
        if let Some(rows) = &rows {
            let shape = [chunk_len];
            (rows.eval_fn)(&mut TensorViewMut::from_pod_bytes(dt, a_chunk, &shape, &STRIDES)?)?;
        }
        Ok(())
    };

    #[cfg(feature = "multithread-mm")]
    {
        use rayon::prelude::*;
        let n_chunks = a_len.div_ceil(chunk);
        if workers > 1 && n_chunks > 1 {
            let executor = current_tract_executor();
            let nth = executor.threads();
            if nth > 1 {
                let mut rest = a_bytes;
                let shares: Vec<(usize, &mut [u8])> = (0..nth.min(n_chunks))
                    .map(|w| {
                        let first = |w: usize| w * n_chunks / nth.min(n_chunks);
                        let len = ((first(w + 1) - first(w)) * chunk_bytes).min(rest.len());
                        let share = rest.split_off_mut(..len).unwrap_or_default();
                        (first(w), share)
                    })
                    .collect();
                let run = |(first, share): (usize, &mut [u8])| {
                    share
                        .chunks_mut(chunk_bytes)
                        .enumerate()
                        .try_for_each(|(i, chunk)| call(first + i, chunk))
                };
                return match executor {
                    Executor::Spin(pool) => pool.for_each_owned(shares, |_, share| run(share)),
                    Executor::MultiThread(pool) => {
                        pool.install(|| shares.into_par_iter().try_for_each(run))
                    }
                    _ => shares.into_par_iter().try_for_each(run),
                };
            }
        }
    }
    a_bytes.chunks_mut(chunk_bytes).enumerate().try_for_each(|(ix, c)| call(ix, c))
}

// wasi has no thread spawning at all; other wasm targets run the shared rayon
// global pool instead of a private ThreadPool.
#[cfg(all(test, feature = "multithread-mm", not(target_os = "wasi")))]
mod chain_tests {
    use super::{
        BShare, BinChainRows, BinChainStep, Executor, multithread_tract_scope, par_bin,
        par_bin_chain,
    };
    use crate::BinFn;
    use tract_data::internal::{Tensor, TensorView, TensorViewMut, TractResult};
    use tract_data::itertools::Itertools;

    fn add() -> impl Fn(&mut TensorViewMut, &TensorView) -> TractResult<()> + Send + Sync {
        |a: &mut TensorViewMut, b: &TensorView| {
            let av = a.as_slice_mut::<f32>()?;
            let bv = b.as_slice::<f32>()?;
            av.iter_mut().zip(bv.iter().cycle()).for_each(|(x, y)| *x += *y);
            Ok(())
        }
    }

    fn mul() -> impl Fn(&mut TensorViewMut, &TensorView) -> TractResult<()> + Send + Sync {
        |a: &mut TensorViewMut, b: &TensorView| {
            let av = a.as_slice_mut::<f32>()?;
            let bv = b.as_slice::<f32>()?;
            av.iter_mut().zip(bv.iter().cycle()).for_each(|(x, y)| *x *= *y);
            Ok(())
        }
    }

    fn add_per_block() -> impl Fn(&mut TensorViewMut, &TensorView) -> TractResult<()> + Send + Sync
    {
        |a: &mut TensorViewMut, b: &TensorView| {
            let av = a.as_slice_mut::<f32>()?;
            let bv = b.as_slice::<f32>()?;
            let block = av.len() / bv.len();
            av.chunks_mut(block).zip(bv).for_each(|(c, y)| c.iter_mut().for_each(|x| *x += *y));
            Ok(())
        }
    }

    /// Mixed Lockstep and PerBlock steps must produce the same bytes through
    /// `par_bin_chain` as through sequential `par_bin` calls, inline or on a
    /// pool, including periods that are not vector-aligned.
    #[test]
    fn chain_matches_sequential_par_bin() {
        let add = add();
        let mul = mul();
        let add_per_block = add_per_block();
        for (len, periods) in [
            (12288usize, [768usize, 256, 256]),
            (12288, [768, 24, 768]),
            (12288, [96, 96, 12288]),
            (12288, [192, 192, 12288]),
            (12288, [192, 384, 128]),
            (12288, [768, 96, 24]),
            (12288, [12288, 384, 48]),
            (12288, [192, 3072, 6]),
            (3 * 101 * 101, [101 * 101, 101, 3 * 101 * 101]),
            (3 * 101 * 101, [101, 303, 101]),
            (5 * 7 * 1000 + 35, [35, 5, 7]),
        ] {
            let b0 = Tensor::from_shape(
                &[1, 1, periods[0]],
                &(0..periods[0]).map(|i| i as f32).collect::<Vec<_>>(),
            )
            .unwrap();
            let b1 = Tensor::from_shape(
                &[periods[1]],
                &(0..periods[1]).map(|i| 1.0 + i as f32 / 64.0).collect::<Vec<_>>(),
            )
            .unwrap();
            let b2 = Tensor::from_shape(
                &[len / periods[2]],
                &(0..len / periods[2]).map(|i| 0.5 + i as f32).collect::<Vec<_>>(),
            )
            .unwrap();
            let steps = vec![
                BinChainStep {
                    eval_fn: &add as &BinFn,
                    b: &b0,
                    period: periods[0],
                    share: BShare::Lockstep,
                },
                BinChainStep {
                    eval_fn: &mul as &BinFn,
                    b: &b1,
                    period: periods[1],
                    share: BShare::Lockstep,
                },
                BinChainStep {
                    eval_fn: &add_per_block as &BinFn,
                    b: &b2,
                    period: periods[2],
                    share: BShare::PerBlock,
                },
            ];
            let input = Tensor::from_shape(&[len], &(0..len).map(|i| i as f32).collect::<Vec<_>>())
                .unwrap();
            let mut reference = input.clone();
            for s in &steps {
                par_bin(s.eval_fn, &mut reference, s.b, s.period, s.share).unwrap();
            }
            for nth in [0usize, 4] {
                let mut a = input.clone();
                if nth == 0 {
                    par_bin_chain(&steps, None, &mut a).unwrap();
                } else {
                    #[cfg(target_family = "wasm")]
                    let pool = Executor::RayonGlobal;
                    #[cfg(not(target_family = "wasm"))]
                    let pool = Executor::multithread(nth);
                    multithread_tract_scope(pool, || par_bin_chain(&steps, None, &mut a).unwrap());
                }
                let got = a.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap();
                let want = reference.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap();
                assert_eq!(got, want, "len={len} periods={periods:?} nth={nth}");
            }
        }
    }

    /// Whole rows only, after every step, whether they are shorter than a chunk or longer.
    #[test]
    fn chain_ends_with_whole_rows() {
        let add = add();
        for (len, period, row) in
            [(3 * 101 * 101, 101 * 101, 101), (6 * 10000, 20000, 10000), (6 * 20000, 40000, 20000)]
        {
            let b = Tensor::from_shape(&[period], &(0..period).map(|i| i as f32).collect_vec());
            let b = b.unwrap();
            let steps = [BinChainStep { eval_fn: &add, b: &b, period, share: BShare::Lockstep }];
            let cumulate = |a: &mut TensorViewMut| {
                a.as_slice_mut::<f32>()?.chunks_exact_mut(row).for_each(|r| {
                    (1..row).for_each(|i| r[i] = (r[i] + r[i - 1]) % 1024.0);
                });
                Ok(())
            };
            let input =
                Tensor::from_shape(&[len], &(0..len).map(|i| (i % 77) as f32).collect_vec());
            let input = input.unwrap();
            let mut want = input.clone();
            par_bin_chain(&steps, None, &mut want).unwrap();
            cumulate(&mut want.view_mut()).unwrap();
            #[cfg(target_family = "wasm")]
            let executors = [Executor::RayonGlobal];
            #[cfg(not(target_family = "wasm"))]
            let executors = [
                Executor::multithread(1),
                Executor::multithread(4),
                Executor::Spin(crate::spin_pool::SpinPool::new(4, "test").unwrap().into()),
            ];
            for executor in executors {
                let threads = executor.threads();
                let mut got = input.clone();
                multithread_tract_scope(executor, || {
                    let rows = BinChainRows { eval_fn: &cumulate, len: row };
                    par_bin_chain(&steps, Some(rows), &mut got).unwrap()
                });
                assert_eq!(got, want, "row={row} threads={threads}");
            }
        }
    }

    #[test]
    fn chain_refuses_rows_that_do_not_fit() {
        let nothing = |_: &mut TensorViewMut| Ok(());
        for len in [0, 3, 8] {
            let mut a = Tensor::from_shape(&[4], &[1f32; 4]).unwrap();
            let rows = BinChainRows { eval_fn: &nothing, len };
            assert!(par_bin_chain(&[], Some(rows), &mut a).is_err(), "rows of {len}");
        }
    }

    /// Rows of any length, more of them than there are pieces of work or fewer: a split gives the
    /// result of the one call, in no more than four calls per thread and one of rounding.
    #[test]
    #[cfg(not(target_family = "wasm"))]
    fn par_bin_groups_whole_blocks() {
        use crate::spin_pool::SpinPool;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = Arc::new(AtomicUsize::new(0));
        fn counting(eval_fn: Box<BinFn>, calls: &Arc<AtomicUsize>) -> Box<BinFn> {
            let calls = calls.clone();
            Box::new(move |a: &mut TensorViewMut, b: &TensorView| {
                calls.fetch_add(1, Ordering::Relaxed);
                eval_fn(a, b)
            })
        }
        let mul = counting(Box::new(mul()), &calls);
        let add_per_block = counting(Box::new(add_per_block()), &calls);
        let executors =
            [Executor::multithread(4), Executor::Spin(SpinPool::new(4, "test").unwrap().into())];
        for (blocks, period) in [(1, 90112), (3, 30000), (17, 5000), (31, 4096), (2048, 41)] {
            for share in [BShare::Lockstep, BShare::PerBlock] {
                let (eval_fn, b_len) = match share {
                    BShare::Lockstep => (&mul, period),
                    BShare::PerBlock => (&add_per_block, blocks),
                };
                let b: Vec<f32> = (0..b_len).map(|i| 1. + i as f32 / 64.).collect();
                let b = Tensor::from_shape(&[b_len], &b).unwrap();
                let a: Vec<f32> = (0..blocks * period).map(|i| i as f32).collect();
                let a = Tensor::from_shape(&[blocks * period], &a).unwrap();
                let mut expected = a.clone();
                eval_fn(&mut expected.view_mut(), &b.view()).unwrap();
                for executor in &executors {
                    calls.store(0, Ordering::Relaxed);
                    let mut found = a.clone();
                    multithread_tract_scope(executor.clone(), || {
                        par_bin(eval_fn, &mut found, &b, period, share).unwrap()
                    });
                    assert_eq!(found, expected, "{blocks} blocks of {period}, {share:?}");
                    let calls = calls.load(Ordering::Relaxed);
                    assert!((2..=20).contains(&calls), "{calls} calls for {blocks} blocks");
                }
            }
        }
    }

    /// Between the thresholds of the two executors only the spin pool divides the work.
    #[test]
    #[cfg(not(target_family = "wasm"))]
    fn a_spin_pool_divides_less_work() {
        use crate::spin_pool::SpinPool;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let len = super::current_threading_element_threshold();
        let spin = Executor::Spin(SpinPool::new(4, "test").unwrap().into());
        for (executor, divided) in [(Executor::multithread(4), false), (spin, true)] {
            let calls = AtomicUsize::new(0);
            multithread_tract_scope(executor, || {
                super::par_chunks_mut(&mut vec![0u8; len], 1, len, |_, _| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                })
                .unwrap()
            });
            assert_eq!(calls.into_inner() > 1, divided);
        }
    }
}

// wasi has no thread spawning at all; other wasm targets run the shared rayon
// global pool instead of a private ThreadPool.
#[cfg(all(test, feature = "multithread-mm", not(target_os = "wasi")))]
mod chunk_tests {
    use super::{
        Executor, current_executor_threads, current_threading_element_threshold,
        multithread_tract_scope, par_chunks_mut,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn pool() -> Executor {
        #[cfg(target_family = "wasm")]
        return Executor::RayonGlobal;
        #[cfg(not(target_family = "wasm"))]
        Executor::multithread(4)
    }

    #[test]
    #[cfg(not(target_family = "wasm"))]
    fn scope_restores_the_executor_after_a_panic() {
        let before = current_executor_threads();
        let caught = std::panic::catch_unwind(|| {
            multithread_tract_scope(pool(), || {
                assert_ne!(current_executor_threads(), before);
                panic!("unwind through the scope");
            })
        });
        assert!(caught.is_err());
        assert_eq!(current_executor_threads(), before);
    }

    /// A tensor that only just clears the element threshold stays one call on
    /// the caller. Cutting it into `4 * threads` pieces was slower than the work.
    #[test]
    fn one_threshold_stays_inline() {
        let threshold = current_threading_element_threshold();
        let mut data = vec![0u8; threshold + 1024];
        let len = data.len();
        let calls = AtomicUsize::new(0);
        multithread_tract_scope(pool(), || {
            par_chunks_mut(&mut data, 1, len, |_first, chunk| {
                calls.fetch_add(1, Ordering::Relaxed);
                chunk.fill(1);
                Ok(())
            })
            .unwrap();
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(data.iter().all(|b| *b == 1));
    }

    /// Two thresholds of work on four threads still gives every thread a chunk.
    /// Splitting by work alone left half the cores idle once the launch was paid.
    #[test]
    fn two_thresholds_fill_every_thread() {
        let threshold = current_threading_element_threshold();
        let mut data = vec![0u8; threshold * 2];
        let len = data.len();
        let calls = AtomicUsize::new(0);
        let seen = AtomicUsize::new(0);
        let executor = pool();
        let threads = match &executor {
            Executor::MultiThread(pool) => pool.current_num_threads(),
            _ => rayon::current_num_threads(),
        };
        multithread_tract_scope(executor, || {
            par_chunks_mut(&mut data, 1, len, |_first, chunk| {
                calls.fetch_add(1, Ordering::Relaxed);
                seen.fetch_add(chunk.len(), Ordering::Relaxed);
                chunk.fill(1);
                Ok(())
            })
            .unwrap();
        });
        assert_eq!(calls.load(Ordering::Relaxed), threads.max(2));
        assert_eq!(seen.load(Ordering::Relaxed), len);
        assert!(data.iter().all(|b| *b == 1));
    }

    /// Eight thresholds of work gives eight chunks, and every element is
    /// visited once. The split is bounded by the work present, not threads.
    #[test]
    fn several_thresholds_split_once_per_thread() {
        let threshold = current_threading_element_threshold();
        let mut data = vec![0u8; threshold * 8];
        let len = data.len();
        let calls = AtomicUsize::new(0);
        let seen = AtomicUsize::new(0);
        multithread_tract_scope(pool(), || {
            par_chunks_mut(&mut data, 1, len, |_first, chunk| {
                calls.fetch_add(1, Ordering::Relaxed);
                seen.fetch_add(chunk.len(), Ordering::Relaxed);
                assert!(chunk.len() >= threshold);
                chunk.fill(1);
                Ok(())
            })
            .unwrap();
        });
        assert_eq!(calls.load(Ordering::Relaxed), 8);
        assert_eq!(seen.load(Ordering::Relaxed), len);
        assert!(data.iter().all(|b| *b == 1));
    }
}
