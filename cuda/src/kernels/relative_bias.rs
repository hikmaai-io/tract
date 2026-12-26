use crate::context::{TractCudaStream, cuda_context};
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::matmul::dispatch_heads_f16;
use crate::kernels::{LibraryName, get_cuda_view, get_spanning_cuda_view};
use cudarc::driver::LaunchConfig;
use std::ops::Range;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;
use tract_gpu::utils::compute_broadcast_strides;

pub const KERNEL_NAME: &str = "relative_bias_f16";

const TILE_ROWS: usize = 16;
const TILE_COLS: usize = 32;

/// See [`crate::ops::CudaRelativeBias`]: `qk` is Q, from `first_query` on, then K, or both one after
/// the other along the heads, and `rows` those of the tables that `indices` read.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_relative_bias(
    stream: &TractCudaStream,
    qk: &[DeviceTensor],
    first_query: usize,
    tables: &DeviceTensor,
    indices: [&DeviceTensor; 2],
    rows: Range<usize>,
    filled: &DeviceTensor,
    scale: f32,
    fill: f32,
    output: &DeviceTensor,
) -> TractResult<()> {
    let &[b, h, r, s] = output.shape() else { bail!("Relative biases of rank 4") };
    let &[_, n, _] = tables.shape() else { bail!("Tables of rank 3") };
    ensure!(output.strides() == &*Tensor::natural_strides(output.shape()) && first_query + r <= s);
    ensure!(indices.iter().all(|i| i.datum_type() == i64::datum_type()
        && i.shape() == [2 * s]
        && i.strides() == [1]));
    ensure!(filled.datum_type() == bool::datum_type() && filled.rank() == 4);
    ensure!(filled.shape().iter().zip(output.shape()).all(|(f, o)| f == o || *f == 1));

    let tables = tables.window(1, rows.clone())?;
    let score = |activs: &DeviceTensor, len: usize, heads: Range<usize>| {
        ensure!(activs.shape()[..3] == [b, heads.len(), len]);
        let shape = [heads.len(), b * len, rows.len()];
        let scores = DeviceTensor::uninitialized_dt(output.datum_type(), &shape)?;
        dispatch_heads_f16(stream, activs, &tables.window(0, heads)?, scale, &scores)?;
        Ok(scores)
    };
    let (query_scores, key_scores) = match qk {
        [q, k] => (score(q, r, 0..h)?, score(k, s, h..2 * h)?),
        [qk] => {
            ensure!(r == s, "Q and K of one GEMM have the same rows");
            let scores = score(qk, s, 0..2 * h)?;
            (scores.window(0, 0..h)?, scores.window(0, h..2 * h)?)
        }
        _ => bail!("Biases of {} tensors", qk.len()),
    };

    let func = cuda_context().load_pipeline(LibraryName::Array, KERNEL_NAME.to_string())?;
    let [query_scores, key_scores, to_keys, to_queries, output] =
        [&query_scores, &key_scores, indices[0], indices[1], output].map(|t| get_cuda_view(t));
    let filled_view = get_spanning_cuda_view(filled)?;
    let views = [query_scores, key_scores, to_keys, to_queries, filled_view, output];
    let mut args = TractLaunchArgs::new(stream, &func);
    views.iter().for_each(|view| args.push_view(view));
    for size in [b, h, r, s, first_query, n, rows.start, rows.len()] {
        args.push_i32(size);
    }
    args.push_slice::<i64>(&compute_broadcast_strides::<i64>(filled.shape(), filled.strides())?);
    args.push::<f32>(fill);
    args.launch(LaunchConfig {
        grid_dim: ((r.div_ceil(TILE_ROWS) * s.div_ceil(TILE_COLS)) as _, b as _, 1),
        block_dim: (TILE_COLS as _, TILE_ROWS as _, 1),
        shared_mem_bytes: 0,
    })
}
