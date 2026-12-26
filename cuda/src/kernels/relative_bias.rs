use crate::context::{TractCudaStream, cuda_context};
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::matmul::dispatch_heads_f16;
use crate::kernels::{LibraryName, get_cuda_view};
use cudarc::driver::LaunchConfig;
use std::ops::Range;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;
use tract_gpu::utils::compute_broadcast_strides;

pub const KERNEL_NAME: &str = "relative_bias_f16";

const TILE_ROWS: usize = 16;
const TILE_COLS: usize = 32;

/// See [`crate::ops::CudaRelativeBias`]: `qk` is Q then K, or both one after the other along the
/// heads, and `rows` those of the tables that `indices` read.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_relative_bias(
    stream: &TractCudaStream,
    qk: &[DeviceTensor],
    tables: &DeviceTensor,
    indices: [&DeviceTensor; 2],
    rows: Range<usize>,
    filled: &DeviceTensor,
    scale: f32,
    fill: f32,
    output: &DeviceTensor,
) -> TractResult<()> {
    let &[b, h, s, _] = output.shape() else { bail!("Relative biases of rank 4") };
    let &[_, n, _] = tables.shape() else { bail!("Tables of rank 3") };
    ensure!(output.shape()[3] == s && output.strides() == &*Tensor::natural_strides(&[b, h, s, s]));
    ensure!(indices.iter().all(|i| i.datum_type() == i64::datum_type()
        && i.shape() == [2 * s]
        && i.strides() == [1]));
    ensure!(filled.datum_type() == bool::datum_type() && filled.rank() == 4);
    ensure!(filled.shape().iter().zip(output.shape()).all(|(f, o)| f == o || *f == 1));

    let tables = tables.window(1, rows.clone())?;
    let scores = DeviceTensor::uninitialized_dt(output.datum_type(), &[2 * h, b * s, rows.len()])?;
    let heads = 2 * h / qk.len();
    for (ix, activs) in qk.iter().enumerate() {
        let range = ix * heads..(ix + 1) * heads;
        let (tables, scores) = (tables.window(0, range.clone())?, scores.window(0, range)?);
        dispatch_heads_f16(stream, activs, &tables, scale, &scores)?;
    }

    let func = cuda_context().load_pipeline(LibraryName::Array, KERNEL_NAME.to_string())?;
    let views =
        [&scores, indices[0], indices[1], filled, output].map(|tensor| get_cuda_view(tensor));
    let mut args = TractLaunchArgs::new(stream, &func);
    views.iter().for_each(|view| args.push_view(view));
    args.push_i32(b);
    args.push_i32(h);
    args.push_i32(s);
    args.push_i32(n);
    args.push_i32(rows.start);
    args.push_i32(rows.len());
    args.push_slice::<i64>(&compute_broadcast_strides::<i64>(filled.shape(), filled.strides())?);
    args.push::<f32>(fill);
    args.launch(LaunchConfig {
        grid_dim: ((s.div_ceil(TILE_ROWS) * s.div_ceil(TILE_COLS)) as _, b as _, 1),
        block_dim: (TILE_COLS as _, TILE_ROWS as _, 1),
        shared_mem_bytes: 0,
    })
}
