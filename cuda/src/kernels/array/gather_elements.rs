use crate::context::{TractCudaStream, cuda_context};
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::{LibraryName, MAX_THREADS, get_cuda_view};
use cudarc::driver::LaunchConfig;
use tract_core::internal::*;
use tract_core::ops::array::GatherElements;
use tract_gpu::ops::gather_elements::{GpuGatherElements, MAX_RANK};
use tract_gpu::tensor::DeviceTensor;

pub fn is_supported_dt(dt: DatumType) -> bool {
    matches!(dt, DatumType::F32 | DatumType::F16 | DatumType::BF16 | DatumType::I64)
}

pub fn is_supported_gather_elements_data(data: &TypedFact) -> bool {
    is_supported_dt(data.datum_type) && GpuGatherElements::is_supported_data(data)
}

pub fn kernel_name(dt: DatumType) -> TractResult<String> {
    ensure!(is_supported_dt(dt), "Unsupported dt {dt:?} for cuda gather_elements");
    Ok(format!("gather_elements_{}", DeviceTensor::tname(dt)?))
}

fn dispatch_eval(
    stream: &TractCudaStream,
    axis: usize,
    data: &DeviceTensor,
    indices: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    let rank = data.rank();
    ensure!(axis < rank && rank <= MAX_RANK);
    ensure!(indices.datum_type() == i64::datum_type());
    ensure!(output.datum_type() == data.datum_type());
    ensure!(output.shape() == indices.shape() && indices.rank() == rank);
    ensure!(
        (0..rank).all(|ax| ax == axis || indices.shape()[ax] <= data.shape()[ax]),
        "GatherElements indices {:?} reach out of data {:?} off axis {axis}",
        indices.shape(),
        data.shape()
    );
    let data_strides = natural_strides(data.shape());
    let mut dims = [1usize; MAX_RANK];
    let mut strides = [0isize; MAX_RANK];
    dims[MAX_RANK - rank..].copy_from_slice(indices.shape());
    strides[MAX_RANK - rank..].copy_from_slice(&data_strides);
    strides[MAX_RANK - rank + axis] = 0;
    let len = output.len();

    let func = cuda_context().load_pipeline(LibraryName::Array, kernel_name(data.datum_type())?)?;
    let d_view = get_cuda_view(data);
    let i_view = get_cuda_view(indices);
    let o_view = get_cuda_view(output);
    let mut args = TractLaunchArgs::new(stream, &func);
    args.push_view(&d_view);
    args.push_view(&i_view);
    args.push_view(&o_view);
    args.push::<i64>(len);
    args.push::<i64>(data.shape()[axis]);
    args.push::<i64>(data_strides[axis]);
    args.push_slice::<i64>(&dims);
    args.push_slice::<i64>(&strides);

    let block = len.min(MAX_THREADS);
    let cfg = LaunchConfig {
        grid_dim: (len.div_ceil(block) as _, 1, 1),
        block_dim: (block as _, 1, 1),
        shared_mem_bytes: 0,
    };
    args.launch(cfg)
}

pub fn cuda_gather_elements_dispatch(
    axis: usize,
    data: &DeviceTensor,
    indices: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    crate::with_cuda_stream(|stream| dispatch_eval(stream, axis, data, indices, output))
}

crate::register_cuda_op!(GatherElements, |source, node, op| {
    let facts = source.node_input_facts(node.id)?;
    rule_if!(is_supported_gather_elements_data(facts[0]));
    rule_if!(facts[1].is_plain() && facts[1].datum_type == i64::datum_type());
    Ok(Some(Box::new(GpuGatherElements::new(op.axis, "Cuda", cuda_gather_elements_dispatch))))
});

#[cfg(test)]
mod tests {
    use super::*;
    use tract_gpu::tensor::IntoDevice;

    fn gather(data: Tensor, indices: Tensor, axis: usize) -> TractResult<Tensor> {
        crate::with_cuda_stream(|stream| {
            let data = data.into_device()?;
            let indices = indices.into_device()?;
            let output =
                unsafe { DeviceTensor::uninitialized_dt(data.datum_type(), indices.shape())? };
            dispatch_eval(stream, axis, &data, &indices, &output)?;
            stream.synchronize()?;
            Ok(output.to_host()?.into_tensor())
        })
    }

    fn run_against_cpu(
        dt: DatumType,
        data_shape: &[usize],
        indices_shape: &[usize],
        axis: usize,
    ) -> TractResult<()> {
        let len: usize = data_shape.iter().product();
        let data = Tensor::from_shape(data_shape, &(0..len as i64).collect::<Vec<_>>())?
            .cast_to_dt(dt)?
            .into_owned();
        let axis_len = data_shape[axis] as i64;
        let indices: Vec<i64> = (0..indices_shape.iter().product::<usize>() as i64)
            .map(|i| (i * 7 + i / 5) % (2 * axis_len) - axis_len)
            .collect();
        let indices = Tensor::from_shape(indices_shape, &indices)?;
        let cpu = GatherElements::new(axis)
            .eval(
                &EvalContext::out_of_plan(),
                tvec!(data.clone().into_tvalue(), indices.clone().into_tvalue()),
            )?
            .remove(0);
        cpu.close_enough(&gather(data, indices, axis)?, Approximation::Exact)
    }

    /// Relative position scores of an attention: batch, heads, queries, buckets.
    #[test]
    fn test_gather_elements_relative_positions() -> TractResult<()> {
        run_against_cpu(f32::datum_type(), &[2, 12, 40, 63], &[2, 12, 40, 40], 3)
    }

    #[test]
    fn test_gather_elements_middle_axis_of_smaller_indices() -> TractResult<()> {
        run_against_cpu(f32::datum_type(), &[4, 5, 6], &[3, 9, 2], 1)
    }

    #[test]
    fn test_gather_elements_dts_and_ranks() -> TractResult<()> {
        for dt in [DatumType::F16, DatumType::BF16, DatumType::I64] {
            run_against_cpu(dt, &[17], &[5], 0)?;
            run_against_cpu(dt, &[2, 1, 2, 3, 1, 5], &[2, 1, 2, 2, 1, 7], 5)?;
        }
        Ok(())
    }

    #[test]
    fn test_gather_elements_out_of_range_indices_yield_zeros() -> TractResult<()> {
        let data = tensor2(&[[1f32, 2., 3.], [4., 5., 6.]]);
        let indices = tensor2(&[[3i64, -4, 1, i64::MAX], [-1, 1 << 40, i64::MIN, 0]]);
        let expected = tensor2(&[[0f32, 0., 2., 0.], [6., 0., 0., 4.]]);
        expected.close_enough(&gather(data, indices, 1)?, Approximation::Exact)
    }
}
