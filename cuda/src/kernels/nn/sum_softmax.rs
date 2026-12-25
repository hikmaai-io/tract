use crate::context::{TractCudaStream, cuda_context};
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::nn::Softmax;
use crate::kernels::utils::compute_broadcast_strides;
use crate::kernels::{LibraryName, WARP_SIZE, get_cuda_view};
use cudarc::driver::LaunchConfig;
use tract_core::internal::*;
use tract_gpu::ops::sum_softmax::{MAX_ADDENDS, MAX_RANK, SumMask};
use tract_gpu::tensor::DeviceTensor;

/// Rows a block takes, one for each of its warps.
const BLOCK_ROWS: usize = 4;

pub fn is_supported_dt(dt: DatumType) -> bool {
    Softmax::is_supported_dt(dt)
}

pub fn kernel_name(dt: DatumType, addends: usize, masked: bool) -> TractResult<String> {
    ensure!(is_supported_dt(dt), "Unsupported dt {dt:?} for cuda sum softmax");
    ensure!((1..=MAX_ADDENDS).contains(&addends));
    let masked = if masked { "masked_" } else { "" };
    Ok(format!("sum_softmax_{addends}_{masked}{}", DeviceTensor::tname(dt)?))
}

fn dispatch_eval(
    stream: &TractCudaStream,
    addends: &[&DeviceTensor],
    mask: Option<(&DeviceTensor, &SumMask)>,
    output: &DeviceTensor,
) -> TractResult<()> {
    let dt = output.datum_type();
    ensure!(addends.iter().all(|a| a.datum_type() == dt));
    ensure!(output.rank() <= MAX_RANK && output.rank() > 0);
    ensure!(output.strides() == &*Tensor::natural_strides(output.shape()));
    let strides = |input: &DeviceTensor| -> TractResult<TVec<i32>> {
        ensure!(input.rank() == output.rank());
        ensure!(input.shape().iter().zip(output.shape()).all(|(i, o)| i == o || *i == 1));
        let mut strides = tvec!(0; MAX_RANK - input.rank());
        strides.extend(compute_broadcast_strides::<i32>(input.shape(), input.strides())?);
        Ok(strides)
    };
    let mut shape = tvec!(1; MAX_RANK - output.rank());
    shape.extend_from_slice(output.shape());
    let blocks = i32::try_from(shape[..3].iter().product::<usize>().div_ceil(BLOCK_ROWS))?;
    ensure!(shape.iter().all(|&dim| i32::try_from(dim).is_ok()));

    let func = cuda_context()
        .load_pipeline(LibraryName::NN, kernel_name(dt, addends.len(), mask.is_some())?)?;
    let addend_views: TVec<_> = addends.iter().map(|a| get_cuda_view(a)).collect();
    let mask_view = mask.map(|(mask, _)| get_cuda_view(mask));
    let output_view = get_cuda_view(output);
    let mut args = TractLaunchArgs::new(stream, &func);
    for slot in 0..MAX_ADDENDS {
        match addend_views.get(slot) {
            Some(view) => args.push_view(view),
            None => args.push_null_ptr(),
        }
    }
    match &mask_view {
        Some(view) => args.push_view(view),
        None => args.push_null_ptr(),
    }
    args.push_view(&output_view);
    args.push_i32(mask.is_some_and(|(_, mask)| mask.keep) as i32);
    args.push::<f32>(match mask {
        Some((_, mask)) => mask.fill.cast_to_scalar::<f32>()?,
        None => 0.,
    });
    args.push_slice_i32(&shape);
    for slot in 0..MAX_ADDENDS {
        let strides = addends.get(slot).map(|a| strides(a)).transpose()?;
        args.push_slice_i32(&strides.unwrap_or_else(|| tvec!(0; MAX_RANK)));
    }
    let mask_strides = mask.map(|(mask, _)| strides(mask)).transpose()?;
    args.push_slice_i32(&mask_strides.unwrap_or_else(|| tvec!(0; MAX_RANK)));
    args.launch(LaunchConfig {
        grid_dim: (blocks as _, 1, 1),
        block_dim: (WARP_SIZE as _, BLOCK_ROWS as _, 1),
        shared_mem_bytes: 0,
    })
}

pub fn cuda_sum_softmax_dispatch(
    addends: &[&DeviceTensor],
    mask: Option<(&DeviceTensor, &SumMask)>,
    output: &DeviceTensor,
) -> TractResult<()> {
    crate::with_cuda_stream(|stream| dispatch_eval(stream, addends, mask, output))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tract_core::ops::logic::Iff;
    use tract_core::ops::math::Add;
    use tract_core::ops::nn;
    use tract_gpu::tensor::IntoDevice;

    /// Against the operators it stands for, computed one by one: the result has the same bits, but
    /// for the exponential, which is not the one of the host.
    fn check(
        dt: DatumType,
        shapes: &[&[usize]],
        mask: Option<(&[usize], bool, f32)>,
    ) -> TractResult<()> {
        let value = |i: usize| (i * 37 % 1009) as f32 / 101. - 5.;
        let mut seed = 0;
        let mut tensor = |shape: &[usize]| -> TractResult<Tensor> {
            let len = shape.iter().product::<usize>();
            seed += 13;
            let values: Vec<f32> = (seed..seed + len).map(value).collect();
            Ok(Tensor::from_shape(shape, &values)?.cast_to_dt(dt)?.into_owned())
        };
        let addends = shapes.iter().map(|s| tensor(s)).collect::<TractResult<Vec<_>>>()?;
        let mut sum = addends[0].clone().into_tvalue();
        for addend in &addends[1..] {
            sum = tract_core::ops::binary::TypedBinOp(Box::new(Add), None)
                .eval(&EvalContext::out_of_plan(), tvec!(sum, addend.clone().into_tvalue()))?
                .remove(0);
        }
        let mask = mask
            .map(|(shape, keep, fill)| -> TractResult<_> {
                let len = shape.iter().product::<usize>();
                // The first row has nothing but the fill.
                let row = shape[shape.len() - 1];
                let values: Vec<bool> =
                    (0..len).map(|i| (i >= row && i * 7 % 5 != 0) == keep).collect();
                let fill = tensor0(fill).cast_to_dt(dt)?.into_owned().into_arc_tensor();
                Ok((Tensor::from_shape(shape, &values)?, SumMask { keep, fill }))
            })
            .transpose()?;
        if let Some((values, SumMask { keep, fill })) = &mask {
            let fill = fill.clone().into_tvalue();
            let (yes, no) = if *keep { (sum, fill) } else { (fill, sum) };
            sum = Iff
                .eval(&EvalContext::out_of_plan(), tvec!(values.clone().into_tvalue(), yes, no))?
                .remove(0);
        }
        let expected = nn::Softmax::new(tvec!(sum.rank() - 1), None, nn::SoftmaxKind::Softmax)
            .eval(&EvalContext::out_of_plan(), tvec!(sum))?
            .remove(0);
        let found = crate::with_cuda_stream(|stream| {
            let addends =
                addends.into_iter().map(|a| a.into_device()).collect::<TractResult<Vec<_>>>()?;
            let mask =
                mask.map(|(v, m)| -> TractResult<_> { Ok((v.into_device()?, m)) }).transpose()?;
            let output = unsafe { DeviceTensor::uninitialized_dt(dt, expected.shape())? };
            dispatch_eval(
                stream,
                &addends.iter().collect::<Vec<_>>(),
                mask.as_ref().map(|(v, m): &(DeviceTensor, SumMask)| (v, m)),
                &output,
            )?;
            stream.synchronize()?;
            Ok(output.to_host()?.into_tensor())
        })?;
        found
            .close_enough(&expected, Approximation::Approximate)
            .with_context(|| format!("{dt:?} {shapes:?} masked {:?}", mask_name(shapes.len())))
    }

    fn mask_name(addends: usize) -> String {
        format!("with {addends} addends")
    }

    #[test]
    fn sum_softmax_of_many_matrices() -> TractResult<()> {
        check(DatumType::F32, &[&[70_000, 1, 3], &[1, 1, 3]], None)
    }

    #[test]
    fn sum_softmax_matches_its_operators() -> TractResult<()> {
        for dt in [DatumType::F32, DatumType::F16] {
            for cols in [1, 31, 32, 33, 200, 1500] {
                let all: &[usize] = &[2, 3, 9, cols];
                check(dt, &[all, all], None)?;
                check(dt, &[&[2, 1, 3, cols], &[2, 5, 1, cols]], None)?;
                check(dt, &[all, &[1, 3, 1, cols], &[2, 1, 9, 1]], None)?;
                for keep in [true, false] {
                    check(dt, &[all], Some((all, keep, -1000.)))?;
                    check(dt, &[all, all, all], Some((&[2, 1, 9, cols], keep, -1000.)))?;
                    check(dt, &[&all[1..], &all[1..]], Some((&[1, 9, cols], keep, -1000.)))?;
                }
            }
        }
        Ok(())
    }
}
