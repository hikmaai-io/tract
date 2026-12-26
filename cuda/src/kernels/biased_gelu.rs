use cudarc::driver::LaunchConfig;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;

use crate::context::{TractCudaStream, cuda_context};
use crate::kernels::element_wise::THREADS_PER_BLOCK;
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::{LibraryName, get_cuda_view};

/// `gelu(x + bias)`, the exact GELU, over a packed `x` in f16 or bf16 and a `bias` of its type
/// along its last axis. Computes in f32 and rounds once to that type.
#[derive(Debug, Clone, Default, Copy, PartialEq, Eq, Hash)]
pub struct BiasedGelu;

impl BiasedGelu {
    pub fn is_supported_dt(dt: DatumType) -> bool {
        matches!(dt, DatumType::F16 | DatumType::BF16)
    }

    fn kernel_name(&self, dt: DatumType) -> TractResult<String> {
        ensure!(Self::is_supported_dt(dt), "Unsupported dt {dt:?} for cuda biased_gelu");
        Ok(format!("biased_gelu_{}", DeviceTensor::tname(dt)?))
    }

    pub fn all_functions() -> Vec<String> {
        [DatumType::F16, DatumType::BF16]
            .into_iter()
            .filter_map(|dt| BiasedGelu.kernel_name(dt).ok())
            .collect()
    }

    pub fn dispatch_eval(
        &self,
        stream: &TractCudaStream,
        x: &DeviceTensor,
        bias: &DeviceTensor,
        output: &DeviceTensor,
    ) -> TractResult<()> {
        let dt = x.datum_type();
        ensure!(bias.datum_type() == dt && output.datum_type() == dt);
        ensure!(output.shape() == x.shape() && x.shape().last() == Some(&bias.len()));
        let natural = Tensor::natural_strides(x.shape());
        ensure!(
            [x, output].iter().all(|t| t.strides() == &*natural)
                && bias.strides() == &*Tensor::natural_strides(bias.shape()),
            "cuda biased_gelu expects packed tensors"
        );
        if x.len() == 0 {
            return Ok(());
        }
        let segment = 16 / dt.size_of();
        let vectorized = bias.len().is_multiple_of(segment)
            && [x, bias, output].iter().all(|t| t.buffer_offset::<usize>().is_multiple_of(16));
        let threads = if vectorized { x.len() / segment } else { x.len() };

        let func = cuda_context().load_pipeline(LibraryName::ElementWise, self.kernel_name(dt)?)?;
        let [x_view, b_view, o_view] = [x, bias, output].map(get_cuda_view);
        let mut launch_args = TractLaunchArgs::new(stream, &func);
        launch_args.push_view(&x_view);
        launch_args.push_view(&b_view);
        launch_args.push_view(&o_view);
        launch_args.push::<i64>(x.len() as i64);
        launch_args.push::<i64>(bias.len() as i64);
        launch_args.push_i32(vectorized as i32);
        launch_args.launch(LaunchConfig {
            grid_dim: (threads.div_ceil(THREADS_PER_BLOCK) as _, 1, 1),
            block_dim: (THREADS_PER_BLOCK as _, 1, 1),
            shared_mem_bytes: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tract_core::ops::nn::gelu_exact::gelu_exact;
    use tract_gpu::tensor::IntoDevice;

    #[test]
    fn biased_gelu_matches_the_sum_in_f32() -> TractResult<()> {
        crate::with_cuda_stream(|stream| {
            for dt in [DatumType::F16, DatumType::BF16] {
                // The last axis of 27 takes the threads one element at a time.
                for (rows, n) in [(3, 1000), (5, 27), (1, 8), (0, 16)] {
                    let values = |shape: &[usize], seed: usize| -> TractResult<Tensor> {
                        let len = shape.iter().product::<usize>();
                        let values: Vec<f32> =
                            (0..len).map(|i| ((i * 37 + seed) % 101) as f32 / 16. - 3.).collect();
                        Ok(Tensor::from_shape(shape, &values)?.cast_to_dt(dt)?.into_owned())
                    };
                    let (x, bias) = (values(&[rows, n], 0)?, values(&[n], 13)?);
                    let mut sum = x.cast_to::<f32>()?.into_owned();
                    let addend = bias.cast_to::<f32>()?.into_owned();
                    for (mut row, _) in
                        sum.to_plain_array_view_mut::<f32>()?.outer_iter_mut().zip(0..rows)
                    {
                        row += &addend.to_plain_array_view::<f32>()?;
                    }
                    let expected = gelu_exact()
                        .eval(&EvalContext::out_of_plan(), tvec!(sum.into_tvalue()))?
                        .remove(0);
                    let output = DeviceTensor::uninitialized_dt(dt, &[rows, n])?;
                    let (x, bias) = (x.into_device()?, bias.into_device()?);
                    BiasedGelu.dispatch_eval(stream, &x, &bias, &output)?;
                    let expected = expected.cast_to_dt(dt)?;
                    output
                        .to_host()?
                        .close_enough(&expected, Approximation::Close)
                        .with_context(|| format!("{dt:?}, {rows} rows of {n}"))?;
                }
            }
            Ok(())
        })
    }
}
