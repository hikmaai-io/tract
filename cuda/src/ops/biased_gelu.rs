use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensorExt;

use crate::kernels::biased_gelu::BiasedGelu;

/// `gelu(x + bias)`, as one kernel, for a device tensor and a vector of its type along its last
/// axis. Wired by [`crate::rewrite_rules::add_bias_in_gelu`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaBiasedGelu;

impl Op for CudaBiasedGelu {
    fn name(&self) -> StaticName {
        "CudaBiasedGelu".into()
    }

    op_as_typed_op!();
}

impl EvalOp for CudaBiasedGelu {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (x, bias) = args_2!(inputs);
        let (x, bias) = (x.to_device_tensor()?, bias.to_device_tensor()?);
        let output = tract_gpu::turn_handler::make_tensor_for_node(ctx, x.datum_type(), x.shape())?;
        crate::with_cuda_stream(|stream| BiasedGelu.dispatch_eval(stream, x, bias, &output))?;
        Ok(tvec!(output.into_tensor().into_tvalue()))
    }
}

impl TypedOp for CudaBiasedGelu {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        tract_gpu::utils::facts_to_device_facts(inputs, |facts| {
            let &[x, bias] = facts else { bail!("Expects a tensor and a bias") };
            ensure!(x.datum_type == bias.datum_type);
            ensure!(x.shape.last() == Some(&bias.shape.volume()));
            Ok(tvec!(x.datum_type.fact(x.shape.clone())))
        })
    }

    as_op!();
}
