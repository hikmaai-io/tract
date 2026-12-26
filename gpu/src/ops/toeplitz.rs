use crate::tensor::DeviceTensorExt;
use tract_core::internal::*;
use tract_core::ops::array::Toeplitz;

/// [`Toeplitz`] as one copy, for the backends whose `copy_nd` takes a negative input stride: it
/// reads its input backwards along a row.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct GpuToeplitz;

impl Op for GpuToeplitz {
    fn name(&self) -> StaticName {
        "GpuToeplitz".into()
    }

    op_as_typed_op!();
}

impl EvalOp for GpuToeplitz {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let input = input.to_device_tensor()?;
        ensure!(input.rank() == 1 && input.strides() == [1] && input.len().is_multiple_of(2));
        let len = input.len() / 2;
        let dt = input.datum_type();
        let output = crate::turn_handler::make_tensor_for_node(ctx, dt, &[len, len])?;
        if len > 0 {
            let offset = len * dt.size_of();
            let (shape, strides) = (output.shape(), output.strides());
            crate::device::get_context()?.copy_nd(
                input,
                offset,
                &[1, -1],
                &output,
                0,
                shape,
                strides,
            )?;
        }
        Ok(tvec!(output.into_tensor().into_tvalue()))
    }
}

impl TypedOp for GpuToeplitz {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        crate::utils::facts_to_device_facts(inputs, |facts| Toeplitz.output_facts(facts))
            .with_context(|| format!("Error while computing facts for {:?}", self.name()))
    }

    as_op!();
}
