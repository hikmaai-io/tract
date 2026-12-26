use crate::kernels::flash_attn::CudaFlashAttn;
use derive_new::new;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensorExt;

/// Attention in one kernel, over Q, K and V of shape `[B, H, S, D]`, then a mask if any. The output
/// is `[B, H, S, D]`, or `[B, S, H, D]` when `heads_inside`.
#[derive(Clone, Debug, new, PartialEq)]
pub struct CudaFlashAttention {
    pub scale: f32,
    pub is_causal: bool,
    pub heads_inside: bool,
}
impl Eq for CudaFlashAttention {}

impl Op for CudaFlashAttention {
    fn name(&self) -> StaticName {
        "CudaFlashAttention".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("heads inside: {}", self.heads_inside)])
    }

    op_as_typed_op!();
}

impl EvalOp for CudaFlashAttention {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        crate::with_cuda_stream(|stream| {
            ensure!(inputs.len() >= 3, "flash-attn expects [q, k, v, (mask)]");

            let q = inputs[0].to_device_tensor()?;
            let k = inputs[1].to_device_tensor()?;
            let v = inputs[2].to_device_tensor()?;
            let mask = inputs.get(3).map(|m| m.to_device_tensor()).transpose()?;
            let shape = CudaFlashAttn.output_shape(q.shape(), k.shape(), v.shape())?;
            let mut shape_out = shape.clone();
            if self.heads_inside {
                shape_out.swap(1, 2);
            }
            let output =
                tract_gpu::turn_handler::make_tensor_for_node(ctx, q.datum_type(), &shape_out)?;
            let mut by_heads = output.clone();
            if self.heads_inside {
                let mut strides: TVec<isize> = output.strides().into();
                strides.swap(1, 2);
                by_heads = by_heads.reshaped(shape)?.restrided(strides)?;
            }
            CudaFlashAttn.dispatch_eval(
                stream,
                q,
                k,
                v,
                mask,
                self.scale,
                &by_heads,
                self.is_causal,
            )?;
            Ok(tvec!(output.into_tensor().into_tvalue()))
        })
    }
}

impl TypedOp for CudaFlashAttention {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        tract_gpu::utils::facts_to_device_facts(inputs, |facts| {
            ensure!(facts.len() >= 3);
            let dt = facts[0].datum_type;

            ensure!(facts.iter().all(|f| f.rank() == 4));
            let mut shape =
                CudaFlashAttn.output_shape(&facts[0].shape, &facts[1].shape, &facts[2].shape)?;
            if self.heads_inside {
                shape.swap(1, 2);
            }
            let fact = dt.fact(shape);
            Ok(tvec!(fact))
        })
        .with_context(|| format!("Error while computing facts for {:?}", self.name()))
    }

    as_op!();
}
