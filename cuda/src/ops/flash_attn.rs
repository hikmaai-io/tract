use crate::kernels::flash_attn::CudaFlashAttn;
use derive_new::new;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;
use tract_gpu::tensor::DeviceTensorExt;

/// Which of Q, K and V come in one tensor, one after the other along the heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Packing {
    Apart,
    KeysValues,
    All,
}

/// Attention in one kernel, over Q, K and V of shape `[B, H, S, D]`, in as many tensors as
/// `packing` leaves, then a mask if any. The output is `[B, H, S, D]`, or `[B, S, H, D]` when
/// `heads_inside`.
#[derive(Clone, Debug, new, PartialEq)]
pub struct CudaFlashAttention {
    pub scale: f32,
    pub is_causal: bool,
    pub packing: Packing,
    pub heads_inside: bool,
}
impl Eq for CudaFlashAttention {}

impl Op for CudaFlashAttention {
    fn name(&self) -> StaticName {
        "CudaFlashAttention".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("packing: {:?}, heads inside: {}", self.packing, self.heads_inside)])
    }

    op_as_typed_op!();
}

impl CudaFlashAttention {
    /// How many of the inputs, the first ones, carry Q, K and V.
    pub fn qkv_inputs(&self) -> usize {
        match self.packing {
            Packing::Apart => 3,
            Packing::KeysValues => 2,
            Packing::All => 1,
        }
    }

    /// How many of Q, K and V the input `ix`, one of `qkv_inputs`, holds.
    fn packed_in(&self, ix: usize) -> usize {
        match (self.packing, ix) {
            (Packing::All, _) => 3,
            (Packing::KeysValues, 1) => 2,
            _ => 1,
        }
    }
}

impl EvalOp for CudaFlashAttention {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        crate::with_cuda_stream(|stream| {
            let (qkv, mask) = inputs.split_at_checked(self.qkv_inputs()).context(
                "flash-attn expects [q, k, v, (mask)], [q, kv, (mask)] or [qkv, (mask)]",
            )?;
            let mut parts: TVec<DeviceTensor> = tvec!();
            for (ix, tensor) in qkv.iter().enumerate() {
                let tensor = tensor.to_device_tensor()?;
                let packed = self.packed_in(ix);
                let heads = tensor.shape()[1] / packed;
                for part in 0..packed {
                    parts.push(tensor.window(1, part * heads..(part + 1) * heads)?);
                }
            }
            let [q, k, v] = &*parts else { bail!("Q, K and V in {} parts", parts.len()) };
            let mask = mask.first().map(|m| m.to_device_tensor()).transpose()?;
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
            ensure!(facts.len() >= self.qkv_inputs());
            let dt = facts[0].datum_type;

            ensure!(facts.iter().all(|f| f.rank() == 4));
            let mut parts: TVec<TVec<TDim>> = tvec!();
            for (ix, fact) in facts[..self.qkv_inputs()].iter().enumerate() {
                let mut shape = fact.shape.to_tvec();
                let packed = self.packed_in(ix);
                if packed > 1 {
                    let heads = shape[1].to_usize()?;
                    ensure!(heads.is_multiple_of(packed), "{heads} heads for {packed} tensors");
                    shape[1] = (heads / packed).to_dim();
                }
                parts.extend(std::iter::repeat_n(shape, packed));
            }
            let mut shape = CudaFlashAttn.output_shape(&parts[0], &parts[1], &parts[2])?;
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
