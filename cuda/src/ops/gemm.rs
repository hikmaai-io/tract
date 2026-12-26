use crate::kernels::matmul::GgmlGemm;
use crate::ops::GgmlQuantQ81Fact;
use crate::utils::{as_ggml_q_fact, get_ggml_q8_1_fact};

use anyhow::{bail, ensure};
use derive_new::new;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensorExt;

#[derive(Debug, new, Default, Clone, PartialEq, Eq)]
pub struct CudaGgmlGemm {
    /// Multiplies the product, before the bias if there is one.
    pub scale: Option<Arc<Tensor>>,
    /// The weights are `[.., k, n]` rather than `[.., n, k]`. For a product with a bias only.
    pub weights_by_input: bool,
}

impl Op for CudaGgmlGemm {
    fn name(&self) -> StaticName {
        "CudaGgmlGemm".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        let mut info: Vec<String> =
            self.scale.iter().map(|scale| format!("scale: {scale:?}")).collect();
        if self.weights_by_input {
            info.push("weights by input".to_string());
        }
        Ok(info)
    }

    op_as_typed_op!();
}

impl CudaGgmlGemm {
    /// This product, with its output multiplied by `factor`.
    pub fn scaled(self, factor: f32) -> CudaGgmlGemm {
        CudaGgmlGemm { scale: Some(rctensor0(self.alpha() * factor)), ..self }
    }

    /// The factor of the product.
    pub fn alpha(&self) -> f32 {
        self.scale.as_ref().map_or(1., |s| s.cast_to_scalar::<f32>().unwrap())
    }

    pub(crate) fn resolve_output_facts(
        &self,
        inputs: &[&TypedFact],
    ) -> TractResult<TVec<TypedFact>> {
        ensure!(!self.weights_by_input || inputs.len() == 3, "Weights by input without a bias");
        let by_output;
        let (a, b) = match inputs {
            [a, b] => (a, *b),
            [a, b, bias] => {
                let b = if self.weights_by_input {
                    by_output = by_output_fact(b)?;
                    &by_output
                } else {
                    *b
                };
                ensure!(matches!(bias.datum_type, DatumType::F16 | DatumType::BF16));
                ensure!(a.datum_type == bias.datum_type);
                ensure!(bias.shape.iter().product::<TDim>() == b.shape[b.rank() - 2]);
                (a, b)
            }
            _ => bail!("Expects 2 inputs, or 3 with a bias"),
        };

        if a.datum_type.is_number() && b.datum_type.is_number() && a.is_plain() && b.is_plain() {
            ensure!(a.rank() == b.rank());
            ensure!(a.rank() >= 2);
            let (ak, bk) = (&a.shape[a.rank() - 1], &b.shape[b.rank() - 1]);
            ensure!(ak.compatible_with(bk), "Incompatible contraction dim: {ak} vs {bk}");
            let out_shape = GgmlGemm.output_shape(&a.shape, &b.shape);
            Ok(tvec![a.datum_type().unwrap().fact(out_shape)])
        } else if as_ggml_q_fact(inputs[1]).is_some() {
            let Some(b_ggml_qf) =
                inputs[0].exotic_fact.as_ref().and_then(|of| of.downcast_ref::<GgmlQuantQ81Fact>())
            else {
                bail!("Expected GGML Q81 activations for a block-quant MM")
            };
            let a_shape: ShapeFact =
                a.shape.iter().cloned().chain(b_ggml_qf.in_shape().to_owned()).collect();
            // b.shape already carries the full logical dimensions after the
            // exotic-storage refactoring — no need to chain with BlockQuantFact.shape().
            let out_shape = GgmlGemm.output_shape(&a_shape, &b.shape);
            Ok(tvec![DatumType::F32.fact(out_shape)])
        } else {
            bail!("Unsupported datum type configuration for GEMM")
        }
    }
}

/// Weights by output, `[.., n, k]`, from the fact of weights by input.
fn by_output_fact(weights: &TypedFact) -> TractResult<TypedFact> {
    let rank = weights.rank();
    ensure!(rank >= 2 && weights.is_plain());
    let mut shape = weights.shape.to_tvec();
    shape.swap(rank - 2, rank - 1);
    Ok(weights.datum_type.fact(shape))
}

impl EvalOp for CudaGgmlGemm {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        ensure!(inputs.len() == 2 || inputs.len() == 3);
        let bias = inputs.get(2).map(|b| b.to_device_tensor()).transpose()?;
        let (act_raw, weights_raw) = (&inputs[0], &inputs[1]);
        let activs = act_raw
            .to_device_tensor()
            .with_context(|| format!("A tensor is not a cuda tensor: {act_raw:?}"))?;
        let weights = weights_raw
            .to_device_tensor()
            .with_context(|| format!("B tensor is not a cuda tensor {weights_raw:?}"))?;

        let (activ_shape, mut weights_shape) =
            crate::kernels::matmul::get_concrete_shapes(activs, weights)?;
        if self.weights_by_input {
            let rank = weights_shape.len();
            weights_shape.swap(rank - 2, rank - 1);
        }

        let out_shape = GgmlGemm.output_shape(&activ_shape, &weights_shape);
        let out_dt =
            if get_ggml_q8_1_fact(activs).is_some() { DatumType::F32 } else { activs.datum_type() };
        let out = tract_gpu::turn_handler::make_tensor_for_node(ctx, out_dt, &out_shape)?;

        crate::with_cuda_stream(|stream| {
            if self.weights_by_input {
                let bias = bias.context("Weights by input without a bias")?;
                GgmlGemm.dispatch_by_input(stream, activs, weights, self.alpha(), bias, &out)
            } else {
                GgmlGemm.dispatch_eval(stream, activs, weights, self.alpha(), bias, &out)
            }
        })?;

        Ok(tvec![out.into_tensor().into_tvalue()])
    }
}

impl TypedOp for CudaGgmlGemm {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        tract_gpu::utils::facts_to_device_facts(inputs, |input_facts| {
            self.resolve_output_facts(input_facts)
        })
        .with_context(|| format!("Error while computing output facts for {}", self.name()))
    }

    fn cost(&self, inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        tract_gpu::utils::get_device_facts(inputs, |input_facts| {
            let activs = input_facts[0];
            let k = match activs
                .exotic_fact
                .as_ref()
                .and_then(|f| f.downcast_ref::<GgmlQuantQ81Fact>())
            {
                Some(q8_1) => q8_1.in_shape().last().cloned(),
                None => activs.shape.last().cloned(),
            }
            .context("GEMM activations without a contraction axis")?;
            let fma = self.resolve_output_facts(input_facts)?[0].shape.iter().product::<TDim>() * k;
            if input_facts[0].datum_type == f16::datum_type() {
                Ok(tvec!((Cost::FMA(f16::datum_type()), fma)))
            } else {
                Ok(tvec!((Cost::FMA(f32::datum_type()), fma)))
            }
        })
        .with_context(|| format!("Error while computing cost for {:?}", self.name()))
    }

    as_op!();
}
