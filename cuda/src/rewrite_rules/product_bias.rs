use tract_core::internal::*;
use tract_core::ops::nn::GeluExact;
use tract_gpu::ops::change_axes::GpuAxisOp;
use tract_gpu::ops::element_wise::GpuElementWise;
use tract_gpu::ops::layer_norm::GpuLayerNorm;
use tract_gpu::rule_ensure;

use super::weights_by_input::plain_weights;
use super::weights_by_input::wire_by_input;
use crate::ops::CudaBiasedGelu;
use crate::ops::CudaGgmlGemm;

/// A GEMM with a bias, and the axis ops on the way to its one reader.
struct BiasedProduct<'a> {
    gemm: &'a TypedNode,
    axis_ops: TVec<&'a TypedNode>,
}

impl<'a> BiasedProduct<'a> {
    /// The one `outlet` comes from, if any, when the bias runs along the last axis of `outlet`.
    fn behind(model: &'a TypedModel, outlet: OutletId) -> TractResult<Option<BiasedProduct<'a>>> {
        let mut axis_ops = tvec!();
        let mut wire = outlet;
        let gemm = loop {
            let node = model.node(wire.node);
            rule_if!(!model.outputs.contains(&wire));
            rule_if!(model.outlet_successors(wire).len() == 1);
            if !node.op_is::<GpuAxisOp>() {
                break node;
            }
            axis_ops.push(node);
            wire = node.inputs[0];
        };
        rule_if!(gemm.op_is::<CudaGgmlGemm>() && gemm.inputs.len() == 3);
        axis_ops.reverse();
        let mut axis = model.outlet_fact(wire)?.rank() - 1;
        for node in &axis_ops {
            let op = node.op_as::<GpuAxisOp>().unwrap();
            rule_if_some!(moved = op.inner.transform_axis(axis));
            axis = moved;
        }
        rule_if!(axis + 1 == model.outlet_fact(outlet)?.rank());
        Ok(Some(BiasedProduct { gemm, axis_ops }))
    }

    /// The product without its bias, its weights by input, and the bias.
    fn wire_apart(
        &self,
        model: &TypedModel,
        patch: &mut TypedModelPatch,
    ) -> TractResult<Option<[OutletId; 2]>> {
        let op = self.gemm.op_as::<CudaGgmlGemm>().unwrap();
        let mut inputs = patch.taps(model, &self.gemm.inputs)?;
        if !op.weights_by_input {
            rule_if_some!(weights = plain_weights(model, self.gemm)?);
            inputs[1] = wire_by_input(model, patch, self.gemm, weights)?;
        }
        let bias = inputs.pop().unwrap();
        let op = CudaGgmlGemm { weights_by_input: true, ..op.clone() };
        let name = |node: &TypedNode| format!("{}.without_bias", node.name);
        let mut wire = patch.wire_node(name(self.gemm), op, &inputs)?;
        for node in &self.axis_ops {
            wire = patch.wire_node(name(node), node.op.clone(), &wire)?;
        }
        Ok(Some([wire[0], bias]))
    }
}

/// Search pattern => LAYER_NORM(GEMM(A, W, BIAS) [-> axis ops] + R, ..), the `has_residual` form
/// over the last axis, the GEMM on either side and read by the norm only. Rewrites to the
/// `has_offset` form over GEMM(A, W), which adds the bias as it reads: cuBLASLt takes longer over a
/// product that has one.
///
/// Runs after `weights_by_input`, and before the axis-op fusions wrap the GEMM.
pub fn add_bias_in_layer_norm(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _node_name: &str,
    op: &GpuLayerNorm,
) -> TractResult<Option<TypedModelPatch>> {
    rule_ensure!(op.has_residual && !op.has_offset);
    rule_ensure!(op.axis + 1 == model.outlet_fact(node.id.into())?.rank());
    let mut found = None;
    for (slot, input) in node.inputs[..2].iter().enumerate() {
        if let Some(product) = BiasedProduct::behind(model, *input)? {
            found = Some((slot, product));
            break;
        }
    }
    rule_if_some!((slot, product) = found);

    let mut patch = TypedModelPatch::default();
    rule_if_some!([product, bias] = product.wire_apart(model, &mut patch)?);
    let mut inputs = patch.taps(model, &node.inputs)?;
    inputs.remove(slot);
    // The norm adds the offset to its first input, before the residual.
    inputs.insert(0, product);
    inputs.insert(2, bias);
    let norm = GpuLayerNorm { has_offset: true, ..op.clone() };
    let wire = patch.wire_node(&node.name, norm, &inputs)?;
    patch.shunt_outside(model, node.id.into(), wire[0])?;
    Ok(Some(patch))
}

/// Search pattern => GELU(GEMM(A, W, BIAS) [-> axis ops]), the exact GELU, the GEMM in f16 or bf16
/// and read by the GELU only. Rewrites to BIASED_GELU(GEMM(A, W), BIAS), for the reason given at
/// [`add_bias_in_layer_norm`].
///
/// Runs along with `add_bias_in_layer_norm`.
pub fn add_bias_in_gelu(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _node_name: &str,
    op: &GpuElementWise,
) -> TractResult<Option<TypedModelPatch>> {
    rule_ensure!(op.mini_op.is::<GeluExact>());
    rule_if_some!(product = BiasedProduct::behind(model, node.inputs[0])?);
    let mut patch = TypedModelPatch::default();
    rule_if_some!(inputs = product.wire_apart(model, &mut patch)?);
    let wire = patch.wire_node(&node.name, CudaBiasedGelu, &inputs)?;
    patch.shunt_outside(model, node.id.into(), wire[0])?;
    Ok(Some(patch))
}
