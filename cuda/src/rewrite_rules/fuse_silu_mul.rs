use tract_core::internal::*;
use tract_core::ops::math::Mul;
use tract_core::ops::nn::Silu;
use tract_gpu::fact::DeviceTypedFactExt;
use tract_gpu::ops::binary::GpuBinOp;
use tract_gpu::ops::cast::GpuCast;
use tract_gpu::ops::element_wise::GpuElementWise;
use tract_gpu::rule_ensure;

use crate::kernels::silu_mul::SiluMul;
use crate::ops::CudaSiluMul;

/// Search pattern => SILU(A) * B, A and B of one shape and of type F32, F16 or BF16, the SILU
/// feeding nothing but the multiply: the gate of a SwiGLU feed-forward. Rewrites to
/// SILU_MUL(A, B), one pass that never writes SILU(A) to memory.
///
/// Runs on translated device ops, before the axis-op fusions, so A and B are still packed.
pub fn fuse_silu_mul(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    op: &GpuBinOp,
) -> TractResult<Option<TypedModelPatch>> {
    rule_ensure!(op.mini_op.is::<Mul>());
    let is_silu = |o: OutletId| {
        let n = model.node(o.node);
        n.op_as::<GpuElementWise>().is_some_and(|ew| ew.mini_op.is::<Silu>())
            && n.outputs[0].successors.len() == 1
    };
    rule_if_some!(slot = (0..2).find(|&s| is_silu(node.inputs[s])));
    let silu = model.node(node.inputs[slot].node);
    let (a, b) = (silu.inputs[0], node.inputs[1 - slot]);

    let fact = |o: OutletId| -> TractResult<TypedFact> {
        let f = model.outlet_fact(o)?;
        Ok(f.as_device_fact().map(|d| (**d).clone()).unwrap_or_else(|| f.clone()))
    };
    let (a_fact, b_fact) = (fact(a)?, fact(b)?);
    rule_ensure!(SiluMul::is_supported_dt(a_fact.datum_type));
    rule_ensure!(a_fact.datum_type == b_fact.datum_type);
    rule_ensure!(a_fact.shape == b_fact.shape && a_fact.is_plain() && b_fact.is_plain());

    let mut patch = TypedModelPatch::default();
    let inputs = [patch.tap_model(model, a)?, patch.tap_model(model, b)?];
    let out = patch.wire_node(format!("{node_name}.silu_mul"), CudaSiluMul, &inputs)?;
    patch.shunt_outside(model, node.id.into(), out[0])?;
    Ok(Some(patch))
}

/// Search pattern => CAST(SILU_MUL(CAST(A, F32), CAST(B, F32)), H), A and B of half type H (F16 or
/// BF16): a SwiGLU gate kept in F32 in a model of half precision. Rewrites to one SILU_MUL on A
/// and B, which the kernel computes in F32 and rounds once to H: the same arithmetic, without the
/// three casts' round trips through memory.
///
/// Runs on translated device ops, before the axis-op fusions wrap the casts.
pub fn fold_silu_mul_casts(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    op: &CudaSiluMul,
) -> TractResult<Option<TypedModelPatch>> {
    rule_ensure!(!model.outputs.contains(&node.id.into()));
    rule_if_some!(cast_out = model.single_succ(node.id)?);
    rule_if_some!(half = cast_out.op_as::<GpuCast>().map(|c| c.to));
    rule_ensure!(matches!(half, DatumType::F16 | DatumType::BF16));
    let mut patch = TypedModelPatch::default();
    let mut inputs = tvec!();
    for input in &node.inputs {
        let cast_in = model.node(input.node);
        rule_ensure!(cast_in.op_as::<GpuCast>().is_some_and(|c| c.to == DatumType::F32));
        let from = model.outlet_fact(cast_in.inputs[0])?;
        let from = from.as_device_fact().map(|d| d.datum_type).unwrap_or(from.datum_type);
        rule_ensure!(from == half);
        inputs.push(patch.tap_model(model, cast_in.inputs[0])?);
    }
    let out = patch.wire_node(format!("{node_name}.casts-folded"), op.clone(), &inputs)?;
    patch.shunt_outside(model, cast_out.id.into(), out[0])?;
    Ok(Some(patch))
}
