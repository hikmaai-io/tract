use tract_core::internal::*;
use tract_core::ops::konst::Const;
use tract_core::ops::math::Mul;
use tract_gpu::fact::DeviceTypedFactExt;
use tract_gpu::ops::binary::GpuBinOp;
use tract_gpu::ops::change_axes::GpuAxisOp;
use tract_gpu::ops::gather_elements::GpuGatherElements;
use tract_gpu::ops::slice::GpuSlice;
use tract_gpu::rule_ensure;
use tract_gpu::tensor::DeviceTensorExt;

use crate::ops::CudaGgmlGemm;

/// The factor of a product by a constant of one element, and the outlet it scales.
fn scaled_outlet(model: &TypedModel, node: &TypedNode) -> TractResult<Option<(f32, OutletId)>> {
    rule_if_some!(op = node.op_as::<GpuBinOp>());
    rule_ensure!(op.mini_op.is::<Mul>());
    for slot in 0..2 {
        let konst = model.node(node.inputs[slot].node);
        let Some(konst) = konst.op_as::<Const>() else { continue };
        let x = model.outlet_fact(node.inputs[1 - slot])?;
        let output = model.outlet_fact(node.id.into())?;
        if konst.val().len() == 1
            && x.shape == output.shape
            && float_dt(x).is_some()
            && float_dt(x) == float_dt(output)
        {
            let value = match konst.val().as_device_tensor() {
                Some(value) => value.to_host()?,
                None => konst.val().clone(),
            };
            return Ok(Some((value.cast_to_scalar::<f32>()?, node.inputs[1 - slot])));
        }
    }
    Ok(None)
}

fn float_dt(fact: &TypedFact) -> Option<DatumType> {
    let fact = fact.as_device_fact().map(|d| &**d).unwrap_or(fact);
    Some(fact.datum_type).filter(|dt| fact.is_plain() && dt.is_float())
}

/// The GEMM of plain floats at `node` with its output multiplied by `scale`, when cuBLAS computes
/// it: the batches match or one side has none, and the alpha is a normal number in its type.
fn scaled_gemm(
    model: &TypedModel,
    node: &TypedNode,
    scale: f32,
) -> TractResult<Option<CudaGgmlGemm>> {
    rule_if_some!(gemm = node.op_as::<CudaGgmlGemm>());
    rule_ensure!(node.inputs.len() == 2);
    let facts = model.node_input_facts(node.id)?;
    rule_if_some!(dt = float_dt(facts[0]));
    rule_ensure!(facts.iter().all(|f| float_dt(f) == Some(dt)));
    let batch = |fact: &TypedFact| -> TDim {
        let shape = fact.as_device_fact().map(|d| &d.shape).unwrap_or(&fact.shape);
        shape[..shape.rank() - 2].iter().product()
    };
    let (activs, weights) = (batch(facts[0]), batch(facts[1]));
    rule_ensure!(activs == weights || activs.is_one() || weights.is_one());
    let gemm = gemm.clone().scaled(scale);
    let alpha = tensor0(gemm.alpha()).cast_to_dt(dt)?.cast_to_scalar::<f32>()?;
    let smallest =
        if dt == f16::datum_type() { f16::MIN_POSITIVE.to_f32() } else { f32::MIN_POSITIVE };
    rule_ensure!(alpha.is_finite() && alpha.abs() >= smallest);
    Ok(Some(gemm))
}

/// Search pattern => GEMM(A, W) [-> axis ops, slices and gathers] * SCALE, SCALE a constant of one
/// element. Rewrites to a GEMM with the scale as its alpha, followed by the same operators.
///
/// Runs before `fuse_gemm_bias`, which can then add a bias to the scaled product.
pub fn fuse_gemm_output_scale(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _node_name: &str,
    _op: &GpuBinOp,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if_some!((scale, mut wire) = scaled_outlet(model, node)?);
    let mut between = tvec!();
    let gemm = loop {
        let prev = model.node(wire.node);
        rule_ensure!(prev.outputs.len() == 1 && prev.outputs[0].successors.len() == 1);
        rule_ensure!(!model.output_outlets()?.contains(&wire));
        let keeps_values = prev.op_is::<GpuAxisOp>()
            || prev.op_is::<GpuSlice>()
            || prev.op_is::<GpuGatherElements>();
        if !keeps_values {
            break prev;
        }
        between.push(prev);
        wire = prev.inputs[0];
    };
    rule_if_some!(scaled = scaled_gemm(model, gemm, scale)?);

    let mut patch = TypedModelPatch::default();
    let inputs = patch.taps(model, &gemm.inputs)?;
    let mut wire = patch.wire_node(format!("{}.scaled", gemm.name), scaled, &inputs)?;
    for node in between.into_iter().rev() {
        wire.extend(patch.taps(model, &node.inputs[1..])?);
        wire = patch.wire_node(format!("{}.scaled", node.name), node.op.clone(), &wire)?;
    }
    patch.shunt_outside(model, node.id.into(), wire[0])?;
    Ok(Some(patch))
}

/// Search pattern => GEMM(A, W), where A or W is X * SCALE [-> axis ops], SCALE a constant of one
/// element. Rewrites to a GEMM of X with the scale as its alpha.
pub fn fuse_gemm_input_scale(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    _op: &CudaGgmlGemm,
) -> TractResult<Option<TypedModelPatch>> {
    for slot in 0..2 {
        let mut axis_ops = tvec!();
        let mut prev = model.node(node.inputs[slot].node);
        while prev.op_is::<GpuAxisOp>() {
            axis_ops.push(prev);
            prev = model.node(prev.inputs[0].node);
        }
        // Read by another operator too, the scaled tensor has to be computed anyway.
        let only_read_here = |n: &TypedNode| {
            n.outputs[0].successors.len() == 1 && !model.outputs.contains(&n.id.into())
        };
        if !axis_ops.iter().chain([&prev]).all(|n| only_read_here(n)) {
            continue;
        }
        let Some((scale, x)) = scaled_outlet(model, prev)? else { continue };
        let Some(scaled) = scaled_gemm(model, node, scale)? else { continue };
        let mut patch = TypedModelPatch::default();
        let mut wire = tvec!(patch.tap_model(model, x)?);
        for node in axis_ops.into_iter().rev() {
            wire = patch.wire_node(format!("{}.unscaled", node.name), node.op.clone(), &wire)?;
        }
        let mut inputs = patch.taps(model, &node.inputs)?;
        inputs[slot] = wire[0];
        let output = patch.wire_node(node_name, scaled, &inputs)?[0];
        patch.shunt_outside(model, node.id.into(), output)?;
        return Ok(Some(patch));
    }
    Ok(None)
}
