use tract_core::internal::*;
use tract_core::ops::konst::Const;
use tract_core::ops::math::Add;
use tract_core::ops::nn::SoftmaxKind;
use tract_gpu::fact::DeviceTypedFactExt;
use tract_gpu::ops::binary::GpuBinOp;
use tract_gpu::ops::change_axes::GpuAxisOp;
use tract_gpu::ops::iff::GpuIff;
use tract_gpu::ops::softmax::GpuSoftmax;
use tract_gpu::ops::sum_softmax::{GpuSumSoftmax, MAX_ADDENDS, MAX_RANK, SumMask};
use tract_gpu::rule_ensure;
use tract_gpu::tensor::DeviceTensorExt;

use crate::kernels::nn::{cuda_sum_softmax_dispatch, is_sum_softmax_supported_dt};

/// The value of a constant of one element.
pub(super) fn fill_value(model: &TypedModel, outlet: OutletId) -> TractResult<Option<Arc<Tensor>>> {
    rule_if_some!(konst = model.node(outlet.node).op_as::<Const>());
    rule_ensure!(konst.val().len() == 1);
    Ok(Some(match konst.val().as_device_tensor() {
        Some(value) => value.to_host()?,
        None => konst.val().clone(),
    }))
}

/// The node behind `outlet`, if nothing else reads it.
pub(super) fn only_read_here(
    model: &TypedModel,
    outlet: OutletId,
) -> TractResult<Option<&TypedNode>> {
    let node = model.node(outlet.node);
    let single = node.outputs.len() == 1 && node.outputs[0].successors.len() == 1;
    Ok(Some(node).filter(|_| single && !model.outputs.contains(&outlet)))
}

/// Search pattern => SOFTMAX(IFF(MASK, SUM, FILL)), over the last axis, where SUM adds up to
/// `MAX_ADDENDS` tensors one after the other, and either the IFF or the sum can be missing. Axes
/// of one element can come and go between the operators. Rewrites to a single operator.
pub fn fuse_sum_softmax(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    op: &GpuSoftmax,
) -> TractResult<Option<TypedModelPatch>> {
    let fact = model.outlet_fact(node.inputs[0])?;
    rule_if_some!(fact = fact.as_device_fact());
    let (dt, rank) = (fact.datum_type, fact.rank());
    rule_ensure!(is_sum_softmax_supported_dt(dt) && (1..=MAX_RANK).contains(&rank));
    rule_ensure!(op.kind == SoftmaxKind::Softmax && op.axes.as_slice() == [rank - 1]);

    let mut scores = node.inputs[0];
    let mut mask = None;
    if let Some(iff) = only_read_here(model, scores)?.filter(|n| n.op_is::<GpuIff>()) {
        for keep in [true, false] {
            let (kept, filled) = if keep { (1, 2) } else { (2, 1) };
            if model.outlet_fact(iff.inputs[kept])?.shape == model.outlet_fact(scores)?.shape
                && let Some(fill) = fill_value(model, iff.inputs[filled])?
            {
                mask = Some((iff.inputs[0], SumMask { keep, fill }));
                scores = iff.inputs[kept];
                break;
            }
        }
    }

    let mut axis_ops = tvec!();
    while let Some((prev, axis_op)) = only_read_here(model, scores)?
        .and_then(|n| n.op_as::<GpuAxisOp>().map(|op| (n, op)))
        .filter(|(_, op)| matches!(op.inner, AxisOp::Add(_) | AxisOp::Rm(_)))
    {
        axis_ops.push(axis_op.clone());
        scores = prev.inputs[0];
    }

    // The sum is taken in the order it has: ((a + b) + c) and not (a + (b + c)).
    let mut last_addends = tvec!();
    let mut first = scores;
    while last_addends.len() + 1 < MAX_ADDENDS
        && let Some(sum) = addition(model, first, dt)?
    {
        let inner = if addition(model, sum.inputs[0], dt)?.is_some() { 0 } else { 1 };
        last_addends.push(sum.inputs[1 - inner]);
        first = sum.inputs[inner];
    }
    rule_ensure!(mask.is_some() || !last_addends.is_empty());

    let mut patch = TypedModelPatch::default();
    let mut inputs = tvec!();
    for (slot, addend) in std::iter::once(first).chain(last_addends.into_iter().rev()).enumerate() {
        let mut wire = tvec!(patch.tap_model(model, addend)?);
        for (ix, axis_op) in axis_ops.iter().rev().enumerate() {
            wire =
                patch.wire_node(format!("{node_name}.axis_{slot}_{ix}"), axis_op.clone(), &wire)?;
        }
        inputs.push(wire[0]);
    }
    let mask = match mask {
        Some((outlet, mask)) => {
            inputs.push(patch.tap_model(model, outlet)?);
            Some(mask)
        }
        None => None,
    };
    let output = patch.wire_node(
        node_name,
        GpuSumSoftmax::new(mask, "Cuda", cuda_sum_softmax_dispatch),
        &inputs,
    )?;
    patch.shunt_outside(model, node.id.into(), output[0])?;
    Ok(Some(patch))
}

/// The sum of two tensors of type `dt` and of the shape it has at `outlet`, if only read there.
pub(super) fn addition(
    model: &TypedModel,
    outlet: OutletId,
    dt: DatumType,
) -> TractResult<Option<&TypedNode>> {
    rule_if_some!(node = only_read_here(model, outlet)?);
    rule_if_some!(op = node.op_as::<GpuBinOp>());
    rule_ensure!(op.mini_op.is::<Add>());
    for input in &node.inputs {
        rule_if_some!(fact = model.outlet_fact(*input)?.as_device_fact());
        rule_ensure!(fact.datum_type == dt && fact.is_plain());
    }
    Ok(Some(node))
}
