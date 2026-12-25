use crate::ops::broadcast::GpuMultiBroadcastTo;
use crate::ops::gather_elements::GpuGatherElements;
use tract_core::internal::*;

/// Lets a `GatherElements` read its indices before the broadcast that copies them, for instance
/// over the heads of an attention: they are 64-bit, so the copies can outweigh the data.
pub fn read_indices_before_broadcast(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    name: &str,
    op: &GpuGatherElements,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if!(op.broadcast_indices.is_none() && op.out_axis_ops.is_empty());
    let copies = model.node(node.inputs[1].node);
    rule_if_some!(broadcast = copies.op_as::<GpuMultiBroadcastTo>());
    let rank = model.outlet_fact(copies.inputs[0])?.rank();
    rule_if!(rank == broadcast.shape.rank());
    let op = GpuGatherElements { broadcast_indices: Some(broadcast.shape.clone()), ..op.clone() };
    let mut patch = TypedModelPatch::default();
    let data = patch.tap_model(model, node.inputs[0])?;
    let indices = patch.tap_model(model, copies.inputs[0])?;
    let output = patch.wire_node(name, op, &[data, indices])?[0];
    patch.shunt_outside(model, node.id.into(), output)?;
    Ok(Some(patch))
}
