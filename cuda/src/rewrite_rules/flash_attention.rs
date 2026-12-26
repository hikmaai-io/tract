use tract_core::internal::*;
use tract_gpu::ops::change_axes::GpuAxisOp;
use tract_gpu::rule_ensure;

use crate::ops::CudaFlashAttention;

/// Search pattern => MOVE(FLASH_ATTENTION(..)) bringing the heads inside the sequence axis.
/// Rewrites to the `heads_inside` form of the attention.
pub fn write_heads_inside(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _node_name: &str,
    op: &CudaFlashAttention,
) -> TractResult<Option<TypedModelPatch>> {
    rule_ensure!(!op.heads_inside);
    rule_ensure!(!model.outputs.contains(&node.id.into()));
    rule_if_some!(succ = model.single_succ(node.id)?);
    rule_if_some!(axis_op = succ.op_as::<GpuAxisOp>());
    rule_ensure!(matches!(axis_op.inner, AxisOp::Move(1, 2) | AxisOp::Move(2, 1)));
    let attention = CudaFlashAttention { heads_inside: true, ..op.clone() };
    TypedModelPatch::fuse_with_next(model, node, attention).map(Some)
}
