use tract_core::internal::*;
use tract_core::ops::konst::Const;
use tract_gpu::device::get_context;
use tract_gpu::fact::DeviceFact;
use tract_gpu::ops::change_axes::GpuAxisOp;
use tract_gpu::rule_ensure;
use tract_gpu::tensor::{DeviceTensor, DeviceTensorExt};

use crate::ops::{CudaFlashAttention, CudaGgmlGemm};

/// One of Q, K and V as a flash attention gets it: a GEMM and the axis ops that follow.
struct Projection<'a> {
    gemm: &'a TypedNode,
    axis_ops: TVec<GpuAxisOp>,
}

/// The GEMM with constant weights, and a constant bias if any, that `outlet` comes from, through
/// axis ops each read once.
fn projection(model: &TypedModel, outlet: OutletId) -> TractResult<Option<Projection<'_>>> {
    let mut axis_ops = tvec!();
    let mut wire = outlet;
    let gemm = loop {
        rule_if!(model.outlet_successors(wire).len() == 1 && !model.outputs.contains(&wire));
        let node = model.node(wire.node);
        let Some(axis_op) = node.op_as::<GpuAxisOp>() else { break node };
        axis_ops.push(axis_op.clone());
        wire = node.inputs[0];
    };
    rule_if!(gemm.op_is::<CudaGgmlGemm>());
    rule_if!(gemm.inputs[1..].iter().all(|i| model.node(i.node).op_is::<Const>()));
    axis_ops.reverse();
    Ok(Some(Projection { gemm, axis_ops }))
}

/// Where a GEMM reads its activations, before the axis ops on the way.
fn activations(model: &TypedModel, gemm: &TypedNode) -> (OutletId, TVec<GpuAxisOp>) {
    let mut axis_ops = tvec!();
    let mut wire = gemm.inputs[0];
    while let Some(axis_op) = model.node(wire.node).op_as::<GpuAxisOp>() {
        axis_ops.push(axis_op.clone());
        wire = model.node(wire.node).inputs[0];
    }
    (wire, axis_ops)
}

/// `axis_ops`, which take a GEMM output of rank `rank` and split its last axis of `n` into heads
/// on axis 1 and head dim on axis 3, rewritten to take an output of `3 * n` and give three times
/// the heads.
fn triple_heads(
    axis_ops: &[GpuAxisOp],
    rank: usize,
    n: usize,
) -> TractResult<Option<TVec<GpuAxisOp>>> {
    let mut tripled = tvec!();
    let mut features = rank - 1;
    let mut split = None;
    for axis_op in axis_ops {
        if let (None, AxisOp::Reshape(at, from, to)) = (split, &axis_op.inner)
            && *at == features
        {
            rule_if!(from.len() == 1 && to.len() == 2);
            rule_if!(from[0] == n.to_dim());
            let heads = tvec!(to[0].clone() * 3, to[1].clone());
            let reshape = AxisOp::Reshape(*at, tvec!(n.to_dim() * 3), heads);
            tripled.push(GpuAxisOp::new(reshape));
            split = Some((*at, at + 1));
            continue;
        }
        split = match split {
            Some((heads, dim)) => {
                rule_if_some!(heads = axis_op.inner.transform_axis(heads));
                rule_if_some!(dim = axis_op.inner.transform_axis(dim));
                Some((heads, dim))
            }
            None => {
                rule_if_some!(moved = axis_op.inner.transform_axis(features));
                features = moved;
                None
            }
        };
        tripled.push(axis_op.clone());
    }
    Ok(Some(tripled).filter(|_| split == Some((1, 3))))
}

/// Constants of the same shape, one after the other along `axis`.
pub(super) fn stack(tensors: &[&DeviceTensor], axis: usize) -> TractResult<Const> {
    let len = tensors[0].shape()[axis];
    let mut shape: TVec<usize> = tensors[0].shape().into();
    shape[axis] = tensors.len() * len;
    let stacked = DeviceTensor::uninitialized_dt(tensors[0].datum_type(), &shape)?;
    let context = get_context()?;
    for (ix, tensor) in tensors.iter().enumerate() {
        context.assign_slice(&stacked, ix * len..(ix + 1) * len, tensor, 0..len, axis)?;
    }
    // The stream of another thread may be the first to read them.
    context.synchronize()?;
    let fact = DeviceFact::from_host(stacked.datum_type().fact(&shape))?;
    Const::new_with_exotic_fact(stacked.into_tensor().into_arc_tensor(), Box::new(fact))
}

/// Search pattern => FLASH_ATTENTION(Q, K, V [, MASK]) where Q, K and V are three GEMMs of the
/// same activations, scale and shape with constant weights and bias, each split into heads by
/// the same axis ops. Rewrites to one GEMM, its weights and bias stacked, and the `packed` form
/// of the attention.
///
/// Runs after `fuse_gemm_bias` and before the axis-op fusions wrap the GEMMs.
pub fn pack_qkv(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _node_name: &str,
    op: &CudaFlashAttention,
) -> TractResult<Option<TypedModelPatch>> {
    rule_ensure!(!op.packed);
    rule_if_some!(q = projection(model, node.inputs[0])?);
    rule_if_some!(k = projection(model, node.inputs[1])?);
    rule_if_some!(v = projection(model, node.inputs[2])?);
    let from = activations(model, q.gemm);
    for other in [&k, &v] {
        rule_ensure!(other.gemm.op == q.gemm.op && other.axis_ops == q.axis_ops);
        rule_ensure!(other.gemm.inputs.len() == q.gemm.inputs.len());
        rule_ensure!(activations(model, other.gemm) == from);
    }

    let mut stacked = tvec!();
    for slot in 1..q.gemm.inputs.len() {
        let mut tensors = tvec!();
        for gemm in [q.gemm, k.gemm, v.gemm] {
            rule_if_some!(konst = model.node(gemm.inputs[slot].node).op_as::<Const>());
            rule_if_some!(tensor = konst.val().as_device_tensor());
            rule_ensure!(!tensor.is_exotic());
            tensors.push(tensor);
        }
        let (shape, dt) = (tensors[0].shape(), tensors[0].datum_type());
        rule_ensure!(tensors.iter().all(|t| t.shape() == shape && t.datum_type() == dt));
        // Weights are `[.., n, k]`, a bias has `n` elements.
        let axis = if slot == 1 { shape.len() - 2 } else { shape.len() - 1 };
        rule_ensure!(shape[..axis].iter().all(|d| *d == 1));
        stacked.push((tensors, axis));
    }
    let n = stacked[0].0[0].shape()[stacked[0].1];
    rule_ensure!(stacked.iter().all(|(tensors, axis)| tensors[0].shape()[*axis] == n));
    let rank = model.outlet_fact(q.gemm.id.into())?.rank();
    rule_if_some!(axis_ops = triple_heads(&q.axis_ops, rank, n)?);

    let mut patch = TypedModelPatch::default();
    let mut inputs = tvec!(patch.tap_model(model, q.gemm.inputs[0])?);
    for (slot, (tensors, axis)) in stacked.iter().enumerate() {
        let name = format!("{}.packed.{slot}", q.gemm.name);
        inputs.push(patch.wire_node(name, stack(tensors, *axis)?, &[])?[0]);
    }
    let mut wire =
        patch.wire_node(format!("{}.packed", q.gemm.name), q.gemm.op.clone(), &inputs)?;
    for (ix, axis_op) in axis_ops.into_iter().enumerate() {
        wire = patch.wire_node(format!("{}.packed.axis_{ix}", q.gemm.name), axis_op, &wire)?;
    }
    wire.extend(patch.taps(model, &node.inputs[3..])?);
    let packed = CudaFlashAttention { packed: true, ..op.clone() };
    let output = patch.wire_node(&node.name, packed, &wire)?;
    patch.shunt_outside(model, node.id.into(), output[0])?;
    Ok(Some(patch))
}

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
