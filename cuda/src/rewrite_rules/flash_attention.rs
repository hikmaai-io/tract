use tract_core::internal::*;
use tract_core::ops::konst::Const;
use tract_core::tract_data::itertools::Itertools;
use tract_gpu::device::get_context;
use tract_gpu::fact::DeviceFact;
use tract_gpu::ops::change_axes::GpuAxisOp;
use tract_gpu::rewrite_rules::broadcast::read_mask_before_broadcast;
use tract_gpu::rule_ensure;
use tract_gpu::tensor::{DeviceTensor, DeviceTensorExt};

use crate::ops::{CudaFlashAttention, CudaGgmlGemm, CudaRelativeBias, Packing};

/// Lets a flash attention read its mask, if any, before the broadcast over the queries or the heads.
pub fn read_mask(
    ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    name: &str,
    op: &CudaFlashAttention,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if!(node.inputs.len() > op.qkv_inputs());
    read_mask_before_broadcast(ctx, model, node, name, op)
}

/// One of Q, K and V as a flash attention gets it: a GEMM and the axis ops that follow.
struct Projection<'a> {
    gemm: &'a TypedNode,
    axis_ops: TVec<GpuAxisOp>,
}

/// Whether only `readers` read `outlet`, possibly through axis ops.
fn only_read_by(model: &TypedModel, outlet: OutletId, readers: &[usize]) -> bool {
    !model.outputs.contains(&outlet)
        && model.outlet_successors(outlet).iter().all(|inlet| {
            readers.contains(&inlet.node)
                || model.node(inlet.node).op_is::<GpuAxisOp>()
                    && only_read_by(model, inlet.node.into(), readers)
        })
}

/// The GEMM with constant weights, and a constant bias if any, that `outlet` comes from, through
/// axis ops, if only `readers` read it.
fn projection<'a>(
    model: &'a TypedModel,
    outlet: OutletId,
    readers: &[usize],
) -> TractResult<Option<Projection<'a>>> {
    let mut axis_ops = tvec!();
    let mut wire = outlet;
    let gemm = loop {
        let node = model.node(wire.node);
        let Some(axis_op) = node.op_as::<GpuAxisOp>() else { break node };
        axis_ops.push(axis_op.clone());
        wire = node.inputs[0];
    };
    rule_if!(gemm.op_is::<CudaGgmlGemm>());
    rule_if!(only_read_by(model, gemm.id.into(), readers));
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
/// on axis 1 and head dim on axis 3, rewritten to take an output of `times * n` and give `times`
/// the heads.
fn multiply_heads(
    axis_ops: &[GpuAxisOp],
    rank: usize,
    n: usize,
    times: usize,
) -> TractResult<Option<TVec<GpuAxisOp>>> {
    let mut multiplied = tvec!();
    let mut features = rank - 1;
    let mut split = None;
    for axis_op in axis_ops {
        if let (None, AxisOp::Reshape(at, from, to)) = (split, &axis_op.inner)
            && *at == features
        {
            rule_if!(from.len() == 1 && to.len() == 2);
            rule_if!(from[0] == n.to_dim());
            let heads = tvec!(to[0].clone() * times, to[1].clone());
            let reshape = AxisOp::Reshape(*at, tvec!(n.to_dim() * times), heads);
            multiplied.push(GpuAxisOp::new(reshape));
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
        multiplied.push(axis_op.clone());
    }
    rule_if!(split == Some((1, 3)));
    Ok(Some(multiplied))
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
    computed_const(stacked)
}

/// A constant of the content the card is computing.
pub(super) fn computed_const(tensor: DeviceTensor) -> TractResult<Const> {
    // The stream of another thread may be the first to read it.
    get_context()?.synchronize()?;
    let fact = DeviceFact::from_host(tensor.datum_type().fact(tensor.shape()))?;
    Const::new_with_exotic_fact(tensor.into_tensor().into_arc_tensor(), Box::new(fact))
}

/// Several GEMMs of the same activations, scale and shape with constant weights and bias, each
/// split into heads by the same axis ops, to be computed by one.
struct Stack<'a> {
    first: &'a TypedNode,
    /// The weights, then the biases if any, and the axis to stack them along.
    constants: TVec<(TVec<&'a DeviceTensor>, usize)>,
    axis_ops: TVec<GpuAxisOp>,
}

impl<'a> Stack<'a> {
    fn new(model: &'a TypedModel, parts: &[&Projection<'a>]) -> TractResult<Option<Stack<'a>>> {
        rule_ensure!(parts.iter().map(|p| p.gemm.id).all_unique());
        let (first, axis_ops) = (parts[0].gemm, &parts[0].axis_ops);
        rule_if_some!(product = first.op_as::<CudaGgmlGemm>());
        rule_ensure!(!product.weights_by_input);
        let from = activations(model, first);
        for other in &parts[1..] {
            rule_ensure!(other.gemm.op == first.op && other.axis_ops == *axis_ops);
            rule_ensure!(other.gemm.inputs.len() == first.inputs.len());
            rule_ensure!(activations(model, other.gemm) == from);
        }
        let mut constants = tvec!();
        for slot in 1..first.inputs.len() {
            let mut tensors = tvec!();
            for part in parts {
                rule_if_some!(konst = model.node(part.gemm.inputs[slot].node).op_as::<Const>());
                rule_if_some!(tensor = konst.val().as_device_tensor());
                rule_ensure!(!tensor.is_exotic());
                tensors.push(tensor);
            }
            let (shape, dt) = (tensors[0].shape(), tensors[0].datum_type());
            rule_ensure!(tensors.iter().all(|t| t.shape() == shape && t.datum_type() == dt));
            // Weights are `[.., n, k]`, a bias has `n` elements.
            let axis = if slot == 1 { shape.len() - 2 } else { shape.len() - 1 };
            rule_ensure!(shape[..axis].iter().all(|d| *d == 1));
            constants.push((tensors, axis));
        }
        let n = constants[0].0[0].shape()[constants[0].1];
        rule_ensure!(constants.iter().all(|(tensors, axis)| tensors[0].shape()[*axis] == n));
        let rank = model.outlet_fact(first.id.into())?.rank();
        rule_if_some!(axis_ops = multiply_heads(axis_ops, rank, n, parts.len())?);
        Ok(Some(Stack { first, constants, axis_ops }))
    }

    fn wire_gemm(&self, model: &TypedModel, patch: &mut TypedModelPatch) -> TractResult<OutletId> {
        let name = &self.first.name;
        let mut inputs = tvec!(patch.tap_model(model, self.first.inputs[0])?);
        for (slot, (tensors, axis)) in self.constants.iter().enumerate() {
            let name = format!("{name}.packed.{slot}");
            inputs.push(patch.wire_node(name, stack(tensors, *axis)?, &[])?[0]);
        }
        Ok(patch.wire_node(format!("{name}.packed"), self.first.op.clone(), &inputs)?[0])
    }

    /// The heads of `gemm` for one `reader`: a chain of axis ops of its own, to be fused into it.
    fn wire_heads(
        &self,
        patch: &mut TypedModelPatch,
        gemm: OutletId,
        reader: &str,
    ) -> TractResult<OutletId> {
        self.axis_ops.iter().enumerate().try_fold(gemm, |wire, (ix, axis_op)| {
            let name = format!("{reader}.packed.axis_{ix}");
            Ok(patch.wire_node(name, axis_op.clone(), &[wire])?[0])
        })
    }
}

/// Search pattern => FLASH_ATTENTION(Q, K, V [, MASK]) where Q, K and V are three GEMMs of the
/// same activations, scale and shape with constant weights and bias, each split into heads by
/// the same axis ops. Rewrites to one GEMM, its weights and bias stacked, and the attention over
/// its output. When the mask is the RELATIVE_BIAS(Q, K, ..) of the same Q and K, it reads
/// them from this GEMM too.
///
/// Runs after `fuse_gemm_bias` and before the axis-op fusions wrap the GEMMs.
pub fn pack_qkv(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _node_name: &str,
    op: &CudaFlashAttention,
) -> TractResult<Option<TypedModelPatch>> {
    rule_ensure!(op.packing == Packing::Apart);
    let bias = node.inputs.get(3).map(|mask| model.node(mask.node)).filter(|bias| {
        bias.op_as::<CudaRelativeBias>().is_some_and(|op| !op.packed)
            && only_read_by(model, bias.id.into(), &[node.id])
    });
    let readers: TVec<usize> = std::iter::once(node.id).chain(bias.map(|bias| bias.id)).collect();
    rule_if_some!(q = projection(model, node.inputs[0], &readers)?);
    rule_if_some!(k = projection(model, node.inputs[1], &readers)?);
    rule_if_some!(v = projection(model, node.inputs[2], &readers)?);
    if let Some(bias) = bias {
        for (slot, attended) in [&q, &k].into_iter().enumerate() {
            rule_if_some!(biased = projection(model, bias.inputs[slot], &readers)?);
            rule_ensure!(biased.gemm.id == attended.gemm.id);
            rule_ensure!(biased.axis_ops == attended.axis_ops);
        }
    }
    rule_if_some!(stack = Stack::new(model, &[&q, &k, &v])?);

    let mut patch = TypedModelPatch::default();
    let gemm = stack.wire_gemm(model, &mut patch)?;
    let mut wire = tvec!(stack.wire_heads(&mut patch, gemm, &node.name)?);
    if let Some(bias) = bias {
        let op = bias.op_as::<CudaRelativeBias>().unwrap();
        let mut inputs = tvec!(stack.wire_heads(&mut patch, gemm, &bias.name)?);
        inputs.extend(patch.taps(model, &bias.inputs[op.qk_inputs()..])?);
        let packed = CudaRelativeBias { packed: true, ..op.clone() };
        wire.extend(patch.wire_node(&bias.name, packed, &inputs)?);
    } else {
        wire.extend(patch.taps(model, &node.inputs[3..])?);
    }
    let packed = CudaFlashAttention { packing: Packing::All, ..op.clone() };
    let output = patch.wire_node(&node.name, packed, &wire)?;
    patch.shunt_outside(model, node.id.into(), output[0])?;
    Ok(Some(patch))
}

/// Search pattern => FLASH_ATTENTION(Q, K, V [, MASK]) where K and V alone are GEMMs `pack_qkv`
/// would take: Q asks from other activations, or from some of the rows. Rewrites to one GEMM for
/// the two, and the attention over Q and its output.
///
/// Runs after `pack_qkv`, under the same constraints.
pub fn pack_kv(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _node_name: &str,
    op: &CudaFlashAttention,
) -> TractResult<Option<TypedModelPatch>> {
    rule_ensure!(op.packing == Packing::Apart);
    rule_if_some!(k = projection(model, node.inputs[1], &[node.id])?);
    rule_if_some!(v = projection(model, node.inputs[2], &[node.id])?);
    rule_if_some!(stack = Stack::new(model, &[&k, &v])?);

    let mut patch = TypedModelPatch::default();
    let q = patch.tap_model(model, node.inputs[0])?;
    let gemm = stack.wire_gemm(model, &mut patch)?;
    let mut wire = tvec!(q, stack.wire_heads(&mut patch, gemm, &node.name)?);
    wire.extend(patch.taps(model, &node.inputs[3..])?);
    let packed = CudaFlashAttention { packing: Packing::KeysValues, ..op.clone() };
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
