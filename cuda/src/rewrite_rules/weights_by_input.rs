use tract_core::internal::*;
use tract_core::ops::konst::Const;
use tract_gpu::device::get_context;
use tract_gpu::rule_ensure;
use tract_gpu::tensor::DeviceTensor;
use tract_gpu::tensor::DeviceTensorExt;

use super::flash_attention::computed_const;
use crate::ops::CudaGgmlGemm;

/// Search pattern => GEMM(A, W, BIAS), W constant plain weights, `[.., n, k]` without a batch, only
/// read here and not square. Rewrites to the same GEMM with W as `[.., k, n]`, the layout for
/// which cuBLASLt has the faster kernels.
///
/// Runs after `pack_qkv` and `pack_kv`, which stack weights along `n`, and before the axis-op fusions
/// wrap the GEMM.
pub fn weights_by_input(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _node_name: &str,
    op: &CudaGgmlGemm,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if!(!op.weights_by_input);
    rule_if!(node.inputs.len() == 3);
    rule_if_some!(by_output = plain_weights(model, node)?);
    let nk = &by_output.shape()[by_output.rank() - 2..];
    rule_ensure!(nk[0] != nk[1]);

    let mut patch = TypedModelPatch::default();
    let mut inputs = patch.taps(model, &node.inputs)?;
    inputs[1] = wire_by_input(model, &mut patch, node, by_output)?;
    let op = CudaGgmlGemm { weights_by_input: true, ..op.clone() };
    let wire = patch.wire_node(&node.name, op, &inputs)?;
    patch.shunt_outside(model, node.id.into(), wire[0])?;
    Ok(Some(patch))
}

/// The weights of `gemm`, if constant, plain, without a batch and read by nothing else.
pub(super) fn plain_weights<'a>(
    model: &'a TypedModel,
    gemm: &TypedNode,
) -> TractResult<Option<&'a DeviceTensor>> {
    rule_if!(model.outlet_successors(gemm.inputs[1]).len() == 1);
    rule_if!(!model.outputs.contains(&gemm.inputs[1]));
    rule_if_some!(konst = model.node(gemm.inputs[1].node).op_as::<Const>());
    rule_if_some!(weights = konst.val().as_device_tensor());
    rule_ensure!(!weights.is_exotic() && weights.rank() >= 2);
    rule_ensure!(weights.shape()[..weights.rank() - 2].iter().all(|d| *d == 1));
    Ok(Some(weights))
}

/// The `weights` of `gemm`, `[.., n, k]`, as a constant `[.., k, n]`.
pub(super) fn wire_by_input(
    model: &TypedModel,
    patch: &mut TypedModelPatch,
    gemm: &TypedNode,
    weights: &DeviceTensor,
) -> TractResult<OutletId> {
    let name = format!("{}.by_input", model.node(gemm.inputs[1].node).name);
    Ok(patch.wire_node(name, computed_const(swap_last_axes(weights)?)?, &[])?[0])
}

fn swap_last_axes(tensor: &DeviceTensor) -> TractResult<DeviceTensor> {
    let rank = tensor.rank();
    let mut shape: TVec<usize> = tensor.shape().into();
    let mut strides: TVec<isize> = tensor.strides().into();
    shape.swap(rank - 2, rank - 1);
    strides.swap(rank - 2, rank - 1);
    let swapped = DeviceTensor::uninitialized_dt(tensor.datum_type(), &shape)?;
    get_context()?.copy_nd(tensor, 0, &strides, &swapped, 0, &shape, swapped.strides())?;
    Ok(swapped)
}
