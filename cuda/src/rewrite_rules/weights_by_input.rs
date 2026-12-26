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
    let weights = model.node(node.inputs[1].node);
    rule_if!(model.outlet_successors(node.inputs[1]).len() == 1);
    rule_if!(!model.outputs.contains(&node.inputs[1]));
    rule_if_some!(konst = weights.op_as::<Const>());
    rule_if_some!(by_output = konst.val().as_device_tensor());
    rule_ensure!(!by_output.is_exotic());
    rule_if_some!((nk, batch) = by_output.shape().split_last_chunk::<2>().map(|(b, nk)| (nk, b)));
    rule_ensure!(nk[0] != nk[1] && batch.iter().all(|d| *d == 1));

    let mut patch = TypedModelPatch::default();
    let mut inputs = patch.taps(model, &node.inputs)?;
    let by_input = computed_const(swap_last_axes(by_output)?)?;
    inputs[1] = patch.wire_node(format!("{}.by_input", weights.name), by_input, &[])?[0];
    let op = CudaGgmlGemm { weights_by_input: true, ..op.clone() };
    let wire = patch.wire_node(&node.name, op, &inputs)?;
    patch.shunt_outside(model, node.id.into(), wire[0])?;
    Ok(Some(patch))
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
