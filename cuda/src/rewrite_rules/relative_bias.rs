use tract_core::internal::*;
use tract_core::ops::array::{Slice, Toeplitz};
use tract_core::ops::konst::Const;
use tract_gpu::fact::DeviceTypedFactExt;
use tract_gpu::ops::change_axes::GpuAxisOp;
use tract_gpu::ops::gather_elements::GpuGatherElements;
use tract_gpu::ops::iff::GpuIff;
use tract_gpu::ops::slice::GpuSlice;
use tract_gpu::ops::tile::GpuTile;
use tract_gpu::ops::toeplitz::GpuToeplitz;
use tract_gpu::rule_ensure;
use tract_gpu::sync::DeviceSync;
use tract_gpu::tensor::{DeviceTensor, DeviceTensorExt};

use super::flash_attention::stack;
use super::fuse_sum_softmax::{addition, fill_value, only_read_here};
use crate::ops::{CudaGgmlGemm, CudaRelativeBias};
use crate::transform::convert_const;

/// `GATHER_ELEMENTS(GEMM(activs, table), indices)` over the last axis: the scores of `activs`,
/// `[B, H, S, D]`, against the rows of a constant `[H, N, D]` table, picked by position.
struct RelativeScores<'a> {
    activs: OutletId,
    table: &'a DeviceTensor,
    indices: OutletId,
    scale: f32,
    /// Strides of the scores once they have the shape of the biases, and where these start.
    strides: TVec<TDim>,
    offset: TDim,
}

/// An operator that picks or relabels elements a strided view can reach.
#[derive(Clone, Copy)]
enum ViewOp<'a> {
    Axis(&'a AxisOp),
    Slice(&'a Slice),
}

/// The wire before the axis ops and slices that lead to `outlet`, and these ops. Each is read once.
fn before_view_ops(
    model: &TypedModel,
    mut outlet: OutletId,
) -> TractResult<(OutletId, TVec<ViewOp<'_>>)> {
    let mut ops = tvec!();
    while let Some(node) = only_read_here(model, outlet)? {
        if let Some(axis_op) = node.op_as::<GpuAxisOp>() {
            ops.insert(0, ViewOp::Axis(&axis_op.inner));
        } else if let Some(slice) = node.op_as::<GpuSlice>() {
            ops.insert(0, ViewOp::Slice(&slice.inner));
        } else {
            break;
        }
        outlet = node.inputs[0];
    }
    Ok((outlet, ops))
}

fn is_reshape(op: &AxisOp) -> bool {
    !matches!(op, AxisOp::Move(..))
}

/// Shape, strides and offset, in elements, a contiguous tensor of shape `shape` has after `ops`, or
/// `None` if a copy is needed.
fn laid_out(shape: &[TDim], ops: &[ViewOp]) -> Option<(TVec<TDim>, TVec<TDim>, TDim)> {
    fn contiguous(shape: &[TDim], step: &TDim) -> TVec<TDim> {
        (1..=shape.len()).map(|ax| step.clone() * shape[ax..].iter().product::<TDim>()).collect()
    }
    let mut shape: TVec<TDim> = shape.into();
    let mut strides = contiguous(&shape, &1.to_dim());
    let mut offset = 0.to_dim();
    for op in ops {
        let op = match op {
            ViewOp::Slice(slice) => {
                shape[slice.axis] = slice.end.clone() - &slice.start;
                offset += slice.start.clone() * &strides[slice.axis];
                continue;
            }
            ViewOp::Axis(op) => op,
        };
        match op {
            AxisOp::Add(axis) => {
                shape.insert(*axis, 1.to_dim());
                strides.insert(*axis, 0.to_dim());
            }
            AxisOp::Rm(axis) => {
                shape.remove(*axis);
                strides.remove(*axis);
            }
            AxisOp::Move(from, to) => {
                let (dim, stride) = (shape.remove(*from), strides.remove(*from));
                shape.insert(*to, dim);
                strides.insert(*to, stride);
            }
            AxisOp::Reshape(at, from, to) => {
                let range = *at..at + from.len();
                // The stride of a unit axis is meaningless.
                let (dims, steps): (TVec<TDim>, TVec<TDim>) = from
                    .iter()
                    .zip(&strides[range.clone()])
                    .filter(|(dim, _)| !dim.is_one())
                    .map(|(dim, step)| (dim.clone(), step.clone()))
                    .unzip();
                let step = steps.last().cloned().unwrap_or(1.to_dim());
                if steps != contiguous(&dims, &step) {
                    return None;
                }
                shape = [&shape[..*at], to, &shape[range.end..]].concat().into();
                strides = [&strides[..*at], &contiguous(to, &step), &strides[range.end..]]
                    .concat()
                    .into();
            }
        }
    }
    Some((shape, strides, offset))
}

/// Taps the values by distance, on the device then on the host, of the `[len, len]` indices at
/// `outlet`, which any leading unit axis may precede: a `TOEPLITZ(SYNC(values))`, or a constant.
fn tap_by_distance(
    model: &TypedModel,
    patch: &mut TypedModelPatch,
    name: &str,
    mut outlet: OutletId,
    len: &TDim,
) -> TractResult<Option<[OutletId; 2]>> {
    let axis_op = |outlet: OutletId| model.node(outlet.node).op_as::<GpuAxisOp>();
    while axis_op(outlet).is_some_and(|op| op.inner == AxisOp::Add(0)) {
        outlet = model.node(outlet.node).inputs[0];
    }
    let node = model.node(outlet.node);
    if let Some(konst) = node.op_as::<Const>() {
        rule_if_some!(indices = konst.val().as_device_tensor());
        rule_ensure!(indices.datum_type() == i64::datum_type());
        let indices = indices.to_host()?;
        rule_if_some!(values = values_by_distance(&indices, len.to_usize()?)?);
        let on_host = Const::new(values.into_arc_tensor())?;
        let on_device = patch.wire_node(name, convert_const(&on_host)?, &[])?[0];
        let on_host = patch.wire_node(format!("{name}.on_host"), on_host, &[])?[0];
        return Ok(Some([on_device, on_host]));
    }
    rule_ensure!(node.op_is::<GpuToeplitz>());
    let sync = model.node(node.inputs[0].node);
    rule_ensure!(sync.op_is::<DeviceSync>());
    let on_host = model.outlet_fact(sync.inputs[0])?;
    rule_ensure!(on_host.is_plain() && on_host.datum_type == i64::datum_type());
    Ok(Some([patch.tap_model(model, node.inputs[0])?, patch.tap_model(model, sync.inputs[0])?]))
}

/// The input that makes a [`Toeplitz`] of `matrix`, `[.., len, len]`, if any.
fn values_by_distance(matrix: &Tensor, len: usize) -> TractResult<Option<Tensor>> {
    rule_ensure!(len > 0 && matrix.len() == len * len);
    let matrix = matrix.clone().into_shape(&[len, len])?;
    let value = |i: usize, j: usize| matrix.slice(0, i, i + 1)?.slice(1, j, j + 1);
    let values = std::iter::once(value(0, 0))
        .chain((0..len).rev().map(|j| value(0, j)))
        .chain((1..len).map(|i| value(i, 0)))
        .collect::<TractResult<TVec<_>>>()?;
    let values = Tensor::stack_tensors(1, &values)?.into_shape(&[2 * len])?;
    let spread = Toeplitz.eval(&EvalContext::out_of_plan(), tvec!(values.clone().into_tvalue()))?;
    rule_ensure!(*spread[0] == matrix);
    Ok(Some(values))
}

/// Matches the `RelativeScores` that `outlet` reads, and that end up with the shape `biases`,
/// `[B, H, R, S]`.
fn relative_scores<'a>(
    model: &'a TypedModel,
    outlet: OutletId,
    to_biases: &[ViewOp],
    biases: &[TDim],
) -> TractResult<Option<RelativeScores<'a>>> {
    let shape = |outlet: OutletId| Ok::<_, TractError>(&model.outlet_fact(outlet)?.shape);
    let (outlet, mut view_ops) = before_view_ops(model, outlet)?;
    rule_if_some!(gather = only_read_here(model, outlet)?);
    rule_if_some!(op = gather.op_as::<GpuGatherElements>());
    rule_ensure!(op.out_axis_ops.is_empty());
    view_ops.extend_from_slice(to_biases);
    rule_if_some!((laid_shape, strides, offset) = laid_out(shape(gather.id.into())?, &view_ops));
    rule_ensure!(laid_shape[..] == *biases);

    let len = &biases[3];
    let indices = gather.inputs[1];
    let index_shape = shape(indices)?;
    let rank = index_shape.rank();
    rule_ensure!(rank >= 2 && op.axis == rank - 1);
    rule_ensure!(index_shape[..rank - 2].iter().all(|d| d.is_one()));
    rule_ensure!(&index_shape[rank - 2] == len && &index_shape[rank - 1] == len);

    let (scores, view_ops) = before_view_ops(model, gather.inputs[0])?;
    rule_ensure!(view_ops.iter().all(|op| matches!(op, ViewOp::Axis(op) if is_reshape(op))));
    rule_if_some!(gemm = only_read_here(model, scores)?);
    rule_if_some!(product = gemm.op_as::<CudaGgmlGemm>());
    rule_ensure!(gemm.inputs.len() == 2);
    let activs = gemm.inputs[0];
    let activ_shape = shape(activs)?;
    rule_ensure!(model.outlet_fact(activs)?.as_device_fact().is_some());
    rule_ensure!(activ_shape.rank() == 4 && activ_shape[..2] == biases[..2]);
    rule_ensure!(&activ_shape[2] == len);
    let weight_shape = shape(gemm.inputs[1])?;
    rule_ensure!(weight_shape.rank() == 4 && weight_shape[..2] == biases[..2]);

    let mut table = gemm.inputs[1];
    while let Some(axis_op) = model.node(table.node).op_as::<GpuAxisOp>() {
        rule_ensure!(is_reshape(&axis_op.inner));
        table = model.node(table.node).inputs[0];
    }
    if let Some(tile) = model.node(table.node).op_as::<GpuTile>() {
        rule_if_some!((by_batch, others) = tile.multipliers.split_first());
        rule_ensure!(by_batch == &biases[0] && others.iter().all(|m| m.is_one()));
        table = model.node(table.node).inputs[0];
    } else {
        rule_ensure!(biases[0].is_one());
    }
    rule_if_some!(konst = model.node(table.node).op_as::<Const>());
    rule_if_some!(table = konst.val().as_device_tensor());
    rule_ensure!(!table.is_exotic() && table.datum_type() == f16::datum_type());
    let per_head = [&biases[1], &weight_shape[2], &weight_shape[3]];
    rule_ensure!(table.rank() == 3);
    rule_ensure!(table.shape().iter().zip(per_head).all(|(t, d)| &t.to_dim() == d));
    Ok(Some(RelativeScores { activs, table, indices, scale: product.alpha(), strides, offset }))
}

/// Search pattern => IFF(MASK, FILL, ADD(A, MOVE(B))) where A and B are GATHER_ELEMENTS(GEMM(X,
/// table), indices), X being Q for A and K for B: the biases of an attention with relative
/// positions, as in DeBERTa, for all the queries or a slice of them. Rewrites to one operator.
///
/// Runs on the output of `index_by_distance`, `fuse_gemm_output_scale` and
/// `read_indices_before_broadcast`, before the axis-op fusions.
pub fn fuse_relative_bias(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    _op: &GpuIff,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if_some!(fact = model.outlet_fact(node.id.into())?.as_device_fact());
    rule_ensure!(fact.datum_type == f16::datum_type() && fact.rank() == 4);
    let shape = &fact.shape;
    rule_ensure!(shape[1].to_usize().is_ok());
    rule_ensure!(model.outlet_fact(node.inputs[0])?.shape.rank() == 4);
    rule_if_some!(fill = fill_value(model, node.inputs[1])?);

    let (sum, view_ops) = before_view_ops(model, node.inputs[2])?;
    rule_if_some!(sum = addition(model, sum, fact.datum_type)?);
    let mut sides = tvec!();
    for input in &sum.inputs {
        rule_if_some!(scores = relative_scores(model, *input, &view_ops, shape)?);
        sides.push(scores);
    }
    let len = shape[3].clone();
    // The stride of a single query is meaningless.
    let steps = |s: &RelativeScores, by_row: &TDim, by_key: &TDim| {
        (shape[2].is_one() || &s.strides[2] == by_row) && &s.strides[3] == by_key
    };
    let is_by_query = |s: &RelativeScores| steps(s, &len, &1.to_dim());
    let is_by_key = |s: &RelativeScores| steps(s, &1.to_dim(), &len);
    if !is_by_query(&sides[0]) {
        sides.swap(0, 1);
    }
    let (queries, keys) = (&sides[0], &sides[1]);
    rule_ensure!(is_by_query(queries) && is_by_key(keys));
    rule_ensure!(queries.strides[..2] == keys.strides[..2]);
    rule_ensure!(queries.strides[1] == len.clone() * &len);
    rule_ensure!(queries.offset == keys.offset.clone() * &len);
    rule_ensure!(queries.scale == keys.scale && queries.table.shape() == keys.table.shape());

    let mut patch = TypedModelPatch::default();
    let mut inputs = patch.taps(model, &[queries.activs, keys.activs])?;
    let tables = stack(&[queries.table, keys.table], 0)?;
    inputs.push(patch.wire_node(format!("{node_name}.tables"), tables, &[])?[0]);
    let mut tap = |name: &str, side: &RelativeScores| {
        let name = format!("{node_name}.{name}");
        tap_by_distance(model, &mut patch, &name, side.indices, &len)
    };
    rule_if_some!(to_keys = tap("to_keys", queries)?);
    rule_if_some!(to_queries = tap("to_queries", keys)?);
    let filled = patch.tap_model(model, node.inputs[0])?;
    inputs.extend([to_keys[0], to_queries[0], filled, to_keys[1], to_queries[1]]);
    let start = keys.offset.clone();
    let rows = Some((start.clone(), start + &shape[2])).filter(|_| shape[2] != len);
    let op = CudaRelativeBias::new(queries.scale, fill.cast_to_scalar::<f32>()?, false, rows);
    let output = patch.wire_node(node_name, op, &inputs)?;
    patch.shunt_outside(model, node.id.into(), output[0])?;
    Ok(Some(patch))
}
