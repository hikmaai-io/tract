use crate::ops::broadcast::GpuMultiBroadcastTo;
use tract_core::broadcast::multi_broadcast;
use tract_core::internal::*;
use tract_core::ops::array::MultiBroadcastTo;
use tract_core::ops::binary::TypedBinOp;

const MAX_RANK: usize = 5;

/// Lets an elementwise `op` read its inputs before the broadcasts that copy them, and broadcasts
/// its result instead if need be. `O` must be elementwise, and broadcast its inputs itself.
///
/// An integer division stays behind its broadcast, which may leave it nothing to divide, and so does
/// an operator of more than `MAX_RANK` axes, as devices may merge the axes of equal shapes only.
///
/// Runs on the core operators. Once every reader of a broadcast has moved, it is left unused.
pub fn compute_before_broadcast<O: TypedOp>(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    name: &str,
    _op: &O,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if!(node.outputs.len() == 1);
    let output = model.outlet_fact(node.id.into())?;
    let divides = |op: &TypedBinOp| matches!(op.0.name(), "Div" | "DivF" | "Rem");
    rule_if!(!(output.datum_type.is_integer() && node.op_as().is_some_and(divides)));
    let output = &output.shape;
    rule_if!(output.rank() <= MAX_RANK);
    let mut patch = TypedModelPatch::default();
    let mut inputs = tvec!();
    let mut shapes = tvec!();
    let mut moved = false;
    for input in &node.inputs {
        let before = before_broadcast(model, *input, |n| n.op_is::<MultiBroadcastTo>())?;
        shapes.push(model.outlet_fact(before)?.shape.to_tvec());
        inputs.push(patch.tap_model(model, before)?);
        moved |= before != *input;
    }
    rule_if!(moved && shapes.iter().all(|s| s.len() == output.rank()));
    let is_narrower = multi_broadcast(&shapes)?[..] != output[..];
    let small = if is_narrower { format!("{name}.before_broadcast") } else { name.to_string() };
    let mut wire = patch.wire_node(small, node.op.clone(), &inputs)?;
    if is_narrower {
        wire = patch.wire_node(name, MultiBroadcastTo::new(output.clone()), &wire)?;
    }
    patch.shunt_outside(model, node.id.into(), wire[0])?;
    Ok(Some(patch))
}

/// Lets an attention, whose last input is a mask it can broadcast, read this mask before the
/// broadcast that copies it over the queries or the heads. `O` must take any axis of the mask but
/// the last one as a unit axis.
pub fn read_mask_before_broadcast<O: TypedOp>(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _name: &str,
    _op: &O,
) -> TractResult<Option<TypedModelPatch>> {
    let mask = *node.inputs.last().context("An attention without inputs")?;
    let before = before_broadcast(model, mask, |n| n.op_is::<GpuMultiBroadcastTo>())?;
    rule_if!(before != mask);
    let last = |outlet| Ok::<_, TractError>(model.outlet_fact(outlet)?.shape.last().cloned());
    rule_if!(last(before)? == last(mask)?);
    let mut inputs = node.inputs.clone();
    *inputs.last_mut().unwrap() = before;
    TypedModelPatch::replace_single_op(model, node, &inputs, node.op.clone()).map(Some)
}

/// What the broadcast behind `outlet` copies, if it keeps the rank, else `outlet`.
fn before_broadcast(
    model: &TypedModel,
    outlet: OutletId,
    is_broadcast: impl Fn(&TypedNode) -> bool,
) -> TractResult<OutletId> {
    let node = model.node(outlet.node);
    if !is_broadcast(node) {
        return Ok(outlet);
    }
    let same_rank = model.outlet_fact(node.inputs[0])?.rank() == model.outlet_fact(outlet)?.rank();
    Ok(if same_rank { node.inputs[0] } else { outlet })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tract_core::ops::math::{add, div, divf, rem};

    /// Whether `op` runs on `before`, given two broadcasts of it to `after`.
    fn runs_before(op: TypedBinOp, before: ShapeFact, after: ShapeFact) -> TractResult<bool> {
        let mut model = TypedModel::default();
        let mut inputs = tvec!();
        for name in ["a", "b"] {
            let source = model.add_source(name, i64::fact(before.clone()))?;
            let copies = MultiBroadcastTo::new(after.clone());
            inputs.push(model.wire_node(format!("{name}.copies"), copies, &[source])?[0]);
        }
        let output = model.wire_node("op", op, &inputs)?;
        model.select_output_outlets(&output)?;
        Rewriter::default()
            .with_rule_for("combine", compute_before_broadcast::<TypedBinOp>)
            .rewrite(&(), &mut model)?;
        ensure!(model.output_fact(0)?.shape == after, "Expected {after:?}: {model}");
        let op = model.nodes().iter().find(|n| n.op_is::<TypedBinOp>()).context("No op")?;
        Ok(op.outputs[0].fact.shape == before)
    }

    #[test]
    fn operators_run_before_their_broadcasts() -> TractResult<()> {
        let symbols = SymbolScope::default();
        let s = symbols.sym("S");
        assert!(runs_before(add(), dims!(2, 1, 3).into(), dims!(2, 4, 3).into())?);
        assert!(runs_before(add(), dims!(1).into(), dims!(s).into())?);
        for divide in [div(), divf(), rem()] {
            assert!(!runs_before(divide, dims!(1).into(), dims!(s).into())?);
        }
        assert!(!runs_before(
            add(),
            dims!(2, 1, 2, 1, 2, 1).into(),
            dims!(2, 2, 2, 2, 2, 2).into()
        )?);
        Ok(())
    }
}
