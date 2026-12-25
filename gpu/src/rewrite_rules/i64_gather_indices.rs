use tract_core::internal::*;
use tract_core::ops::array::{GatherElements, MultiBroadcastTo, Slice, TypedConcat};
use tract_core::ops::binary::TypedBinOp;
use tract_core::ops::cast::Cast;
use tract_core::ops::element_wise::ElementWiseOp;
use tract_core::ops::konst::Const;
use tract_core::ops::math::Neg;

/// Computes the TDim indices of a `GatherElements` in i64, so they and the gather run on a
/// device, which holds no TDim. The ONNX loader makes a TDim of every integer cast, as it may
/// end up in a shape.
pub fn i64_gather_elements_indices(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _name: &str,
    op: &GatherElements,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if!(model.outlet_fact(node.inputs[1])?.datum_type.is_tdim());
    let mut patch = TypedModelPatch::default();
    let data = patch.tap_model(model, node.inputs[0])?;
    let indices = i64_twin(model, &mut patch, node.inputs[1], &mut HashMap::new())?;
    let gathered = patch.wire_node(&node.name, op.clone(), &[data, indices])?[0];
    patch.shunt_outside(model, node.id.into(), gathered)?;
    Ok(Some(patch))
}

/// Wires the TDim computation behind `outlet` again in i64, from the first values that are not
/// TDim. A step this does not know is computed as it is, then cast.
fn i64_twin(
    model: &TypedModel,
    patch: &mut TypedModelPatch,
    outlet: OutletId,
    wired: &mut HashMap<OutletId, OutletId>,
) -> TractResult<OutletId> {
    if let Some(wire) = wired.get(&outlet) {
        return Ok(*wire);
    }
    let node = model.node(outlet.node);
    let fact = model.outlet_fact(outlet)?;
    let cast = Cast::new(i64::datum_type());
    let wire = if let Some(konst) = fact.konst.as_ref().and_then(|k| k.cast_to::<i64>().ok()) {
        let konst = Const::new(konst.into_owned().into_arc_tensor())?;
        wire_once(model, patch, outlet, Box::new(konst), &[])?
    } else if node.op_is::<Cast>() && !model.outlet_fact(node.inputs[0])?.datum_type.is_tdim() {
        let input = patch.tap_model(model, node.inputs[0])?;
        if patch.outlet_fact(input)?.datum_type == i64::datum_type() {
            input
        } else {
            wire_once(model, patch, outlet, Box::new(cast), &[input])?
        }
    } else if is_the_same_in_i64(node)
        && model.node_input_facts(node.id)?.iter().all(|f| f.datum_type.is_tdim())
    {
        let inputs = node
            .inputs
            .iter()
            .map(|i| i64_twin(model, patch, *i, wired))
            .collect::<TractResult<TVec<_>>>()?;
        wire_once(model, patch, outlet, node.op.clone(), &inputs)?
    } else {
        let input = patch.tap_model(model, outlet)?;
        wire_once(model, patch, outlet, Box::new(cast), &[input])?
    };
    wired.insert(outlet, wire);
    Ok(wire)
}

/// Wires the i64 twin of `outlet`, or taps the node of the model that already computes it: the
/// gathers of a model often read the same indices.
fn wire_once(
    model: &TypedModel,
    patch: &mut TypedModelPatch,
    outlet: OutletId,
    op: Box<dyn TypedOp>,
    inputs: &[OutletId],
) -> TractResult<OutletId> {
    let tapped: Option<TVec<OutletId>> =
        inputs.iter().map(|i| patch.taps.get(i).copied()).collect();
    let same = tapped
        .and_then(|inputs| model.nodes.iter().find(|n| n.inputs[..] == inputs[..] && n.op == op));
    if let Some(same) = same {
        return patch.tap_model(model, same.id.into());
    }
    let name = format!("{}.{}.i64", model.node(outlet.node).name, outlet.slot);
    let name = model.unique_name(name).into_owned();
    Ok(patch.wire_node(name, op, inputs)?[0])
}

fn is_the_same_in_i64(node: &TypedNode) -> bool {
    if let Some(op) = node.op_as::<TypedBinOp>() {
        op.1.is_none() && matches!(op.0.name(), "Add" | "Sub" | "Mul" | "Max" | "Min")
    } else if let Some(op) = node.op_as::<ElementWiseOp>() {
        op.1.is_none() && op.0.is::<Neg>()
    } else {
        node.op_is::<AxisOp>()
            || node.op_is::<MultiBroadcastTo>()
            || node.op_is::<Slice>()
            || node.op_is::<TypedConcat>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tract_core::ops::math::{add, max, min, neg};

    /// The relative positions of an attention: bucketed in float, cast by the ONNX loader to
    /// TDim, then clipped and broadcast over the heads.
    #[test]
    fn relative_positions_are_computed_in_i64() -> TractResult<()> {
        let mut model = TypedModel::default();
        let s = model.symbols.sym("S");
        let scores = model.add_source("scores", f32::fact(dims!(3, s, 8)))?;
        let buckets = model.add_source("buckets", f32::fact(dims!(s, s)))?;
        let tdim = model.wire_node("cast", Cast::new(TDim::datum_type()), &[buckets])?;
        let ids = model.wire_node("heads", AxisOp::Add(0), &tdim)?[0];
        let opposite = model.wire_node("neg", neg(), &[ids])?[0];
        let konst = |model: &mut TypedModel, name: &str, v: i64| {
            model.add_const(name, tensor3(&[[[v.to_dim()]]]))
        };
        let shift = konst(&mut model, "shift", 4)?;
        let low = konst(&mut model, "low", 0)?;
        let high = konst(&mut model, "high", 7)?;
        let mut outputs = tvec!();
        for (ix, ids) in [(0, ids), (1, opposite), (2, ids)] {
            let name = |step: &str| format!("{step}.{ix}");
            let ids = model.wire_node(name("add"), add(), &[ids, shift])?[0];
            let ids = model.wire_node(name("max"), max(), &[ids, low])?[0];
            let ids = model.wire_node(name("min"), min(), &[ids, high])?[0];
            let shape = dims!(3, s, s).into();
            let ids = model.wire_node(name("expand"), MultiBroadcastTo { shape }, &[ids])?[0];
            for twice in 0..2 {
                let gather = format!("gather.{ix}.{twice}");
                outputs.push(model.wire_node(gather, GatherElements::new(2), &[scores, ids])?[0]);
            }
        }

        // A node that only has the name of a twin is not one.
        let decoy = model.wire_node("cast.0.i64", Cast::new(i64::datum_type()), &[scores])?[0];
        outputs.push(decoy);
        model.select_output_outlets(&outputs)?;

        let mut rewritten = model.clone();
        Rewriter::default()
            .with_rule_for("i64_gather_elements_indices", i64_gather_elements_indices)
            .rewrite(&(), &mut rewritten)?;
        rewritten.check_consistency()?;
        assert!(
            rewritten.nodes.iter().all(|n| n.outputs.iter().all(|o| !o.fact.datum_type.is_tdim())),
            "{rewritten:#?}"
        );
        // The first and the last indices are the same: one add, max, min and expand serve both.
        assert_eq!(rewritten.nodes.len(), model.nodes.len() - 4);

        let scores: Vec<f32> = (0..3 * 5 * 8).map(|i| i as f32).collect();
        let buckets: Vec<f32> = (0..5 * 5).map(|i| (i % 13) as f32 - 6.).collect();
        let inputs = tvec!(
            Tensor::from_shape(&[3, 5, 8], &scores)?.into_tvalue(),
            Tensor::from_shape(&[5, 5], &buckets)?.into_tvalue(),
        );
        let expected = model.into_runnable()?.run(inputs.clone())?;
        let found = rewritten.into_runnable()?.run(inputs)?;
        for (expected, found) in expected.iter().zip(found.iter()) {
            expected.close_enough(found, Approximation::Exact)?;
        }
        Ok(())
    }

    /// Indices that depend on the length only through a symbol are evaluated, then cast.
    #[test]
    fn a_symbolic_index_is_cast() -> TractResult<()> {
        let mut model = TypedModel::default();
        let s = model.symbols.sym("S");
        let data = model.add_source("data", f32::fact(dims!(s)))?;
        let last = model.add_const("last", tensor1(&[s.to_dim() - 1]))?;
        let output = model.wire_node("gather", GatherElements::new(0), &[data, last])?;
        model.select_output_outlets(&output)?;
        Rewriter::default()
            .with_rule_for("i64_gather_elements_indices", i64_gather_elements_indices)
            .rewrite(&(), &mut model)?;
        let gather = model.node_by_name("gather")?;
        assert_eq!(model.outlet_fact(gather.inputs[1])?.datum_type, i64::datum_type());
        let output = model.into_runnable()?.run(tvec!(tensor1(&[1f32, 2., 3.]).into_tvalue()))?;
        assert_eq!(*output[0], tensor1(&[3f32]));
        Ok(())
    }
}
