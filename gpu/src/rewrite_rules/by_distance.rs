use tract_core::internal::*;
use tract_core::ops::array::{GatherElements, MultiBroadcastTo, Range, Toeplitz};
use tract_core::ops::binary::TypedBinOp;
use tract_core::ops::cast::Cast;
use tract_core::ops::element_wise::ElementWiseOp;
use tract_core::ops::logic::Iff;
use tract_core::ops::submodel::SubmodelOp;

/// Computes the indices of a `GatherElements` once per distance, rather than for every pair of
/// positions, when they are an elementwise function of the distance `i - j` between their last two
/// axes, as those of relative position embeddings are. The function runs in a submodel, which stays
/// on the host: over so few values, launching its operators on a device costs more than they do.
/// Constant indices stay as they are.
pub fn index_by_distance(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    name: &str,
    _op: &GatherElements,
) -> TractResult<Option<TypedModelPatch>> {
    let copies = model.node(node.inputs[1].node);
    let indices =
        if copies.op_is::<MultiBroadcastTo>() { copies.inputs[0] } else { node.inputs[1] };
    let fact = model.outlet_fact(indices)?;
    let rank = fact.rank();
    rule_if!(rank >= 2);
    let len = fact.shape[rank - 1].clone();
    let dt = i64::datum_type();
    rule_if!(fact.datum_type == dt);

    let mut by_distance = TypedModel { symbols: model.symbols.clone(), ..TypedModel::default() };
    let distances = by_distance.add_source("distances", dt.fact([len.clone() * 2]))?;
    let mut wired = HashMap::new();
    rule_if_some!(
        output = wire_by_distance(model, &mut by_distance, distances, indices, &mut wired)?
    );
    rule_if!(by_distance.outlet_fact(output)?.konst.is_none());
    by_distance.select_output_outlets(&[output])?;

    let mut patch = TypedModelPatch::default();
    let mut bounds = tvec!();
    for (bound, value) in [("start", -len.clone()), ("end", len.clone()), ("step", 1.to_dim())] {
        bounds.push(patch.add_const(format!("{name}.distances.{bound}"), tensor0(value))?);
    }
    let range = Range::new(len * 2);
    let distances = patch.wire_node(format!("{name}.distances"), range, &bounds)?;
    let function = SubmodelOp::new(Box::new(by_distance), "by_distance")?;
    let values = patch.wire_node(format!("{name}.by_distance"), function, &distances)?;
    let mut wire = patch.wire_node(format!("{name}.toeplitz"), Toeplitz, &values)?;
    for ix in 2..rank {
        wire = patch.wire_node(format!("{name}.toeplitz.{ix}"), AxisOp::Add(0), &wire)?;
    }
    patch.shunt_outside(model, indices, wire[0])?;
    Ok(Some(patch))
}

/// Wires in `target`, over the vector `distances`, the elementwise computation behind `outlet`, or
/// `None` if it reads anything but the distance between the positions along its last two axes.
fn wire_by_distance(
    model: &TypedModel,
    target: &mut TypedModel,
    distances: OutletId,
    outlet: OutletId,
    wired: &mut HashMap<OutletId, OutletId>,
) -> TractResult<Option<OutletId>> {
    if let Some(wire) = wired.get(&outlet) {
        return Ok(Some(*wire));
    }
    let node = model.node(outlet.node);
    let fact = model.outlet_fact(outlet)?;
    rule_if!(!fact.datum_type.is_tdim());
    let wire = if let Some(konst) = &fact.konst {
        rule_if!(konst.len() == 1);
        target.add_const(&node.name, konst.clone().into_tensor().into_shape(&[1])?)?
    } else {
        rule_if!(is_pairwise(&fact.shape, &target.outlet_fact(distances)?.shape[0]));
        let rank = fact.rank();
        let position = |axis: usize| TDim::Sym(model.symbols.coord_sym(axis));
        let distance = (position(rank - 2) - position(rank - 1)).reduce();
        if fact.uniform_tdim.as_ref() == Some(&distance) && is_exact(model, outlet)? {
            distances
        } else {
            let is_axis = matches!(node.op_as::<AxisOp>(), Some(AxisOp::Add(_)));
            // The function also runs at the distance `-len`, where integer operators may trap.
            let may_trap = |op: &TypedBinOp| {
                matches!(op.0.name(), "Div" | "DivF" | "Rem" | "Pow" | "ShiftLeft" | "ShiftRight")
                    && !fact.datum_type.is_float()
            };
            let is_elementwise = node.op_is::<ElementWiseOp>()
                || node.op_as::<TypedBinOp>().is_some_and(|op| !may_trap(op))
                || node.op_is::<Cast>()
                || node.op_is::<Iff>();
            rule_if!(is_axis || is_elementwise);
            let mut inputs = tvec!();
            for input in &node.inputs {
                rule_if_some!(wire = wire_by_distance(model, target, distances, *input, wired)?);
                inputs.push(wire);
            }
            if is_axis {
                inputs[0]
            } else {
                target.wire_node(&node.name, node.op.clone(), &inputs)?[0]
            }
        }
    };
    wired.insert(outlet, wire);
    Ok(Some(wire))
}

/// Whether the values at `outlet` are those of its `uniform_tdim`: this one follows casts as if they
/// changed nothing, which holds as long as the whole computation is in i64 or TDim.
fn is_exact(model: &TypedModel, outlet: OutletId) -> TractResult<bool> {
    let fact = model.outlet_fact(outlet)?;
    if fact.datum_type != i64::datum_type() && !fact.datum_type.is_tdim() {
        return Ok(false);
    }
    let inputs = &model.node(outlet.node).inputs;
    inputs.iter().try_fold(true, |exact, input| Ok(exact && is_exact(model, *input)?))
}

/// Whether `shape` holds one value per pair of positions, `2 * len` being `distances`.
fn is_pairwise(shape: &ShapeFact, distances: &TDim) -> bool {
    let Some((ones, pair)) = shape.len().checked_sub(2).map(|at| shape.split_at(at)) else {
        return false;
    };
    ones.iter().all(|d| d.is_one()) && pair.iter().all(|d| d.clone() * 2 == *distances)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tract_core::ops::cast::cast;
    use tract_core::ops::logic::comp_lt;
    use tract_core::ops::math::{abs, add, mul, sub};

    /// Gathers `[S, 9]` scores at `4 + d` when `d = i - j` is short, else at `6`, or, when not
    /// `by_distance`, at a function of `i` and `d`.
    fn gather_by_position(by_distance: bool) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let s = model.symbols.sym("S").to_dim();
        let scores = model.add_source("scores", f32::fact([s.clone(), 9.to_dim()]))?;
        let bounds = [0.to_dim(), s.clone(), 1.to_dim()].map(tensor0);
        let mut wires = tvec!();
        for (ix, bound) in bounds.into_iter().enumerate() {
            wires.push(model.add_const(format!("bound.{ix}"), bound)?);
        }
        let position = model.wire_node("position", Range::new(s.clone()), &wires)?;
        let row = model.wire_node("row", AxisOp::Add(1), &position)?[0];
        let col = model.wire_node("col", AxisOp::Add(0), &position)?[0];
        let distance = model.wire_node("distance", sub(), &[row, col])?[0];
        let konst = |model: &mut TypedModel, name: &str, value: i64| {
            model.add_const(name, tensor2(&[[value]]))
        };
        let (two, three, four) =
            (konst(&mut model, "2", 2)?, konst(&mut model, "3", 3)?, konst(&mut model, "4", 4)?);
        let length = model.wire_node("length", abs(), &[distance])?[0];
        let short = model.wire_node("short", TypedBinOp(comp_lt(), None), &[length, three])?[0];
        let far = if by_distance { two } else { model.wire_node("far", mul(), &[row, two])?[0] };
        let clipped = model.wire_node("clipped", Iff, &[short, distance, far])?[0];
        let indices = model.wire_node("indices", add(), &[clipped, four])?[0];
        let gathered = model.wire_node("gathered", GatherElements::new(1), &[scores, indices])?;
        model.select_output_outlets(&gathered)?;
        model.into_decluttered()
    }

    fn rewritten(model: &TypedModel) -> TractResult<TypedModel> {
        let mut model = model.clone();
        Rewriter::default()
            .with_rule_for("index_by_distance", index_by_distance)
            .rewrite(&(), &mut model)?;
        model.compact()?;
        Ok(model)
    }

    fn count<O: Op>(model: &TypedModel) -> usize {
        model.nodes.iter().filter(|node| node.op_is::<O>()).count()
    }

    #[test]
    fn indices_of_relative_positions() -> TractResult<()> {
        let direct = gather_by_position(true)?;
        let model = rewritten(&direct)?;
        assert_eq!(count::<Toeplitz>(&model), 1);
        assert_eq!(count::<TypedBinOp>(&model), 0);
        let known = [(model.symbols.sym("S"), 7.to_dim())].into();
        let fixed = model.set_symbols(&known)?;
        assert_eq!(count::<SubmodelOp>(&fixed), 1);
        let fixed = fixed.into_optimized()?.into_runnable()?;
        let model = model.into_optimized()?.into_runnable()?;
        let direct = direct.into_optimized()?.into_runnable()?;
        for len in [1, 2, 7] {
            let ramp = (0..9 * len).map(|i| i as f32).collect::<Vec<_>>();
            let scores = Tensor::from_shape(&[len, 9], &ramp)?.into_tvalue();
            let expected = direct.run(tvec!(scores.clone()))?;
            assert_eq!(model.run(tvec!(scores.clone()))?[0], expected[0]);
            if len == 7 {
                assert_eq!(fixed.run(tvec!(scores))?[0], expected[0]);
            }
        }
        Ok(())
    }

    #[test]
    fn other_indices_stay() -> TractResult<()> {
        let absolute = gather_by_position(false)?;
        assert_eq!(count::<Toeplitz>(&rewritten(&absolute)?), 0);
        let relative = gather_by_position(true)?;
        let fixed = [(relative.symbols.sym("S"), 7.to_dim())].into();
        let fixed = relative.set_symbols(&fixed)?.into_decluttered()?;
        assert_eq!(count::<Toeplitz>(&rewritten(&fixed)?), 0);
        Ok(())
    }

    /// `i != j` as a number: it depends on the distance only, but is not the distance.
    #[test]
    fn distances_seen_through_a_boolean() -> TractResult<()> {
        let mut model = TypedModel::default();
        let s = model.symbols.sym("S").to_dim();
        let scores = model.add_source("scores", f32::fact([s.clone(), 9.to_dim()]))?;
        let mut bounds = tvec!();
        for (name, bound) in [("start", 0.to_dim()), ("end", s.clone()), ("step", 1.to_dim())] {
            bounds.push(model.add_const(name, tensor0(bound))?);
        }
        let position = model.wire_node("position", Range::new(s), &bounds)?;
        let row = model.wire_node("row", AxisOp::Add(1), &position)?[0];
        let col = model.wire_node("col", AxisOp::Add(0), &position)?[0];
        let distance = model.wire_node("distance", sub(), &[row, col])?;
        let differs = model.wire_node("differs", cast(bool::datum_type()), &distance)?;
        let indices = model.wire_node("indices", cast(i64::datum_type()), &differs)?[0];
        let gathered = model.wire_node("gathered", GatherElements::new(1), &[scores, indices])?;
        model.select_output_outlets(&gathered)?;
        let ramp = (0..36).map(|i| i as f32).collect::<Vec<_>>();
        let scores = tvec!(Tensor::from_shape(&[4, 9], &ramp)?.into_tvalue());
        let expected = model.clone().into_runnable()?.run(scores.clone())?;
        let found = rewritten(&model.into_decluttered()?)?.into_runnable()?.run(scores)?;
        assert_eq!(found[0], expected[0]);
        Ok(())
    }
}
