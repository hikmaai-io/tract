use crate::internal::*;
use crate::ops::array::{OptGatherElements, OptGatherIndices};
use crate::ops::binary::OptBinByScalar;
use crate::ops::binary::OptBinChain;
use crate::ops::binary::OptBinUnicast;
use crate::ops::math::Add;
use crate::ops::math::Mul;
use crate::ops::matmul::optimized::OptMatMul;
use std::array::from_fn;
use tract_linalg::multithread::BShare;
use tract_linalg::multithread::current_executor_threads;
use tract_linalg::multithread::par_chunks_mut;

/// An [`OptGatherElements`] of the rows (along m) of a batch of products that nothing else reads.
/// Computes only the rows that the indices reach, and gathers from each product while it is in
/// cache. The products are in f32, or in i32 to be cast then multiplied by a scalar.
///
/// What is gathered may then be multiplied by another scalar, and added to a tensor in its place.
///
/// Its inputs are those of the product, both scalars and the tensor when present, and both outputs
/// of [`OptGatherIndices`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptGatherMatMul {
    pub product: OptMatMul,
    pub scale: Option<OptBinChain>,
    pub gather: OptGatherElements,
    pub factor: bool,
    pub onto: bool,
}

impl Op for OptGatherMatMul {
    fn name(&self) -> StaticName {
        "OptGatherMatMul".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        let mut info = self.product.info()?;
        info.extend(self.scale.iter().map(|_| "scaled".to_string()));
        info.extend(self.gather.info()?);
        info.extend(self.factor.then(|| "times a scalar".to_string()));
        info.extend(self.onto.then(|| "added in place".to_string()));
        Ok(info)
    }

    op_as_typed_op!();
}

impl OptGatherMatMul {
    /// Replaces the product and the gather, with the scale in between if there is one.
    pub fn fuse_gather(
        model: &TypedModel,
        node: &TypedNode,
        gather: &OptGatherElements,
    ) -> TractResult<Option<TypedModelPatch>> {
        let outputs = model.output_outlets()?;
        let mut data = model.node(node.inputs[0].node);
        let scale = data.op_as::<OptBinChain>().filter(|chain| chain.is_cast_and_scale()).cloned();
        let mut scalar = None;
        if scale.is_some() {
            rule_if!(model.outlet_fact(data.inputs[1])?.shape.volume().is_one());
            rule_if_some!(_only_use = model.single_succ(data.id)?);
            rule_if!(!outputs.contains(&data.id.into()));
            scalar = Some(data.inputs[1]);
            data = model.node(data.inputs[0].node);
        }
        rule_if_some!(product = data.op_as::<OptMatMul>());
        rule_if_some!(_only_use = model.single_succ(data.id)?);
        rule_if!(!outputs.contains(&data.id.into()));
        let dt = if scale.is_some() { DatumType::I32 } else { DatumType::F32 };
        rule_if!(product.c_fact.datum_type == dt);
        let rank = product.c_fact.rank();
        rule_if!(rank == gather.shape.rank());
        rule_if!(rank > 2);
        rule_if!(product.c_m_axis == Some(rank - 1));
        rule_if!(product.c_n_axis == Some(rank - 2));
        let indices = model.node(node.inputs[1].node);
        rule_if_some!(checked = indices.op_as::<OptGatherIndices>());
        rule_if!(checked.transposed == gather.transposed);
        let indices_shape = &model.outlet_fact(node.inputs[1])?.shape;
        rule_if!(indices_shape[..rank - 2].iter().all(|d| d.is_one()));
        let rows = if gather.transposed { rank - 1 } else { rank - 2 };
        rule_if!(indices_shape[rows] == gather.shape[rank - 2]);

        let mut patch = TypedModelPatch::new("gather from a product as it is computed");
        let mut inputs = patch.taps(model, &data.inputs)?;
        if let Some(scalar) = scalar {
            inputs.push(patch.tap_model(model, scalar)?);
        }
        inputs.push(patch.tap_model(model, OutletId::new(indices.id, 0))?);
        inputs.push(patch.tap_model(model, OutletId::new(indices.id, 1))?);
        let op = OptGatherMatMul {
            product: product.clone(),
            scale,
            gather: gather.clone(),
            factor: false,
            onto: false,
        };
        let gathered = patch.wire_node(&node.name, op, &inputs)?[0];
        patch.shunt_outside(model, node.id.into(), gathered)?;
        Ok(Some(patch))
    }

    /// Gathers from one matrix, of which nothing is there but the columns that `indices` name.
    fn gather_one(
        &self,
        product: &Tensor,
        scale: f32,
        factor: f32,
        indices: &[u32],
        output: &mut [f32],
    ) -> TractResult<()> {
        let width = *product.shape().last().unwrap();
        let product = product.try_as_plain_ram()?;
        if self.scale.is_some() {
            let product = product.as_slice::<i32>()?;
            self.gather_rows(product, width, indices, output, |v| v as f32 * scale * factor);
        } else {
            self.gather_rows(product.as_slice::<f32>()?, width, indices, output, |v| v * factor);
        }
        Ok(())
    }

    fn gather_rows<T: Copy>(
        &self,
        product: &[T],
        width: usize,
        indices: &[u32],
        output: &mut [f32],
        finish: impl Fn(T) -> f32,
    ) {
        if self.onto {
            let add = |output: &mut f32, value| *output += finish(value);
            self.gather_rows_to(product, width, indices, output, add);
        } else {
            let set = |output: &mut f32, value| *output = finish(value);
            self.gather_rows_to(product, width, indices, output, set);
        }
    }

    fn gather_rows_to<T: Copy>(
        &self,
        product: &[T],
        width: usize,
        indices: &[u32],
        output: &mut [f32],
        put: impl Fn(&mut f32, T),
    ) {
        /// The relative positions of a DeBERTa. An index modulo a constant needs no bounds check.
        const POSITIONS: usize = 512;
        let transposed = self.gather.transposed;
        if width == POSITIONS {
            let rows = product.as_chunks::<POSITIONS>().0;
            let read = |row: &[T; POSITIONS], ix: u32| row[ix as usize % POSITIONS];
            gather(rows, transposed, indices, output, read, put);
        } else {
            let rows: Vec<&[T]> = product.chunks_exact(width).collect();
            gather(&rows, transposed, indices, output, |row, ix| row[ix as usize], put);
        }
    }
}

/// Puts in `output`, in order, what `read` finds at `indices` in `rows`. The rows are those of the
/// indices and of the output, or their columns if `transposed`.
fn gather<R, T: Copy>(
    rows: &[R],
    transposed: bool,
    indices: &[u32],
    output: &mut [f32],
    read: impl Fn(&R, u32) -> T,
    put: impl Fn(&mut f32, T),
) {
    const BLOCK: usize = 16;
    let line_len = if transposed { rows.len() } else { indices.len() / rows.len() };
    let (row_blocks, last_rows) = rows.as_chunks::<BLOCK>();
    let lines = output.chunks_exact_mut(line_len).zip(indices.chunks_exact(line_len));
    for (line, (output, indices)) in lines.enumerate() {
        let (blocks, tail) = output.as_chunks_mut::<BLOCK>();
        let (index_blocks, index_tail) = indices.as_chunks::<BLOCK>();
        let blocks = blocks.iter_mut().zip(index_blocks);
        let tail = tail.iter_mut().zip(index_tail);
        if transposed {
            for ((output, indices), rows) in blocks.zip(row_blocks) {
                let values: [T; BLOCK] = from_fn(|i| read(&rows[i], indices[i]));
                output.iter_mut().zip(values).for_each(|(output, value)| put(output, value));
            }
            tail.zip(last_rows).for_each(|((output, ix), row)| put(output, read(row, *ix)));
        } else {
            let row = &rows[line];
            for (output, indices) in blocks {
                let values: [T; BLOCK] = from_fn(|i| read(row, indices[i]));
                output.iter_mut().zip(values).for_each(|(output, value)| put(output, value));
            }
            tail.for_each(|(output, ix)| put(output, read(row, *ix)));
        }
    }
}

impl EvalOp for OptGatherMatMul {
    not_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, mut inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let range = inputs.pop().unwrap();
        let indices = inputs.pop().unwrap();
        let onto = self.onto.then(|| inputs.pop().unwrap());
        let factor = self.factor.then(|| inputs.pop().unwrap().cast_to_scalar::<f32>());
        let factor = factor.transpose()?.unwrap_or(1.0);
        let scalar = self.scale.is_some().then(|| inputs.pop().unwrap());
        let c_shape = self.product.c_fact.shape.eval_to_usize(ctx.symbols)?;
        let shape = self.gather.shape.eval_to_usize(ctx.symbols)?;
        let rank = shape.len();
        let batch = &shape[..rank - 2];
        ensure!(c_shape[..rank - 1] == shape[..rank - 1]);
        let items = batch.iter().product::<usize>();
        if items < current_executor_threads() {
            let mut data = self.product.eval(ctx, inputs)?.remove(0);
            if let Some((scale, scalar)) = self.scale.as_ref().zip(scalar) {
                data = scale.eval(ctx, tvec!(data, scalar))?.remove(0);
            }
            let mut output = self.gather.eval(ctx, tvec!(data, indices))?.remove(0).into_tensor();
            let output_shape: TVec<usize> = output.shape().into();
            let mut output_plain = output.try_as_plain_ram_mut()?;
            let values = output_plain.as_slice_mut::<f32>()?;
            if self.factor {
                values.iter_mut().for_each(|value| *value *= factor);
            }
            if let Some(onto) = onto {
                ensure!(*onto.shape() == *output_shape);
                let onto = onto.try_as_plain_ram()?;
                let onto = onto.as_slice::<f32>()?;
                values.iter_mut().zip(onto).for_each(|(value, onto)| *value += onto);
            }
            return Ok(tvec!(output.into_tvalue()));
        }
        let mut output_shape: TVec<usize> = shape.iter().copied().collect();
        if self.gather.transposed {
            output_shape.swap(rank - 2, rank - 1);
        }
        let mut output = if let Some(onto) = onto {
            ensure!(*onto.shape() == *output_shape);
            onto.into_tensor()
        } else {
            unsafe { Tensor::uninitialized::<f32>(&output_shape)? }
        };
        if output.len() == 0 {
            return Ok(tvec!(output.into_tvalue()));
        }
        let range = range.try_as_plain_ram()?.as_slice::<u32>()?;
        let range = range[0] as usize..range[1] as usize;
        ensure!(!range.is_empty(), "Invalid GatherElements index on axis of len 0");
        let scale = scalar.map(|s| s.cast_to_scalar::<f32>()).transpose()?.unwrap_or(1.0);
        let (n, row_len) = (shape[rank - 2], shape[rank - 1]);
        let indices = indices.try_as_plain_ram()?;
        let indices = indices.as_slice::<u32>()?;
        ensure!(indices.len() == n * row_len && range.end <= c_shape[rank - 1]);
        let k = self.product.guess_k().and_then(|k| k.eval_to_i64(ctx.symbols).ok()).unwrap_or(1);
        // A core multiplies tens of pairs of values in the time it takes to gather one.
        let products = (items * n * range.len()).saturating_mul(k as usize);
        let work = output.len().saturating_add(products / 32);
        let mut output_plain = output.try_as_plain_ram_mut()?;
        par_chunks_mut(output_plain.as_slice_mut::<f32>()?, n * row_len, work, |first, chunk| {
            let coords = (first..first + chunk.len() / (n * row_len)).map(|mut item| {
                let mut coords: TVec<usize> = tvec!(0; rank);
                for axis in (0..rank - 2).rev() {
                    coords[axis] = item % batch[axis];
                    item /= batch[axis];
                }
                coords
            });
            let mut chunk = chunk.chunks_exact_mut(n * row_len);
            self.product.eval_rows(&inputs, &c_shape, range.clone(), coords, |product| {
                let output = chunk.next().unwrap();
                self.gather_one(product, scale, factor, indices, output)
            })
        })?;
        drop(output_plain);
        Ok(tvec!(output.into_tvalue()))
    }

    fn drop_session(&self, session: SessionId, node_id: usize) {
        self.product.drop_session(session, node_id)
    }
}

impl TypedOp for OptGatherMatMul {
    as_op!();

    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let mut inputs: TVec<&TypedFact> = inputs.into();
        inputs.pop().context("Expects the range of the indices")?;
        let indices = inputs.pop().context("Expects indices")?;
        if self.onto {
            let onto = inputs.pop().context("Expects the tensor to add to")?;
            ensure!(onto.datum_type == f32::datum_type());
        }
        if self.factor {
            inputs.pop().context("Expects the second scalar")?;
        }
        let scalar = if self.scale.is_some() { inputs.pop() } else { None };
        let mut data = self.product.output_facts(&inputs)?.remove(0);
        if let Some((scale, scalar)) = self.scale.as_ref().zip(scalar) {
            data = scale.output_facts(&[&data, scalar])?.remove(0);
        }
        ensure!(data.datum_type == f32::datum_type());
        self.gather.output_facts(&[&data, indices])
    }

    fn cost(&self, inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        self.product.cost(inputs)
    }

    /// Takes the product by a scalar, then the sum with a tensor, that follow.
    fn fuse(&self, model: &TypedModel, node: &TypedNode) -> TractResult<Option<TypedModelPatch>> {
        rule_if!(!self.onto);
        rule_if!(!model.output_outlets()?.contains(&node.id.into()));
        rule_if_some!(succ = model.single_succ(node.id)?);
        rule_if!(succ.inputs[0] == node.id.into());
        let (factor, onto) = if let Some(op) = succ.op_as::<OptBinByScalar>() {
            rule_if!(op.binop.is::<Mul>());
            (true, false)
        } else if let Some(op) = succ.op_as::<OptBinUnicast>() {
            rule_if!(op.binop.is::<Add>());
            (false, true)
        } else {
            // The two are already a chain when the product takes its last terms after they fuse.
            rule_if_some!(chain = succ.op_as::<OptBinChain>());
            rule_if!(!chain.from_i32 && chain.softmax.is_none());
            rule_if_let!([mul, add] = &*chain.steps);
            rule_if!(mul.binop.is::<Mul>() && mul.share == BShare::PerBlock);
            rule_if!(add.binop.is::<Add>());
            (true, true)
        };
        let operands = &succ.inputs[1..];
        if factor {
            rule_if!(!self.factor);
            rule_if!(model.outlet_fact(operands[0])?.shape.volume().is_one());
        }
        if onto {
            let shape = &model.outlet_fact(node.id.into())?.shape;
            rule_if!(model.outlet_fact(operands[operands.len() - 1])?.shape == *shape);
        }
        let mut patch = TypedModelPatch::new("scale and add what is gathered in the same pass");
        let mut inputs = patch.taps(model, &node.inputs)?;
        for operand in operands {
            let operand = patch.tap_model(model, *operand)?;
            inputs.insert(inputs.len() - 2, operand);
        }
        let op = OptGatherMatMul { factor: self.factor || factor, onto, ..self.clone() };
        let output = patch.wire_node(&succ.name, op, &inputs)?[0];
        patch.shunt_outside(model, succ.id.into(), output)?;
        Ok(Some(patch))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::array::GatherElements;
    use crate::ops::array::MultiBroadcastTo;
    use crate::ops::cast::cast;
    use crate::ops::einsum::EinSum;
    use crate::ops::math::{add, mul, sub};
    use tract_linalg::multithread::Executor;
    use tract_linalg::multithread::multithread_tract_scope;

    const HEADS: usize = 5;
    const K: usize = 7;

    /// The scores of the relative positions of an attention, by a table shared by all lengths.
    /// With `onto`, they are then scaled and added to another input.
    fn scores(
        dt: DatumType,
        transposed: bool,
        columns: usize,
        onto: bool,
    ) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let s = model.symbols.sym("S");
        let queries = model.add_source("queries", dt.fact(dims!(HEADS, s, K)))?;
        let ids = model.add_source("ids", i64::fact(dims!(1, s, s)))?;
        let table: Vec<i64> =
            (0..HEADS * K * columns).map(|i| (i * i * 31 % 251) as i64 - 125).collect();
        let table = Tensor::from_shape(&[HEADS, K, columns], &table)?.cast_to_dt(dt)?.into_owned();
        let table = model.add_const("table", table)?;
        let integers = dt == i8::datum_type();
        let output_dt = if integers { i32::datum_type() } else { dt };
        let product = EinSum::new("hik,hkj->hij".parse()?, output_dt);
        let mut scores = model.wire_node("product", product, &[queries, table])?[0];
        if integers {
            // Terms that the product takes one after the other, as those of zero points.
            for (name, term) in [("minus_a", 3i32), ("minus_b", -7)] {
                let term = model.add_const(format!("{name}.term"), tensor3(&[[[term]]]))?;
                scores = model.wire_node(name, sub(), &[scores, term])?[0];
            }
            scores = model.wire_node("cast", cast(f32::datum_type()), &[scores])?[0];
            let scale = model.add_source("scale", f32::fact([1, 1, 1]))?;
            scores = model.wire_node("scale.mul", mul(), &[scores, scale])?[0];
        }
        let shape = dims!(HEADS, s, s);
        let ids =
            model.wire_node("expand", MultiBroadcastTo { shape: shape.clone().into() }, &[ids])?[0];
        let mut output = model.wire_node("gather", GatherElements::new(2), &[scores, ids])?;
        if transposed {
            output = model.wire_node("transpose", AxisOp::Move(1, 2), &output)?;
        }
        if onto {
            let factor = model.add_const("factor", tensor3(&[[[0.7f32]]]))?;
            output = model.wire_node("factor.mul", mul(), &[output[0], factor])?;
            let onto = model.add_source("onto", f32::fact(shape))?;
            output = model.wire_node("add", add(), &[output[0], onto])?;
        }
        model.select_output_outlets(&output)?;
        Ok(model)
    }

    fn check(dt: DatumType, transposed: bool) -> TractResult<()> {
        [(53, false), (512, false), (53, true), (512, true)]
            .into_iter()
            .try_for_each(|(columns, onto)| check_table(dt, transposed, columns, onto))
    }

    fn check_table(dt: DatumType, transposed: bool, columns: usize, onto: bool) -> TractResult<()> {
        let model = scores(dt, transposed, columns, onto)?;
        let optimized = model.clone().into_optimized()?;
        let fused = optimized.nodes.iter().find_map(|n| n.op_as::<OptGatherMatMul>());
        assert!(fused.is_some_and(|op| op.gather.transposed == transposed), "{optimized}");
        assert!(fused.is_some_and(|op| op.factor == onto && op.onto == onto), "{optimized}");
        assert!(!optimized.nodes.iter().any(|n| n.op_is::<OptGatherElements>()), "{optimized}");
        let (model, optimized) = (model.into_runnable()?, optimized.into_runnable()?);
        for s in [0usize, 1, 9, 16, 40] {
            let queries: Vec<i64> =
                (0..HEADS * s * K).map(|i| (i * 37 % 255) as i64 - 127).collect();
            let queries =
                Tensor::from_shape(&[HEADS, s, K], &queries)?.cast_to_dt(dt)?.into_owned();
            // From one column of the table to all of them, the last ones counted from the end.
            for (first, reach) in [(20, 1), (13, 5), (24, 8), (0, columns), (columns - 1, 1)] {
                let ids: Vec<i64> = (0..s * s)
                    .map(|i| (first + (i / s.max(1) + 3 * i) % reach) as i64)
                    .map(|i| if i % 2 == 0 { i } else { i - columns as i64 })
                    .collect();
                let mut inputs = tvec!(
                    queries.clone().into_tvalue(),
                    Tensor::from_shape(&[1, s, s], &ids)?.into_tvalue(),
                );
                if dt == i8::datum_type() {
                    inputs.push(tensor3(&[[[0.37f32]]]).into_tvalue());
                }
                if onto {
                    let values: Vec<f32> = (0..HEADS * s * s).map(|i| (i % 17) as f32).collect();
                    inputs.push(Tensor::from_shape(&[HEADS, s, s], &values)?.into_tvalue());
                }
                let expected = model.run(inputs.clone())?;
                let one = optimized.run(inputs.clone())?;
                expected[0].close_enough(&one[0], Approximation::Close)?;
                #[cfg(not(target_family = "wasm"))]
                for threads in [4, 8] {
                    let found = multithread_tract_scope(Executor::multithread(threads), || {
                        optimized.run(inputs.clone())
                    })?;
                    one[0].close_enough(&found[0], Approximation::Exact)?;
                }
            }
        }
        Ok(())
    }

    /// One row of indices for all those of the products.
    #[test]
    fn indices_repeated_over_the_rows() -> TractResult<()> {
        let mut model = TypedModel::default();
        let queries = model.add_source("queries", f32::fact([HEADS, 16, K]))?;
        let ids = model.add_source("ids", i64::fact([1, 1, 20]))?;
        let table: Vec<f32> = (0..HEADS * K * 53).map(|i| (i % 251) as f32).collect();
        let table = model.add_const("table", Tensor::from_shape(&[HEADS, K, 53], &table)?)?;
        let product = EinSum::new("hik,hkj->hij".parse()?, f32::datum_type());
        let scores = model.wire_node("product", product, &[queries, table])?[0];
        let shape = dims!(HEADS, 16, 20).into();
        let ids = model.wire_node("expand", MultiBroadcastTo { shape }, &[ids])?[0];
        let output = model.wire_node("gather", GatherElements::new(2), &[scores, ids])?;
        model.select_output_outlets(&output)?;
        let optimized = model.clone().into_optimized()?.into_runnable()?;
        let queries: Vec<f32> = (0..HEADS * 16 * K).map(|i| (i % 37) as f32).collect();
        let ids: Vec<i64> = (0..20).map(|i| i * 13 % 53).collect();
        let inputs = tvec!(
            Tensor::from_shape(&[HEADS, 16, K], &queries)?.into_tvalue(),
            Tensor::from_shape(&[1, 1, 20], &ids)?.into_tvalue(),
        );
        let expected = model.into_runnable()?.run(inputs.clone())?;
        expected[0].close_enough(&optimized.run(inputs)?[0], Approximation::Close)
    }

    #[test]
    fn gathers_from_a_float_product() -> TractResult<()> {
        check(f32::datum_type(), false)
    }

    #[test]
    fn gathers_from_a_float_product_transposed() -> TractResult<()> {
        check(f32::datum_type(), true)
    }

    #[test]
    fn gathers_from_a_scaled_integer_product() -> TractResult<()> {
        check(i8::datum_type(), false)
    }

    #[test]
    fn gathers_from_a_scaled_integer_product_transposed() -> TractResult<()> {
        check(i8::datum_type(), true)
    }
}
