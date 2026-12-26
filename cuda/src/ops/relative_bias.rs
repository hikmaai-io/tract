use crate::kernels::relative_bias::dispatch_relative_bias;
use derive_new::new;
use std::ops::Range;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensorExt;

/// Relative position biases of an attention, `[B, H, R, S]`, ready to be its mask: for head `h`, key
/// `j` and `i` among the `R` `queries`, or all of the `S` positions, `scale` times
/// `Q[h, i] . tables[h, to_keys[S + i - j]] + K[h, j] . tables[H + h, to_queries[S + j - i]]`, or
/// `fill` where `filled` holds.
///
/// Inputs: Q and K, `[B, H, S, D]`, or one `[B, 3 * H, S, D]` tensor starting with both when
/// `packed`, in any layout with a contiguous head dim; the tables, `[2 * H, N, D]`; `to_keys` and
/// `to_queries`, i64 `[2 * S]`, which wrap when negative and give 0 out of range; `filled`, a bool
/// tensor that broadcasts to the output; and the two indices again, on the host, which tell the rows
/// of the tables to score.
#[derive(Clone, Debug, new, PartialEq)]
pub struct CudaRelativeBias {
    pub scale: f32,
    pub fill: f32,
    pub packed: bool,
    pub queries: Option<(TDim, TDim)>,
}
impl Eq for CudaRelativeBias {}

impl CudaRelativeBias {
    /// How many of the inputs, the first ones, carry Q and K.
    pub fn qk_inputs(&self) -> usize {
        if self.packed { 1 } else { 2 }
    }

    fn output_shape<D: DimLike>(&self, qk: &[D], tables: &[D], rows: D) -> TractResult<TVec<D>> {
        ensure!(qk.len() == 4 && tables.len() == 3);
        let heads = tables[0].to_usize()?;
        ensure!(heads.is_multiple_of(2), "One table per head for the keys, one for the queries");
        let heads = heads / 2;
        ensure!(qk[1] == D::from(if self.packed { 3 * heads } else { heads }));
        ensure!(qk[3] == tables[2]);
        Ok(tvec!(qk[0].clone(), heads.into(), rows, qk[2].clone()))
    }
}

/// The rows of a table of `n` between the first and the last that `indices` read, at least one.
fn rows_read(indices: [&[i64]; 2], n: usize) -> Range<usize> {
    let (mut first, mut last) = (n as i64, -1);
    for index in indices.into_iter().flatten() {
        let row = if *index < 0 { index + n as i64 } else { *index };
        if (0..n as i64).contains(&row) {
            (first, last) = (first.min(row), last.max(row));
        }
    }
    if first <= last { first as usize..last as usize + 1 } else { 0..n.min(1) }
}

impl Op for CudaRelativeBias {
    fn name(&self) -> StaticName {
        "CudaRelativeBias".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        let mut info =
            vec![format!("scale: {}, fill: {}, packed: {}", self.scale, self.fill, self.packed)];
        info.extend(self.queries.iter().map(|(start, end)| format!("queries: {start}..{end}")));
        Ok(info)
    }

    op_as_typed_op!();
}

impl EvalOp for CudaRelativeBias {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        ensure!(inputs.len() == self.qk_inputs() + 6);
        let (inputs, indices) = inputs.split_at(self.qk_inputs() + 4);
        let inputs =
            inputs.iter().map(|i| i.to_device_tensor()).collect::<TractResult<TVec<_>>>()?;
        let (qk, others) = inputs.split_at(self.qk_inputs());
        let &[tables, to_keys, to_queries, filled] = others else { unreachable!() };
        let len = qk[0].shape()[2];
        let queries = match &self.queries {
            Some((start, end)) => {
                start.eval_to_i64(ctx.symbols)? as usize..end.eval_to_i64(ctx.symbols)? as usize
            }
            None => 0..len,
        };
        ensure!(queries.start <= queries.end && queries.end <= len);
        let shape = self.output_shape(qk[0].shape(), tables.shape(), queries.len())?;
        let output =
            tract_gpu::turn_handler::make_tensor_for_node(ctx, qk[0].datum_type(), &shape)?;
        if output.len() > 0 {
            let indices = [indices[0].try_as_plain_ram()?, indices[1].try_as_plain_ram()?];
            let [by_query, by_key] = [indices[0].as_slice::<i64>()?, indices[1].as_slice::<i64>()?];
            ensure!(by_query.len() == 2 * len && by_key.len() == 2 * len);
            let by_query = &by_query[queries.start + 1..len + queries.end];
            let by_key = &by_key[len + 1 - queries.end..2 * len - queries.start];
            let rows = rows_read([by_query, by_key], tables.shape()[1]);
            let heads = shape[1];
            let qk = match (qk, &self.queries) {
                ([qkv], None) => tvec!(qkv.window(1, 0..2 * heads)?),
                ([qkv], Some(_)) => tvec!(
                    qkv.window(1, 0..heads)?.window(2, queries.clone())?,
                    qkv.window(1, heads..2 * heads)?
                ),
                (qk, _) => tvec!(qk[0].window(2, queries.clone())?, qk[1].clone()),
            };
            crate::with_cuda_stream(|stream| {
                dispatch_relative_bias(
                    stream,
                    &qk,
                    queries.start,
                    tables,
                    [to_keys, to_queries],
                    rows,
                    filled,
                    self.scale,
                    self.fill,
                    &output,
                )
            })?;
        }
        Ok(tvec!(output.into_tensor().into_tvalue()))
    }
}

impl TypedOp for CudaRelativeBias {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs.len() == self.qk_inputs() + 6);
        let (inputs, indices) = inputs.split_at(self.qk_inputs() + 4);
        ensure!(indices.iter().all(|i| i.datum_type == i64::datum_type()));
        tract_gpu::utils::facts_to_device_facts(inputs, |facts| {
            let qk = &facts[0].shape;
            let rows = match &self.queries {
                Some((start, end)) => end.clone() - start,
                None => qk[2].clone(),
            };
            let shape = self.output_shape(qk, &facts[self.qk_inputs()].shape, rows)?;
            Ok(tvec!(facts[0].datum_type.fact(shape)))
        })
        .with_context(|| format!("Error while computing facts for {:?}", self.name()))
    }

    fn set_symbols(
        &self,
        _source: &TypedModel,
        node: &TypedNode,
        target: &mut TypedModel,
        mapping: &HashMap<OutletId, OutletId>,
        subs: &HashMap<Symbol, TDim>,
    ) -> TractResult<TVec<OutletId>> {
        let queries = match &self.queries {
            Some((start, end)) => Some((start.substitute_all(subs)?, end.substitute_all(subs)?)),
            None => None,
        };
        let inputs: TVec<_> = node.inputs.iter().map(|input| mapping[input]).collect();
        target.wire_node(&node.name, Self { queries, ..self.clone() }, &inputs)
    }

    as_op!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use tract_gpu::tensor::IntoDevice;

    /// Q and K in every layout the biases take: apart or packed with V, each head on its own or
    /// inside the sequence axis; for all the queries or some.
    #[test]
    fn biases_from_every_layout() -> TractResult<()> {
        crate::with_cuda_stream(|_| {
            for (b, h, s, n) in [(4, 2, 5, 7), (1, 3, 40, 7), (3, 2, 1, 7), (2, 2, 6, 60)] {
                let (d, scale, fill) = (64, 0.25f32, -65504f32);
                let ramp = |shape: &[usize], off: usize| {
                    let value =
                        |i: usize| f16::from_f32((((i * 7 + off) % 23) as f32 - 11.0) / 8.0);
                    let len = shape.iter().product();
                    Tensor::from_shape(shape, &(0..len).map(value).collect::<Vec<_>>())
                };
                let qkv = ramp(&[b, 3 * h, s, d], 0)?;
                let tables = ramp(&[2 * h, n, d], 3)?;
                // Some indices count from the end, some are out of the shortest tables on either
                // side, and all read a part of the longest.
                let index = |step: usize| -> Vec<i64> {
                    (0..2 * s).map(|i| (i * step % 17) as i64 - 8).collect()
                };
                let (to_keys, to_queries) = (index(3), index(5));
                let filled: Vec<bool> = (0..b * s * s).map(|i| i % 6 == 5).collect();
                let filled = Tensor::from_shape(&[b, 1, s, s], &filled)?;
                let is_filled = filled.to_plain_array_view::<bool>()?;

                let (x, t) =
                    (qkv.to_plain_array_view::<f16>()?, tables.to_plain_array_view::<f16>()?);
                let score = |b: usize, head: usize, row: usize, table: usize, ix: i64| -> f32 {
                    let ix = if ix < 0 { ix + n as i64 } else { ix };
                    if !(0..n as i64).contains(&ix) {
                        return 0.0;
                    }
                    let dot =
                        |k| x[[b, head, row, k]].to_f32() * t[[table, ix as usize, k]].to_f32();
                    f16::from_f32(scale * (0..d).map(dot).sum::<f32>()).to_f32()
                };
                let expected =
                    tract_ndarray::Array4::from_shape_fn((b, h, s, s), |(b, h_, i, j)| {
                        f16::from_f32(if is_filled[[b, 0, i, j]] {
                            fill
                        } else {
                            score(b, h_, i, h_, to_keys[s + i - j])
                                + score(b, h + h_, j, h + h_, to_queries[s + j - i])
                        })
                    })
                    .into_tensor();

                let sequence_major = |t: Tensor| -> TractResult<TValue> {
                    let shape: TVec<usize> = t.shape().into();
                    let inside = t.move_axis(1, 2)?.into_device()?;
                    let mut strides: TVec<isize> = inside.strides().into();
                    strides.swap(1, 2);
                    Ok(inside.reshaped(shape)?.restrided(strides)?.into_tensor().into_tvalue())
                };
                let device =
                    |t: Tensor| TractResult::Ok(t.into_device()?.into_tensor().into_tvalue());
                let (q, k) = (qkv.slice(1, 0, h)?, qkv.slice(1, h, 2 * h)?);
                for (packed, qk) in [
                    (false, tvec!(device(q.clone())?, device(k.clone())?)),
                    (false, tvec!(sequence_major(q)?, sequence_major(k)?)),
                    (true, tvec!(device(qkv.clone())?)),
                    (true, tvec!(sequence_major(qkv.clone())?)),
                ] {
                    for (start, end) in [(0, s), (0, 1), (s / 2, s)] {
                        let mut inputs = qk.clone();
                        inputs.push(device(tables.clone())?);
                        let indices = [tensor1(&to_keys), tensor1(&to_queries)];
                        for indices in &indices {
                            inputs.push(device(indices.clone())?);
                        }
                        inputs.push(device(filled.slice(2, start, end)?)?);
                        inputs.extend(indices.map(|indices| indices.into_tvalue()));
                        let queries =
                            Some((start.to_dim(), end.to_dim())).filter(|_| end - start < s);
                        let op = CudaRelativeBias::new(scale, fill, packed, queries);
                        let output = op.eval(&EvalContext::out_of_plan(), inputs)?;
                        output[0]
                            .to_device_tensor()?
                            .to_host()?
                            .close_enough(&expected.slice(2, start, end)?, Approximation::Close)
                            .with_context(|| format!("{:?}, {op:?}", expected.shape()))?;
                    }
                }
            }
            Ok(())
        })
    }
}
