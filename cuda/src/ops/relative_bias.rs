use crate::kernels::relative_bias::dispatch_relative_bias;
use derive_new::new;
use std::ops::Range;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensorExt;

/// Relative position biases of an attention, `[B, H, S, S]`, ready to be its mask: for head `h`,
/// query `i` and key `j`, `scale` times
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
}
impl Eq for CudaRelativeBias {}

impl CudaRelativeBias {
    /// How many of the inputs, the first ones, carry Q and K.
    pub fn qk_inputs(&self) -> usize {
        if self.packed { 1 } else { 2 }
    }

    fn output_shape<D: DimLike>(&self, qk: &[D], tables: &[D]) -> TractResult<TVec<D>> {
        ensure!(qk.len() == 4 && tables.len() == 3);
        let heads = tables[0].to_usize()?;
        ensure!(heads.is_multiple_of(2), "One table per head for the keys, one for the queries");
        let heads = heads / 2;
        ensure!(qk[1] == D::from(if self.packed { 3 * heads } else { heads }));
        ensure!(qk[3] == tables[2]);
        Ok(tvec!(qk[0].clone(), heads.into(), qk[2].clone(), qk[2].clone()))
    }
}

/// The rows of a table of `n` between the first and the last that `indices` read, at least one.
fn rows_read(indices: &[TValue], n: usize) -> TractResult<Range<usize>> {
    let (mut first, mut last) = (n as i64, 0);
    for indices in indices {
        let indices = indices.try_as_plain_ram()?;
        for &index in indices.as_slice::<i64>()?.iter().skip(1) {
            let row = if index < 0 { index + n as i64 } else { index };
            if (0..n as i64).contains(&row) {
                (first, last) = (first.min(row), last.max(row));
            }
        }
    }
    Ok(if first <= last { first as usize..last as usize + 1 } else { 0..n.min(1) })
}

impl Op for CudaRelativeBias {
    fn name(&self) -> StaticName {
        "CudaRelativeBias".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("scale: {}, fill: {}, packed: {}", self.scale, self.fill, self.packed)])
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
        let shape = self.output_shape(qk[0].shape(), tables.shape())?;
        let output =
            tract_gpu::turn_handler::make_tensor_for_node(ctx, qk[0].datum_type(), &shape)?;
        if output.len() > 0 {
            let rows = rows_read(indices, tables.shape()[1])?;
            let qk = match qk {
                [qkv] => tvec!(qkv.window(1, 0..2 * shape[1])?),
                _ => qk.iter().map(|&t| t.clone()).collect(),
            };
            crate::with_cuda_stream(|stream| {
                dispatch_relative_bias(
                    stream,
                    &qk,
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
            let shape = self.output_shape(&facts[0].shape, &facts[self.qk_inputs()].shape)?;
            Ok(tvec!(facts[0].datum_type.fact(shape)))
        })
        .with_context(|| format!("Error while computing facts for {:?}", self.name()))
    }

    as_op!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use tract_gpu::tensor::IntoDevice;

    /// Q and K in every layout the biases take: apart or packed with V, each head on its own or
    /// inside the sequence axis.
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
                        f16::from_f32(if filled[(b * s + i) * s + j] {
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
                    let mut inputs = qk;
                    inputs.push(device(tables.clone())?);
                    let indices = [tensor1(&to_keys), tensor1(&to_queries)];
                    for indices in &indices {
                        inputs.push(device(indices.clone())?);
                    }
                    inputs.push(device(Tensor::from_shape(&[b, 1, s, s], &filled)?)?);
                    inputs.extend(indices.map(|indices| indices.into_tvalue()));
                    let output = CudaRelativeBias::new(scale, fill, packed)
                        .eval(&EvalContext::out_of_plan(), inputs)?;
                    output[0]
                        .to_device_tensor()?
                        .to_host()?
                        .close_enough(&expected, Approximation::Close)
                        .with_context(|| format!("{:?}, packed: {packed}", expected.shape()))?;
                }
            }
            Ok(())
        })
    }
}
