use crate::internal::*;
use crate::ops::cast::Cast;
use crate::ops::nn::{Reduce, Reducer};
use tract_linalg::multithread::par_chunks_mut;
use tract_linalg::routines::sum_bytes;
use tract_num_traits::AsPrimitive;

/// Sums i8 or u8 values as i32 over the consecutive `axes`, which are kept with an extent of one.
///
/// Codegen form of a [`Cast`] to i32 followed by a [`Reduce`] sum, without the i32 copy of the
/// input.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct OptByteSum {
    pub axes: TVec<usize>,
}

impl OptByteSum {
    /// Replaces the sum `op` at `node` if it reads i8 or u8 values cast to i32.
    pub(super) fn fuse(
        op: &Reduce,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        rule_if!(op.reducer == Reducer::Sum);
        rule_if!(!op.axes.is_empty() && op.axes.windows(2).all(|w| w[0] + 1 == w[1]));
        let cast = model.node(node.inputs[0].node);
        rule_if!(cast.op_as::<Cast>().is_some_and(|c| c.to == i32::datum_type()));
        let dt = model.outlet_fact(cast.inputs[0])?.datum_type;
        rule_if!(dt == i8::datum_type() || dt == u8::datum_type());
        TypedModelPatch::replace_single_op(
            model,
            node,
            &cast.inputs,
            OptByteSum { axes: op.axes.clone() },
        )
        .map(Some)
    }

    fn sum(&self, input: &Tensor) -> TractResult<Tensor> {
        match input.datum_type() {
            DatumType::I8 => self.sum_t::<i8>(input),
            DatumType::U8 => self.sum_t::<u8>(input),
            dt => bail!("Expected i8 or u8 values, got {dt:?}"),
        }
    }

    fn sum_t<T: Datum + Copy + AsPrimitive<i16>>(&self, input: &Tensor) -> TractResult<Tensor> {
        let (first, last) = (self.axes[0], self.axes[self.axes.len() - 1]);
        let mut shape: TVec<usize> = input.shape().into();
        let k: usize = shape[first..=last].iter().product();
        let inner: usize = shape[last + 1..].iter().product();
        shape[first..=last].fill(1);
        let mut output = Tensor::zero::<i32>(&shape)?;
        if input.len() == 0 {
            return Ok(output);
        }
        let input = input.try_as_plain_ram()?;
        if inner == 1 {
            let kernel = sum_bytes()?;
            let offset = if T::datum_type() == i8::datum_type() { 128 } else { 0 };
            let bias = (offset as i32).wrapping_mul(k as i32);
            par_chunks_mut(
                output.try_as_plain_ram_mut()?.as_slice_mut::<i32>()?,
                1,
                input.len(),
                |first, sums| {
                    let rows = input.as_bytes()[first * k..].chunks_exact(k);
                    for (sum, row) in sums.iter_mut().zip(rows) {
                        *sum = (kernel(row, offset) as i32).wrapping_sub(bias);
                    }
                    Ok(())
                },
            )?;
            return Ok(output);
        }
        let input = input.as_slice::<T>()?;
        par_chunks_mut(
            output.try_as_plain_ram_mut()?.as_slice_mut::<i32>()?,
            inner,
            input.len(),
            |first, output| {
                let blocks = input[first * k * inner..].chunks_exact(k * inner);
                for (sums, block) in output.chunks_exact_mut(inner).zip(blocks) {
                    add_columns(sums, block);
                }
                Ok(())
            },
        )?;
        Ok(output)
    }
}

/// Adds to `sums` the columns of `block`, whose rows have as many values.
fn add_columns<T: Copy + AsPrimitive<i16>>(sums: &mut [i32], block: &[T]) {
    const LANES: usize = 16;
    // An i16 holds the sum of 128 values of 8 bits.
    for rows in block.chunks(128 * sums.len()) {
        let columns = sums.len();
        for (strip, sums) in sums.chunks_mut(LANES).enumerate() {
            let mut lanes = [0i16; LANES];
            for row in (strip * LANES..rows.len()).step_by(columns) {
                // The lanes past the last column add up values of the next row, that no one reads.
                match rows[row..].first_chunk::<LANES>() {
                    Some(row) => lanes.iter_mut().zip(row).for_each(|(sum, v)| *sum += v.as_()),
                    None => lanes.iter_mut().zip(&rows[row..]).for_each(|(sum, v)| *sum += v.as_()),
                }
            }
            sums.iter_mut().zip(lanes).for_each(|(sum, lane)| *sum += lane as i32);
        }
    }
}

impl Op for OptByteSum {
    fn name(&self) -> StaticName {
        "OptByteSum".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("axes: {:?}", self.axes)])
    }

    op_as_typed_op!();
}

impl EvalOp for OptByteSum {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        Ok(tvec!(self.sum(&input)?.into()))
    }
}

impl TypedOp for OptByteSum {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let mut shape = inputs[0].shape.to_tvec();
        self.axes.iter().for_each(|&axis| shape[axis] = 1.to_dim());
        Ok(tvec!(i32::fact(shape)))
    }

    fn cost(&self, inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        Ok(tvec!((Cost::FMA(i32::datum_type()), inputs[0].shape.volume())))
    }

    as_op!();
}

/// What a product needs of an operand to make up for its zero point: from the i8 or u8 values and
/// their zero point, a single value, computes as i32
///
/// - the sum of the values over `axis`, which is kept with an extent of one, or if `centered` that
///   of the differences between the zero point and the values,
/// - the zero point, of rank `zero_point_rank`.
///
/// The zero point is given `offset` over that of the values.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct OptZeroPointTerms {
    pub axis: usize,
    pub offset: i32,
    pub centered: bool,
    pub zero_point_rank: usize,
}

impl Op for OptZeroPointTerms {
    fn name(&self) -> StaticName {
        "OptZeroPointTerms".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("axis: {} offset: {} centered: {}", self.axis, self.offset, self.centered)])
    }

    op_as_typed_op!();
}

impl EvalOp for OptZeroPointTerms {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (values, zero_point) = args_2!(inputs);
        let zero_point = zero_point.cast_to::<i32>()?;
        let zero_point = zero_point.try_as_plain_ram()?.as_slice::<i32>()?;
        ensure!(zero_point.len() == 1, "Expected a single zero point");
        let zero_point = zero_point[0].wrapping_sub(self.offset);
        let mut sum = OptByteSum { axes: tvec!(self.axis) }.sum(&values)?;
        if self.centered {
            let of_zero_points = zero_point.wrapping_mul(values.shape()[self.axis] as i32);
            for sum in sum.try_as_plain_ram_mut()?.as_slice_mut::<i32>()? {
                *sum = of_zero_points.wrapping_sub(*sum);
            }
        }
        let zero_point = tensor0(zero_point).broadcast_into_rank(self.zero_point_rank)?;
        Ok(tvec!(sum.into(), zero_point.into()))
    }
}

impl TypedOp for OptZeroPointTerms {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs[1].shape.volume().is_one());
        let mut shape = inputs[0].shape.to_tvec();
        shape[self.axis] = 1.to_dim();
        let zero_point = tvec!(1; self.zero_point_rank);
        Ok(tvec!(i32::fact(shape), i32::fact(zero_point)))
    }

    fn cost(&self, inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        Ok(tvec!((Cost::FMA(i32::datum_type()), inputs[0].shape.volume())))
    }

    as_op!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::cast::cast;
    use crate::ops::einsum::EinSum;

    #[test]
    fn sums_bytes_as_the_cast_and_the_reduce() -> TractResult<()> {
        let shape = [3, 5, 130, 7];
        let len = shape.iter().product::<usize>();
        let bytes: Vec<u8> = (0..len).map(|i| if i % 3 == 0 { 255 } else { i as u8 }).collect();
        let unsigned = Tensor::from_shape(&shape, &bytes)?;
        let signed: Vec<i8> = bytes.iter().map(|b| *b as i8).collect();
        let highest = Tensor::from_shape(&shape, &vec![u8::MAX; len])?;
        let lowest = Tensor::from_shape(&shape, &vec![i8::MIN; len])?;
        for input in [unsigned, Tensor::from_shape(&shape, &signed)?, highest, lowest] {
            for axes in [&[3][..], &[2], &[0], &[1, 2], &[2, 3], &[0, 1, 2, 3]] {
                let mut model = TypedModel::default();
                let source = model.add_source("x", input.datum_type().fact(shape))?;
                let wide = model.wire_node("cast", cast(i32::datum_type()), &[source])?;
                let sum = model.wire_node("sum", Reduce::new(axes.into(), Reducer::Sum), &wide)?;
                model.select_output_outlets(&sum)?;
                let expected = Reducer::Sum.reduce(axes, &*input.cast_to::<i32>()?)?;
                let model = model.into_optimized()?;
                assert!(model.nodes.iter().any(|n| n.op_is::<OptByteSum>()), "{axes:?}");
                let found = model.into_runnable()?.run(tvec!(input.clone().into()))?;
                assert_eq!(*found[0], expected, "{axes:?}");
            }
        }
        Ok(())
    }

    /// The product of `a - a0` by `b - b0`, whose zero points are inputs of the model. There is
    /// one row if the output has no axis for them.
    fn check_product(a_dt: DatumType, b_dt: DatumType, expr: &str) -> TractResult<()> {
        let output = expr.split_once("->").unwrap().1;
        let (m, k, n) = (if output.contains('m') { 5 } else { 1 }, 70, 9);
        let mut model = TypedModel::default();
        let inner = model.symbols.sym("K");
        let rows = if m == 1 { 1.to_dim() } else { model.symbols.sym("M").to_dim() };
        let bytes = |dt: DatumType, shape: &[usize], seed: usize| -> TractResult<TValue> {
            let len = shape.iter().product::<usize>();
            let bytes: Vec<u8> = (0..len).map(|i| (i * i * 31 + seed) as u8).collect();
            Ok(unsafe { Tensor::from_raw_dt(dt, shape, &bytes)? }.into_tvalue())
        };
        let inputs = tvec!(
            bytes(a_dt, &[2, m, k], 3)?,
            bytes(b_dt, &[2, k, n], 200)?,
            bytes(a_dt, &[], 77)?,
            bytes(b_dt, &[], 240)?
        );
        let a = model.add_source("a", a_dt.fact(dims!(2, rows, inner)))?;
        let b = model.add_source("b", b_dt.fact(dims!(2, inner, n)))?;
        let a0 = model.add_source("a0", a_dt.scalar_fact())?;
        let b0 = model.add_source("b0", b_dt.scalar_fact())?;
        let bias = model.add_const("bias", tensor0(0i32))?;
        let c0 = model.add_const("c0", tensor0(0i32))?;
        let scale = model.add_const("scale", tensor0(1f32))?;
        let op = EinSum::newq(expr.parse()?, i32::datum_type(), i32::datum_type());
        let c = model.wire_node("c", op, &[a, b, bias, a0, scale, b0, scale, c0, scale])?;
        model.select_output_outlets(&c)?;

        let model = model.into_optimized()?;
        let terms = model.nodes.iter().filter(|n| n.op_is::<OptZeroPointTerms>()).count();
        assert_eq!(terms, 2, "{a_dt:?} {b_dt:?} {expr}");
        let found = model.into_runnable()?.run(inputs.clone())?;
        let found = found[0].try_as_plain_ram()?.as_slice::<i32>()?;

        let wide = |ix: usize| -> TractResult<Vec<i32>> {
            Ok(inputs[ix].cast_to::<i32>()?.try_as_plain_ram()?.as_slice::<i32>()?.to_vec())
        };
        let (a, b, a0, b0) = (wide(0)?, wide(1)?, wide(2)?[0], wide(3)?[0]);
        for (batch, row, col) in tract_itertools::iproduct!(0..2, 0..m, 0..n) {
            let expected: i32 = (0..k)
                .map(|ix| {
                    (a[(batch * m + row) * k + ix] - a0) * (b[(batch * k + ix) * n + col] - b0)
                })
                .sum();
            let at = if output == "bnm" { col * m + row } else { row * n + col };
            assert_eq!(found[batch * m * n + at], expected, "{a_dt:?} {b_dt:?} {expr}");
        }
        Ok(())
    }

    #[test]
    fn makes_up_for_zero_points_given_at_run_time() -> TractResult<()> {
        let types = [i8::datum_type(), u8::datum_type()];
        for (a, b) in tract_itertools::iproduct!(types, types) {
            for output in ["bmn", "bnm", "bn"] {
                check_product(a, b, &format!("bmk,bkn,,,,,,,->{output}"))?;
            }
        }
        Ok(())
    }
}
