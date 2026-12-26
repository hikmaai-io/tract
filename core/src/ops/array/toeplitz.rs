use crate::internal::*;

/// `[len, len]` matrix whose element `[i, j]` is `input[len + i - j]`: a value per distance between
/// two positions, laid out for every pair of them. The input is `[2 * len]`; its first element
/// stands for the distance `-len`, which no pair has.
#[derive(Debug, Clone, Default, Hash, PartialEq, Eq)]
pub struct Toeplitz;

impl Op for Toeplitz {
    fn name(&self) -> StaticName {
        "Toeplitz".into()
    }

    op_as_typed_op!();
}

impl EvalOp for Toeplitz {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        fn eval_t<T: Datum>(input: &Tensor) -> TractResult<Tensor> {
            let input = input.try_as_plain_ram()?;
            let input = input.as_slice::<T>()?;
            let len = input.len() / 2;
            let rows = (0..len).flat_map(|i| input[i + 1..=len + i].iter().rev().cloned());
            Ok(tract_ndarray::Array2::from_shape_vec((len, len), rows.collect())?.into_tensor())
        }
        let input = args_1!(inputs);
        ensure!(input.rank() == 1 && input.len().is_multiple_of(2));
        let output = dispatch_datum!(eval_t(input.datum_type())(&input))?;
        Ok(tvec!(output.into_tvalue()))
    }
}

impl TypedOp for Toeplitz {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs[0].rank() == 1);
        let (len, rest) = inputs[0].shape[0].maybe_div(&2.to_dim())?;
        ensure!(rest == 1, "{} distances for a square matrix", inputs[0].shape[0]);
        Ok(tvec!(inputs[0].datum_type.fact(&[len.clone(), len])))
    }

    as_op!();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_value_per_distance() -> TractResult<()> {
        for len in 0..4i64 {
            let distances = tensor1(&(-len..len).collect::<Vec<_>>());
            let found =
                Toeplitz.eval(&EvalContext::out_of_plan(), tvec!(distances.into_tvalue()))?;
            let expected: Vec<i64> = (0..len).flat_map(|i| (0..len).map(move |j| i - j)).collect();
            assert_eq!(*found[0], Tensor::from_shape(&[len as usize; 2], &expected)?);
        }
        Ok(())
    }
}
