use crate::internal::*;
use tract_linalg::mmm::{MMMInputValue, PackedMatrixStorage};
use tract_linalg::pack::{PackedI8K4, PackedI8K8};
use tract_ndarray::prelude::*;

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct QSumB {
    pub dt: DatumType,
    pub r: usize,
    pub n: TDim,
    pub k: usize,
}

impl Op for QSumB {
    fn name(&self) -> StaticName {
        "QSumB".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("r:{}, n:{}, k:{}", self.r, self.n, self.k)])
    }

    op_as_typed_op!();
}

impl EvalOp for QSumB {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let n = self.n.eval_to_i64(ctx.symbols)? as usize;
        self.eval(inputs, n)
    }
}

impl TypedOp for QSumB {
    as_op!();

    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let mut shape: TVec<TDim> = inputs[0].shape.to_tvec();
        shape.push(self.n.to_dim());
        Ok(tvec!(i32::fact(shape)))
    }
}

impl QSumB {
    fn eval(&self, inputs: TVec<TValue>, n: usize) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let storage = input
            .try_storage_as::<PackedMatrixStorage>()
            .context("Expected PackedMatrixStorage")?;
        let batch_shape = storage.batch_shape();
        let mut shape: TVec<usize> = batch_shape.into();
        shape.push(n);
        let mut output = ArrayD::<i32>::zeros(&*shape);
        for b in 0..batch_shape[0] {
            let mut output_view = output.index_axis_mut(Axis(0), b);
            for g in 0..batch_shape[1] {
                let mut output_view = output_view.index_axis_mut(Axis(0), g);
                let output_slice = output_view.as_slice_mut().unwrap();
                let payload = storage.value_at(&[b, g]);
                match self.dt.unquantized() {
                    DatumType::I8 => self.eval_t::<i8>(payload, output_slice)?,
                    DatumType::U8 => self.eval_t::<u8>(payload, output_slice)?,
                    dt => bail!("Unsupported input type in quantized operation ({:?})", dt),
                }
            }
        }
        Ok(tvec!(output.into_tvalue()))
    }

    fn eval_t<T: Datum + tract_num_traits::AsPrimitive<i32>>(
        &self,
        input: &dyn MMMInputValue,
        output: &mut [i32],
    ) -> TractResult<()> {
        let (r, k, n) = (input.format().r(), input.k(), input.mn());
        // PackedI8K4 and PackedI8K8 are packed by groups of 4 and 8 K, PackedFormat of one.
        let (group, tail, offset_as_u8) =
            if let Some(k4) = input.format().downcast_ref::<PackedI8K4>() {
                (4, k4.tail, k4.offset_as_u8)
            } else if let Some(k8) = input.format().downcast_ref::<PackedI8K8>() {
                (8, k8.tail, false)
            } else {
                (1, r, false)
            };
        let panels = n.divceil(r);
        for ipanel in 0..panels {
            let len = r.min(n - r * ipanel);
            let lanes = len.next_multiple_of(tail);
            let panel_len = lanes * k.next_multiple_of(group);
            let panel = input.panel_bytes(ipanel, None)?;
            let panel: &[T] = unsafe { std::slice::from_raw_parts(panel as *const T, panel_len) };
            let mut vec = vec![0i32; lanes];
            if offset_as_u8 {
                let panel =
                    unsafe { std::slice::from_raw_parts(panel.as_ptr() as *const u8, panel_len) };
                sum_groups::<u8, 4>(panel, k, &mut vec);
                vec.iter_mut().for_each(|sum| *sum -= 128 * k as i32);
            } else {
                match group {
                    4 => sum_groups::<T, 4>(panel, k, &mut vec),
                    8 => sum_groups::<T, 8>(panel, k, &mut vec),
                    _ => sum_groups::<T, 1>(panel, k, &mut vec),
                }
            }
            output[r * ipanel..][..len].copy_from_slice(&vec[..len]);
        }
        Ok(())
    }
}

/// Adds to each of `sums` the `k` values of its lane, in a panel packed by groups of `G` K: element
/// (ik, lane) is at `(ik/G)*r*G + lane*G + ik%G`.
fn sum_groups<T: Datum + tract_num_traits::AsPrimitive<i32>, const G: usize>(
    panel: &[T],
    k: usize,
    sums: &mut [i32],
) {
    let r = sums.len();
    for ik in 0..k {
        let row = &panel[ik / G * r * G + ik % G..];
        for (lane, sum) in sums.iter_mut().enumerate() {
            *sum += row[lane * G].as_();
        }
    }
}
