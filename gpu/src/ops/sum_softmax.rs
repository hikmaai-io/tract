use crate::tensor::{DeviceTensor, DeviceTensorExt};
use derive_new::new;
use tract_core::broadcast::multi_broadcast;
use tract_core::internal::*;

/// The most inputs a sum can have.
pub const MAX_ADDENDS: usize = 3;
pub const MAX_RANK: usize = 4;

/// Where a boolean mask is not `keep`, a value replaces the sum.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SumMask {
    pub keep: bool,
    pub fill: Arc<Tensor>,
}

/// Writes in `output` the softmax over the last axis of the sum of `addends`, taken from left to
/// right in their own type. All the inputs broadcast to the shape of `output`.
pub type DispatchSumSoftmaxFn = fn(
    addends: &[&DeviceTensor],
    mask: Option<(&DeviceTensor, &SumMask)>,
    output: &DeviceTensor,
) -> TractResult<()>;

/// Softmax over the last axis of a sum of tensors, whose elements a boolean mask can replace by a
/// value: the scores of an attention, computed as they are read instead of written by each step.
///
/// The inputs are the addends, then the mask.
#[derive(Clone, new)]
pub struct GpuSumSoftmax {
    pub mask: Option<SumMask>,
    pub backend_name: &'static str,
    pub dispatch: DispatchSumSoftmaxFn,
}

impl std::fmt::Debug for GpuSumSoftmax {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}SumSoftmax(mask: {:?})", self.backend_name, self.mask)
    }
}

impl PartialEq for GpuSumSoftmax {
    fn eq(&self, other: &Self) -> bool {
        self.backend_name == other.backend_name && self.mask == other.mask
    }
}

impl Eq for GpuSumSoftmax {}

impl std::hash::Hash for GpuSumSoftmax {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.backend_name.hash(state);
        self.mask.hash(state);
    }
}

impl Op for GpuSumSoftmax {
    fn name(&self) -> StaticName {
        format!("{}SumSoftmax", self.backend_name).into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(self
            .mask
            .iter()
            .map(|m| format!("{:?} where the mask is {}", m.fill, !m.keep))
            .collect())
    }

    op_as_typed_op!();
}

impl EvalOp for GpuSumSoftmax {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let inputs =
            inputs.iter().map(|i| i.to_device_tensor()).collect::<TractResult<TVec<_>>>()?;
        let shape = multi_broadcast(&inputs.iter().map(|i| i.shape()).collect::<TVec<_>>())?;
        let output =
            crate::turn_handler::make_tensor_for_node(ctx, inputs[0].datum_type(), &shape)?;
        if output.len() > 0 {
            let addends = inputs.len() - self.mask.is_some() as usize;
            let mask = self.mask.as_ref().map(|mask| (inputs[addends], mask));
            (self.dispatch)(&inputs[..addends], mask, &output)?;
        }
        Ok(tvec!(output.into_tensor().into_tvalue()))
    }
}

impl TypedOp for GpuSumSoftmax {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        crate::utils::facts_to_device_facts(inputs, |facts| {
            let addends = facts.len() - self.mask.is_some() as usize;
            ensure!((1..=MAX_ADDENDS).contains(&addends));
            let dt = facts[0].datum_type;
            ensure!(facts[..addends].iter().all(|f| f.datum_type == dt));
            ensure!(facts[addends..].iter().all(|f| f.datum_type == bool::datum_type()));
            let rank = facts[0].rank();
            ensure!(rank <= MAX_RANK && facts.iter().all(|f| f.rank() == rank));
            let shape = multi_broadcast(&facts.iter().map(|f| &*f.shape).collect::<TVec<_>>())?;
            Ok(tvec!(dt.fact(shape)))
        })
    }

    as_op!();
}
