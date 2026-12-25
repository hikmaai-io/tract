use crate::tensor::{DeviceTensor, DeviceTensorExt};
use derive_new::new;
use tract_core::internal::*;
use tract_core::ops::array::GatherElements;

/// Axes a backend kernel walks.
pub const MAX_RANK: usize = 6;

/// Reads `data`, for every coordinate of i64 `indices`, at that coordinate with `axis` replaced
/// by the index found there. Negative indices wrap.
pub type DispatchGatherElementsFn = fn(
    axis: usize,
    data: &DeviceTensor,
    indices: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()>;

/// [`GatherElements`] on the device, over plain data and i64 indices.
#[derive(Clone, new)]
pub struct GpuGatherElements {
    pub axis: usize,
    pub backend_name: &'static str,
    pub dispatch: DispatchGatherElementsFn,
}

impl GpuGatherElements {
    /// Whether the storage and the rank of `data` fit the kernels. Its type is up to the backend.
    pub fn is_supported_data(data: &TypedFact) -> bool {
        data.is_plain() && data.rank() <= MAX_RANK
    }
}

impl std::fmt::Debug for GpuGatherElements {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}GatherElements", self.backend_name)
    }
}

impl PartialEq for GpuGatherElements {
    fn eq(&self, other: &Self) -> bool {
        self.backend_name == other.backend_name && self.axis == other.axis
    }
}
impl Eq for GpuGatherElements {}

impl std::hash::Hash for GpuGatherElements {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.backend_name.hash(state);
        self.axis.hash(state);
    }
}

impl Op for GpuGatherElements {
    fn name(&self) -> StaticName {
        format!("{}GatherElements", self.backend_name).into()
    }
    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("axis={}", self.axis)])
    }
    op_as_typed_op!();
}

impl EvalOp for GpuGatherElements {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (data, indices) = args_2!(inputs);
        let data = data.to_device_tensor()?;
        let indices = indices.to_device_tensor()?;
        let output =
            crate::turn_handler::make_tensor_for_node(ctx, data.datum_type(), indices.shape())?;
        if output.len() > 0 {
            (self.dispatch)(self.axis, data, indices, &output)?;
        }
        Ok(tvec!(output.into_tensor().into_tvalue()))
    }
}

impl TypedOp for GpuGatherElements {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        crate::utils::facts_to_device_facts(inputs, |facts| {
            GatherElements::new(self.axis).output_facts(facts)
        })
        .with_context(|| format!("Error while computing facts for {:?}", self.name()))
    }
    as_op!();
}
