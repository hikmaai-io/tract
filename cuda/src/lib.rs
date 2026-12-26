mod context;
pub mod kernels;
pub mod ops;
mod rewrite_rules;
mod tensor;
mod transform;
mod turn_handler;
pub mod utils;

pub use context::with_cuda_stream;
use tract_core::internal::*;
use tract_core::transform::ModelTransform;
use tract_gpu::device::DeviceContext;
pub use transform::CudaTransform;
pub use turn_handler::CudaTurnHandler;

use crate::utils::ensure_cuda_runtime_dependencies;
const GGML_Q_ROW_PADDING: usize = 512;

#[derive(Debug)]
struct CudaRuntime;

impl Runtime for CudaRuntime {
    fn name(&self) -> StaticName {
        "cuda".into()
    }

    fn prepare_with_options(
        &self,
        model: TypedModel,
        options: &RunOptions,
    ) -> TractResult<Box<dyn Runnable>> {
        ensure_cuda_runtime_dependencies("cuda runtime supported dependencies not found.")?;
        with_cuda_stream(|_| self.prepare_on_stream(model, options))
    }

    fn check(&self) -> TractResult<()> {
        ensure_cuda_runtime_dependencies("cuda runtime supported dependencies not found.")
    }
}

impl CudaRuntime {
    fn prepare_on_stream(
        &self,
        mut model: TypedModel,
        options: &RunOptions,
    ) -> TractResult<Box<dyn Runnable>> {
        CudaTransform.transform(&mut model)?;
        model.optimize()?;

        let options = RunOptions { skip_order_opt_ram: true, ..options.clone() };

        let mut runnable = TypedSimplePlan::build(model, &options)?;
        let arena = tract_gpu::turn_handler::DeviceTurnHandler::for_plan(
            &runnable,
            options.memory_sizing_hints.as_ref(),
        )?;
        runnable = runnable.with_turn_handler(CudaTurnHandler::new(arena));

        // Constants are uploaded to the device here via async copies. Event tracking is disabled,
        // so nothing else orders those uploads before the streams that later read the constants;
        // drain them now to establish that order.
        context::cuda_context().synchronize()?;

        runnable.register_metrics();
        Ok(Box::new(Arc::new(runnable)))
    }
}

register_runtime!(CudaRuntime = CudaRuntime);
