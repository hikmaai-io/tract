use tract_core::internal::*;
use tract_gpu::turn_handler::DeviceTurnHandler;

/// Evaluates a turn on one CUDA stream, in the arena if the plan has one.
#[derive(Debug, Clone)]
pub struct CudaTurnHandler {
    pub arena: Option<DeviceTurnHandler>,
}

impl TurnStateHandler for CudaTurnHandler {
    fn before_plan_eval(&self, turn: &mut TurnState) -> TractResult<()> {
        self.arena.as_ref().map_or(Ok(()), |arena| arena.before_plan_eval(turn))
    }

    fn after_plan_eval(&self, turn: &mut TurnState) -> TractResult<()> {
        self.arena.as_ref().map_or(Ok(()), |arena| arena.after_plan_eval(turn))
    }

    fn around_plan_eval(&self, turn: &mut dyn FnMut() -> TractResult<()>) -> TractResult<()> {
        crate::with_cuda_stream(|_| turn())
    }
}
