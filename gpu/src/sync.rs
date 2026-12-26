use crate::fact::{DeviceFact, DeviceTypedFactExt};
use crate::tensor::{DeviceTensor, DeviceTensorExt, IntoDevice, LazyHostStorage};
use derive_new::new;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use tract_core::internal::*;
use tract_core::ops::array::CumSum;
use tract_core::ops::binary::TypedBinOp;
use tract_core::ops::cast::Cast;
use tract_core::ops::element_wise::ElementWiseOp;
use tract_core::ops::konst::Const;
use tract_core::ops::source::TypedSource;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceSyncKind {
    ToHost,
    ToDevice,
}

impl fmt::Display for DeviceSyncKind {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

#[derive(Debug, Clone, new, Copy, PartialEq, Eq, Hash)]
pub struct DeviceSync {
    pub kind: DeviceSyncKind,
}

impl Op for DeviceSync {
    fn name(&self) -> StaticName {
        format!("DeviceSync{}", self.kind).into()
    }

    op_as_typed_op!();
}

impl EvalOp for DeviceSync {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        match self.kind {
            DeviceSyncKind::ToHost => {
                let device_tensor = input.to_device_tensor()?;
                match device_tensor {
                    // An owned device tensor of plain layout crosses the
                    // boundary lazily: the result is a host tensor, but the
                    // bytes only come back if someone reads them. A caller that
                    // hands it straight to the next run never pays the
                    // transfer.
                    DeviceTensor::Owned(_) if !device_tensor.is_exotic() => Ok(tvec![
                        LazyHostStorage::new(device_tensor.clone())?.into_tensor().into_tvalue()
                    ]),
                    // A view borrows a buffer whose contents are only good for
                    // the turn, so it cannot outlive it; an exotic tensor comes back as its own
                    // storage -- block-quant weights come back block-quant --
                    // which a lazy host tensor has no way to stand in for.
                    // Both copy out now.
                    _ => {
                        let tensor = device_tensor
                            .to_host()
                            .with_context(|| "Error while syncing device tensor to host")?;
                        Ok(tvec![tensor.into_tvalue()])
                    }
                }
            }
            DeviceSyncKind::ToDevice => {
                if input.as_device_tensor().is_some() {
                    return Ok(tvec![input]);
                }
                // A tensor that came back from a previous run still on device
                // goes straight back in, with no round trip either way. A host
                // reshape relabels the tensor around the same storage, so the
                // host shape wins over the device tensor's.
                if let Some(device) =
                    input.storage_as::<LazyHostStorage>().and_then(|lazy| lazy.device())
                {
                    let device = if device.shape() == input.shape() {
                        device.clone()
                    } else {
                        device.reshaped(input.shape().into())?
                    };
                    return Ok(tvec![device.into_tensor().into()]);
                }
                let device_input = if let Some(t) = input.as_arc_tensor() {
                    Arc::clone(t).into_device()?
                } else {
                    input.into_tensor().into_device()?
                };
                Ok(tvec![device_input.into_tensor().into()])
            }
        }
    }
}

impl TypedOp for DeviceSync {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let input = inputs[0];
        match self.kind {
            DeviceSyncKind::ToHost => {
                let mut typed_fact = input
                    .to_device_fact()
                    .with_context(|| {
                        "Cannot sync to Host a tensor without DeviceFact as metadata in its TypedFact"
                    })?
                    .clone()
                    .into_typed_fact();
                if let Some(konst) = input.konst.clone() {
                    if let Some(dt) = konst.as_device_tensor() {
                        typed_fact.konst = Some(dt.to_host()?);
                    } else {
                        typed_fact.konst = Some(konst);
                    }
                }
                Ok(tvec!(typed_fact))
            }
            DeviceSyncKind::ToDevice => {
                ensure!(
                    input.as_device_fact().is_none(),
                    "Cannot sync to Device a tensor already on Device"
                );
                Ok(tvec![DeviceFact::from_host(input.clone())?.into_exotic_fact()])
            }
        }
    }

    as_op!();
}

/// Map node inputs through the translation mapping, inserting DeviceSync nodes
/// where needed to move tensors to/from the device.
pub fn sync_inputs_if_required(
    model: &mut TypedModel,
    node: &TypedNode,
    mapping: &HashMap<OutletId, OutletId>,
    sync_kind: DeviceSyncKind,
) -> TractResult<TVec<OutletId>> {
    node.inputs
        .iter()
        .enumerate()
        .map(|(i_idx, input)| {
            let direction = match sync_kind {
                DeviceSyncKind::ToHost => "cpu",
                DeviceSyncKind::ToDevice => "device",
            };
            sync_outlet_if_required(
                model,
                format!("{}.to-{direction}-{i_idx}", node.name),
                mapping[input],
                sync_kind,
            )
        })
        .collect()
}

/// Wires on the host an elementwise computation, or a cumulative sum, over i64 or i32 values that
/// are there: positions made from token ids, masks from lengths. These are about as many as the
/// values a device would have to receive instead, and launching an operator costs more than they do.
/// Returns `None` for anything else, a mask given as booleans included.
pub fn wire_index_computation_on_host(
    source: &TypedModel,
    node: &TypedNode,
    target: &mut TypedModel,
    mapping: &HashMap<OutletId, OutletId>,
) -> TractResult<Option<TVec<OutletId>>> {
    let is_elementwise = node.op_is::<TypedBinOp>()
        || node.op_is::<ElementWiseOp>()
        || node.op_is::<Cast>()
        || node.op_is::<CumSum>();
    rule_if!(is_elementwise && node.outputs.len() == 1);
    let is_index = |fact: &TypedFact| {
        fact.is_plain() && matches!(fact.datum_type, DatumType::I64 | DatumType::I32)
    };
    let is_index_or_bool = |fact: &TypedFact| is_index(fact) || fact.datum_type.is::<bool>();
    let output = source.outlet_fact(node.id.into())?;
    rule_if!(is_index_or_bool(output));
    let mut computed = false;
    for input in &node.inputs {
        let fact = source.outlet_fact(*input)?;
        rule_if!(fact.is_plain() && is_index_or_bool(fact));
        if fact.konst.is_none() {
            let on_host = target.outlet_fact(mapping[input])?.as_device_fact().is_none();
            let is_given = target.node(mapping[input].node).op_is::<TypedSource>();
            rule_if!(on_host && (is_index(fact) || !is_given) && fact.shape == output.shape);
            computed = true;
        }
    }
    rule_if!(computed);
    let mut inputs = tvec!();
    for (ix, input) in node.inputs.iter().enumerate() {
        inputs.push(match &source.outlet_fact(*input)?.konst {
            Some(konst) => {
                target.add_const(format!("{}.on_host.{ix}", node.name), konst.clone())?
            }
            None => mapping[input],
        });
    }
    target.wire_node(&node.name, node.op.clone(), &inputs).map(Some)
}

/// Synchronizes one outlet when its fact is on the other side of the device boundary.
/// Constants are transferred during translation; runtime host transfers use `DeviceSync`.
pub fn sync_outlet_if_required(
    model: &mut TypedModel,
    name: impl Into<String>,
    outlet: OutletId,
    sync_kind: DeviceSyncKind,
) -> TractResult<OutletId> {
    let in_fact = model.outlet_fact(outlet)?;
    match sync_kind {
        DeviceSyncKind::ToHost if in_fact.as_device_fact().is_some() => {
            Ok(model.wire_node(name, DeviceSync::new(sync_kind), &[outlet])?[0])
        }
        DeviceSyncKind::ToDevice if in_fact.as_device_fact().is_none() => {
            // A konst fact does not make its producer a Const: a source or CPU op
            // with a zero-volume output carries one and still yields a host tensor.
            if let Some(ref konst) = in_fact.konst
                && konst.as_device_tensor().is_none()
            {
                let device_konst = konst.as_ref().clone().into_device()?.into_tensor();
                let device_fact = DeviceFact::from_host(in_fact.clone())?;
                let op =
                    Const::new_with_exotic_fact(Arc::new(device_konst), Box::new(device_fact))?;
                return Ok(model.wire_node(name, op, &[])?[0]);
            }
            ensure!(
                in_fact.datum_type.is_copy(),
                "Only copy DatumType can be synced to Device: {:?}",
                in_fact.datum_type
            );
            Ok(model.wire_node(name, DeviceSync::new(sync_kind), &[outlet])?[0])
        }
        _ => Ok(outlet),
    }
}

/// For model outputs that are on device, insert DeviceSync nodes to move them back to host.
pub fn sync_model_outputs_if_required(
    src: &TypedModel,
    node: &TypedNode,
    target: &mut TypedModel,
    target_node_outlet_ids: TVec<OutletId>,
) -> TractResult<TVec<OutletId>> {
    let mut outputs = tvec![];
    for (o_idx, o) in target_node_outlet_ids.into_iter().enumerate() {
        let is_src_output = src.outputs.contains(&OutletId::new(node.id, o_idx));
        if target.outlet_fact(o)?.as_device_fact().is_some() && is_src_output {
            let sync_output = target.wire_node(
                format!("{}.to-host-{o_idx}-out", node.name),
                DeviceSync::new(DeviceSyncKind::ToHost),
                &[o],
            )?[0];
            outputs.push(sync_output);
        } else {
            outputs.push(o)
        }
    }
    Ok(outputs)
}
