#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

CHECK="--input-from-npz io.npz --assert-output-bundle io.npz --approx super -q"
$TRACT_RUN --nnef-tract-core . -O run $CHECK
$TRACT_RUN --nnef-tract-core . -t transformers_detect_all -O run $CHECK

for rt in $TRACT_RUNTIMES
do
    # CUDA fuses the attention, and scores the queries and the keys against both tables in one GEMM.
    case "$rt" in --cuda) assert="--assert-op-count CudaGgmlGemm 2 --assert-op-count CudaRelativeBias 1 --assert-op-count CudaFlashAttention 1 --assert-op-count GpuTile 0 --assert-op-count CudaGatherElements 0";; *) assert=;; esac
    # The positions are the same constants for every run once the length is known.
    for set in "" "--set S=70"
    do
        $TRACT_RUN --nnef-tract-core . $set -t transformers_detect_all $rt run $CHECK $assert
    done
done
