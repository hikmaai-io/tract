#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

CHECK="--input-from-npz io.npz --assert-output-bundle io.npz --approx super -q"
$TRACT_RUN --nnef-tract-core --nnef-tract-transformers . -O run $CHECK

for rt in $TRACT_RUNTIMES
do
    # CUDA projects Q, K and V in one GEMM, K and V alone where Q reads other activations, and its
    # attention reads and writes the heads in place.
    case "$rt" in --cuda) assert="--assert-op-count CudaGgmlGemm 5 --assert-op-count CudaFlashAttention 2 --assert-op-count GpuMoveAxis 0";; *) assert=;; esac
    $TRACT_RUN --nnef-tract-core --nnef-tract-transformers . $rt run $CHECK $assert
done
