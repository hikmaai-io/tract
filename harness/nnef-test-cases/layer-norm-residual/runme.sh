#!/bin/sh

cd `dirname $0`
set -ex

: ${TRACT_RUN:=cargo run -p tract-cli $CARGO_OPTS --}

CHECK="--input-from-npz io.npz --assert-output-bundle io.npz --approx super -q"
$TRACT_RUN --nnef-tract-core . -O run $CHECK

for rt in $TRACT_RUNTIMES
do
    # CUDA folds the casts and the residual adds into its norm kernel.
    case "$rt" in --cuda) assert="--assert-op-count CudaLayerNorm 2 --assert-op-count CudaCast 0 --assert-op-count CudaAdd 0";; *) assert=;; esac
    $TRACT_RUN --nnef-tract-core . $rt run $CHECK $assert
done
