# x86_64 int8 GEMM kernels

This note documents the int8 (i32-accumulator) matrix-multiply kernel family for
x86_64, for maintainers touching `linalg/src/x86_64/mmm.rs` (Rust
registration + dispatch) and `linalg/x86_64/fma/*.S.j2` (assembly templates).

The kernels form a throughput cascade from the portable AVX2 emulation up to
Intel AMX, with AVX-512-VNNI in between. The right kernel is chosen at runtime
from CPUID + (for selection among ties) the einsum kernel scorer.

## Kernel family

| Kernel | ISA | Tile M×N | Matmul instr | A packing | B packing | Build gate |
|---|---|---|---|---|---|---|
| `avx2_mmm_i32_8x8` | AVX2 | 8×8 (ymm) | exact `vpmaddwd` on even/odd k | `PackedI8K4(8)` | `PackedI8K4(8)` | always |
| `avx512vnni_mmm_i32_8x8` | AVX-512-VNNI | 8×8 (ymm) | `vpdpbusd` | `PackedI8K4(8)` | `PackedI8K4(8)` | always |
| `avx512vnni_mmm_i32_16x16` | AVX-512-VNNI | 16×16 (zmm) | `vpdpbusd` ×16 rows | `PackedI8K4(16)` | `PackedI8K4(16)+128` | always* |
| `avx512vnni_mmm_i32_32x12` | AVX-512-VNNI | 32×12 (zmm) | `vpdpbusd` ×24 | `PackedI8K4(32)` | `PackedI8K4(12)+128` | always* |
| `avxvnni_mmm_i32_8x8` | AVX-VNNI (VEX) | 8×8 (ymm) | `{vex} vpdpbusd` | `PackedI8K4(8)` | `PackedI8K4(8)` | `tract_avxvnni` |
| `avx512amx_mmm_i32_8x8` | AMX-INT8 | 8×8 | `tdpbssd` | `PackedAmxA(8)` | `PackedI8K4(8)/K64` | `tract_amx_int8` |
| `avx512amx_mmm_i32_16x16` | AMX-INT8 | 16×16 | `tdpbssd` (16384 MACs) | `PackedAmxA(16)` | `PackedI8K4(16)/K64` | `tract_amx_int8` |
| `avx512amx_mmm_i32_32x32` | AMX-INT8 | 32×32 | `tdpbssd` ×4 | `PackedAmxA(32)` | `PackedI8K4(32)/K64` | `tract_amx_int8` |
| `avx512amx_mmm_f32_16x16` (f32) | AMX-BF16 | 16×16 | `tdpbf16ps` | `PackedAmxBf16A(16)` | `PackedBf16K2(16)` | `tract_amx_bf16` |

The three AVX-512-VNNI kernels and the AVX2 one are always compiled (their
mnemonics are in every supported binutils); the AMX and AVX-VNNI kernels are
behind assembler-probe cfgs (see below).

\* The zmm kernels are compiled whenever VNNI is, but only
preferred at runtime on AMD and on cores with **two** 512-bit FMA units
(`fma_width::wide_vnni_tile_pays()`). On single-512-FMA client cores (Ice
Lake-U / Tiger Lake / Rocket Lake) the wide zmm tile has no throughput
advantage over the 8×8 ymm kernel and only adds overhead, so those cores use
the 8×8 kernel exclusively. See **Dispatch** below.

## The u8×s8 `+128` bias trick (VNNI / AVX-VNNI)

`vpdpbusd` is **u8 × s8** (unsigned first operand). To compute the s8×s8 product
we need, one operand is offset by `+128`, which makes it u8 in `[0,255]`, and the
resulting bias, `128 *` the sums of the other operand, is removed after the K loop.
The sums are accumulated during the loop with a `vpdpbusd` against an all-`0x01` u8
vector.

- **8×8 (ymm)** accumulators are *column-major* (`ymm{n}` = column n). The kernel
  offsets A itself (modular `vpaddb`), and the per-column bias
  `128 * sum_k(B[n])` is splatted back with `vpermd`.
- **16×16 (zmm)** accumulators are *row-major* (`zmm{m}` = row m, 16 columns in
  the 16 lanes). B is offset when it is packed, so that the loop is one `vpdpbusd`
  per row, which reads the 4 K-bytes of A as an embedded broadcast. The bias is
  `128 * sum_k(A[m])`, one value per row.
  On a border tile with up to 12 live columns the VNNI kernel swaps the operands: the lanes
  hold the 16 rows, each live column has its accumulator, and their transpose is added to the
  row-major ones. It then issues one `vpdpbusd` per live column, plus one for the sums of A.
- **32×12 (zmm)** accumulators are *column-major* (`zmm{2n}`, `zmm{2n+1}` = the two halves of
  column n). B is offset when it is packed and its 4 K-bytes are broadcast once for the two
  halves: a K=4 step has 14 loads for 26 `vpdpbusd`, where the 16×16 has 17 for 17. Some cores
  sustain close to two 512-bit `vpdpbusd` a cycle but not two loads (Ice Lake-SP). The bias is
  `128 * sum_k(A[m])`, in two more accumulators. A border tile computes its live columns only.

AMX `tdpbssd` is **s8 × s8**, so the AMX int8 kernels need no `+128` trick; their
i32 accumulators are bit-identical to the AVX2 / VNNI reference.

The **32×32** AMX kernel accumulates in four tiles, for two of A and two of B: a `tdpbssd` takes
one tile load, where the 16×16 takes two. Its 1024 accumulators do not fit the zmm registers, so
`avx512amx_product_i32_32x32` leaves the product in memory and the 16×16 kernel computes the other
steps, one 16×16 quarter at a time (`amx_32x32.rs`). A border tile with up to 16 live columns loads
one tile of B only.

## Packing formats (see `linalg/src/frame/pack.rs`)

- **`PackedI8K4(r)`** — K=4-inner. Per K=4 block, `r` elements × 4 K-bytes (= `4r`
  bytes); element `e` sits at byte offset `e*4` holding `[e, 4kb..4kb+3]`. K is
  zero-padded to a multiple of 4, so kernels read `ceil(k/4)` full blocks safely.
  `/K64` pads it to a multiple of 64, what an AMX tile load reads.
- **`PackedAmxA(r)`** — AMX A layout: per panel of `r` M-rows, one tile after the
  other, each 64 contiguous K-bytes of every row, K padded to a multiple of 64 (one
  `tdpbssd` step consumes 64 K-bytes). Tile loads read the weights in sequence. A panel of
  more than 16 rows is a sequence of blocks of 16, laid out like panels of 16.
- **`PackedAmxBf16A` / `PackedBf16K2`** — f32 inputs truncated to bf16 at pack
  time (round-to-nearest-even, matching `VCVTNEPS2BF16`) for the AMX-BF16 f32 path,
  K padded to a multiple of 32.

## Build-time cfg gating (`linalg/build.rs`)

Some mnemonics are too new for old toolchains, so each is guarded by an
**assembler probe** that tries to compile a tiny dummy `.S`. The probe sets a cfg
that gates *both* compiling the kernel template and referencing its Rust symbol:

| cfg | enables | requires |
|---|---|---|
| `tract_amx_int8` | AMX int8 kernels (`tdpbssd`) | gas ≥ 2.34 |
| `tract_amx_bf16` | AMX bf16 kernel (`tdpbf16ps`) | gas ≥ 2.34 |
| `tract_avxvnni` | AVX-VNNI ymm kernel (`{vex}` prefix) | binutils ≥ 2.36 |

Kernel `.S.j2` templates are sorted by filename prefix in `build.rs`:
`avx512amx_*_i32_*` and `*_f32_*` are pulled into their own gated compiles;
`avxvnni_*` likewise; everything else (including `avx512vnni_*`) stays in the
generic `-mfma` bulk compile. **A new `avx512vnni_*` kernel needs no `build.rs`
change** — but note that adding a brand-new template file may not trigger a
`build.rs` re-run on an incremental build (it emits per-file `rerun-if-changed`),
so `touch linalg/build.rs` after creating one.

These cfgs reflect **assembler** capability, not the host CPU. A kernel can be
*compiled* (assembler supports the mnemonic) yet never *run* (CPU lacks the
feature) — which matters for tests (below).

## Dispatch

`plug()` installs kernels in nested feature order, richest ISA last:

```
avx2 → [avxvnni] → fma → avx512f → avx512vnni → [amx_int8]      (int8 path)
                                  → [amx_bf16 overlay]           (f32 path)
```

Each `plug_*` pushes kernels into `ops.mmm_impls` and may set the explicit int8
picker `ops.qmmm_i32`. Because later plugs overwrite `qmmm_i32`, the best
available ISA wins. The pickers are **shape-adaptive**: the largest tile that M and N
both fill is the throughput champion; the 8×8 kernel has
lower per-call setup and wins on small problems. (AMX additionally requires
K ≥ 64; VNNI has no K gate since one `vpdpbusd` step is just 4 K-bytes.)

**FMA-port gate (VNNI).** The zmm 16×16 kernel does 2× the work per inner
iteration, but that only becomes 2× *throughput* on cores with **two** 512-bit
FMA ports — Cascade Lake / Cooper Lake / Ice Lake-SP and later Xeons. On a
single-512-FMA client core, one 512-bit `vpdpbusd`/cycle equals two 256-bit
`vpdpbusd`/cycle in MAC/s, so the wider tile is pure overhead and *regresses*
real matmuls (measured: int8 LLM/TDNN prefill −4…−11% on an i9-11900KB). So
the `qmmm_i32` picker names the 16×16 kernel, and the einsum scorer prefers it to
the 8×8, only when `wide_vnni_tile_pays()` is true. On AMD it is, whatever the width of the units: the zmm kernel spends half the
instructions on the same MACs. The other single-FMA cores keep `main`'s always-8×8 behaviour.

Off AMD, `wide_vnni_tile_pays()` knows the Intel models whose parts all have the same number of
ports by their CPUID signature, and **measures** the others: Cascade Lake and Sapphire/Emerald
Rapids, with 1-FMA SKUs (Bronze, and Silver of the first) next to 2-FMA ones, Ice Lake-D and
unknown future parts. At first use it times a tight, dependency-free `vpdpbusd` loop at both
widths, in short alternating windows, and compares the MAC/s of the fastest window of each
(`mac_ratio = 2·t_ymm/t_zmm`, ≈2 on dual-FMA, ≲1 on single-FMA, split at 1.4). A single port is
believed only when 32 rounds of 16 pairs of windows agree: a busy core must get the verdict of
an idle one, and to run a dual-FMA core on the 8×8 costs far more than the opposite. ~0.2 ms
with two ports, ~10 ms with one, memoised once. `TRACT_AVX512_FMA_UNITS=1|2` decides instead
(reproducible benchmarking). The AMX kernels need no such gate: their products do not run on the
FMA ports.

For paths that don't go through `qmmm_i32` (symbolic / unknown shapes via the
einsum kernel scorer), selection among equal-quality kernels uses
`-quality_cost*1000 + boost`. All `ManuallyOptimized` kernels tie on quality, so
`boost` breaks the tie:

| Kernel | boost |
|---|---|
| `avx512amx_mmm_i32_16x16`, `avx512amx_mmm_f32_16x16` | 100 |
| `avx512vnni_mmm_i32_32x12` | 51 |
| `avx512vnni_mmm_i32_16x16` | 50 |
| all 8×8 kernels | 0 |

So for unknown shapes: AMX 16×16 ≻ VNNI 32×12 ≻ VNNI 16×16 ≻ {VNNI/AMX 8×8}. When AMX is
absent, VNNI 32×12 is the int8 champion **on dual-FMA cores and on AMD** — on other single-FMA
cores its boost is negative and the scorer falls back to the 8×8 kernel.

## Testing and a cautionary tale

`MMMExternKernel!` auto-generates a `#[cfg(test)] mod test_<kernel>` with
packed-packed (per packing), fused-op frame, quant-rounding, store, and proptest
coverage. The harness **skips a kernel when `ker.is_supported_here()` is false**
(runtime CPUID). Consequently **AMX kernel tests only run on AMX hardware.**

The usual dev/CI host is Cascade Lake-class (AVX-512-VNNI, no AMX), so the AMX
tests are skipped there. That let a swapped-operand bug in the AMX 16×16 `sub`
fused-op handlers (`scalar_sub` / `per_row_sub` / `per_col_sub` and their
`_flipped` twins computed `acc - operand` instead of the correct `operand - acc`)
go unnoticed — until `avx512vnni_mmm_i32_16x16`, which **reuses the same zmm
row-major epilogue** and *does* run on VNNI hardware, exposed it (negated
results). Takeaway: a VNNI kernel that shares an AMX kernel's epilogue effectively
becomes the on-hardware test for that shared epilogue. The convention for the
non-commutative `sub` lives in `linalg/x86_64/fma/fma_mmm_ymm_ops.j2`
(`scalar` / `per_row` / `per_col` macros, `flipped` flag).

## Possible follow-ups

- A dispatch integration test asserting `qmmm_i32` selects the 16×16 kernel for
  large M,N and the 8×8 for small (no precedent for kernel-selection asserts
  in-tree yet; would need a small helper to read back the chosen `MatMatMul`).
- On Sapphire Rapids+ hardware: validate the AMX `sub` fix end-to-end, benchmark
  the AMX kernels, and re-check the 16×16/8×8 crossover and the `boost` values.
- A wider AVX-512-BF16 (`vdpbf16ps`) f32 kernel for Cooper Lake-class cores, and
  a Q4_0/Q8_0 → s8 packer feeding the AMX/VNNI 16×16 path directly.
