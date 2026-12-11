# Automatic double-single arithmetic for JAX — PASC27 artifact

This repository holds the code, the job scripts and the measured results
behind the PASC27 paper. It contains a StableHLO compiler pass that rewrites
the FP64 operations of an unmodified JAX program into double-single (DS)
arithmetic: each value is an unevaluated sum of two FP32 values, which gives
close to FP64 accuracy using only FP32 arithmetic. The pass is loaded through
a PJRT proxy plugin, so the user's program does not change.

Every number in the paper comes from the frozen build described in
[FREEZE.md](FREEZE.md) (tag `pasc27-freeze2`, development commit `5e1a866`).
The code here is that commit's code, byte for byte apart from the license
line in two table headers; see
[What this artifact contains](#what-this-artifact-contains).

## Quick start: the pass on your own program

You need an NVIDIA GPU, a CUDA 13 driver and Apptainer (or Singularity). From
the repository root:

```bash
# Container with the toolchain (pinned by digest), made writable for the build
apptainer build --sandbox ds-sandbox \
    docker://rcast915/ds-experiment@sha256:c15f74db18d915b4a1f0506269ecfa6bd1ce7c209d7c0fc20f0e9aad158ac7b1
apptainer exec --nv --writable --bind "$PWD":/src/ds_experiment ds-sandbox bash

# Inside the container: build the plugin and kernels, then the pass
cd /src/ds_experiment
bash ds_setup.sh
cmake -GNinja -S stablehlo_pass -B stablehlo_pass/build -DCMAKE_CXX_FLAGS="-fno-rtti"
ninja -C stablehlo_pass/build

# Run any FP64 JAX program through the pass
export PJRT_NAMES_AND_LIBRARY_PATHS=cuda:$PWD/pjrt_plugin/build/libds_pjrt_plugin.so
export JAX_ENABLE_X64=1
DS_STRICT=1 python3 your_program.py     # DS; aborts if any op would fall back
DS_BYPASS=1 python3 your_program.py     # native FP64 through the same plugin
```

[Environment flags](#environment-flags) lists the other switches, such as the
matmul backend.

## Where each result in the paper comes from

Job scripts run inside the container as described under
[Reproducing the paper's measurements](#reproducing-the-papers-measurements).
"Frozen run" means `tests/run_frozen.sh`; its sections are listed there.

| paper | job script (section) | results file(s) |
|---|---|---|
| Per-operation accuracy table (max. relative error against the exact result) | `tests/run_ops_binned.sh` | `results/h100/ops_binned_*_66616.txt`; Blackwell, unbinned: `results/blackwell_g7e/exactref_*-2331.txt` (`tests/run_exact_ref.sh`) |
| `erf` and `erfc` accuracy (text) | frozen run (`accuracy`, `check_fallback.py`) | `results/*/frozen_*.txt` |
| XLA's FP32 divide and sqrt not correctly rounded (29.7% and 16.9% off by one ulp) | `tests/check_f32_div.py` | `results/h100/development/ds_64817.out` (development run, before the freeze; section "native f32 divide and sqrt vs correctly rounded") |
| Matmul table (Blackwell) and Figure 2 | frozen run (`emu`); L40S 12288/16384 from a separate `emu` run | `results/blackwell_g7e/frozen_*-2109.txt`, `results/l40s/frozen_*-0417.txt` and `frozen_*-1129-2219.txt`, H100 `results/h100/frozen_*_65170.txt`; plot data `results/figures/fig2_matmul_speedup.csv` |
| Rectangular crossovers behind the backend rule | `tests/run_gauss.sh` (gram and final sections) | `results/blackwell_g7e/gauss_*-2302.txt` |
| Four FP32 sub-matmuls are only FP32-accurate (8.1e-7 at 2048²) | `tests/diag_f64_matmul.py` | `results/h100/development/NVIDIA-H100-80GB-HBM3_h100-kernel.txt` (development run, before the freeze; table "4-GEMM hi", row 2048) |
| XLA's own cuBLAS path does not emulate | `tests/run_xla_emu_frozen.sh` | `results/h100/xla_emu_frozen_*_67287.txt`, `results/blackwell_g7e/xla_emu_frozen_*-2315.txt` |
| Black-Scholes table, bytes per option | frozen run (`bs`) | `results/*/frozen_*.txt`; errors against a 50-digit reference: `results/*/exactref_*.txt`. The 52 bytes for one fused kernel is from development analysis; not in this artifact |
| Executed FP64/FP32 instructions (165 vs 11 per option; 99 vs 0.04 per entry) | frozen run (`gate`, Nsight Compute) | Blackwell: `results/blackwell_stravinsky/frozen_*-1854.txt`; H100: `results/h100/gate_*_65170.txt` |
| Purification table | frozen run (`purif`) | `results/blackwell_g7e/frozen_*-2109.txt` (also H100 and L40S) |
| Figure 3 and the sparse-input slowdowns (12.4×, 3.8×, 1.8×) | `tests/run_probe_emu.sh` | `results/blackwell_g7e/probe_emu_*-2315.txt`, `results/l40s/probe_emu_*-1129-1943.txt`, `results/h100/probe_emu_*_67297.txt`; plot data `results/figures/fig3_probe_per_iterate.csv` |
| Gaussian-kernel accuracy and timing tables | frozen run (`gauss`) | `results/blackwell_g7e/frozen_*-2109.txt` (also H100 and L40S) |
| Compile time | `tests/run_compile_time.sh` | `results/blackwell_g7e/compile_time_*_manual.txt` (autotuning on) and `_noat.txt` (off); `results/h100/compile_time_*_67576.txt` (on) and `_67889.txt` (off) |
| Composites must become calls (`erf` falls back to FP64 otherwise) | `experiments/no_composite.patch`, then `tests/check_fallback.py` | `results/h100/nocomposite_*_67299.txt` |

## Requirements

- An NVIDIA GPU with a driver that supports CUDA 13 (measured: 595.71.05,
  595.91.07, 610.43.02).
- Apptainer (or Singularity). The submit scripts pull the image by digest:
  `docker://rcast915/ds-experiment@sha256:c15f74db18d915b4a1f0506269ecfa6bd1ce7c209d7c0fc20f0e9aad158ac7b1`.
  `Dockerfile` rebuilds it (about an hour).
- For the instruction counts in the gate: Nsight Compute with access to GPU
  performance counters. Cloud instances often deny it (`ERR_NVGPUCTRPERM`).
  Those steps then fail and the rest of the gate still runs.

## Reproducing the paper's measurements

Every job builds the pass inside the container (first ~5 minutes), runs one
script from `tests/`, and writes `results/<kind>_<gpu>_<label>.txt` plus a GPU
log (`*_gpulog.csv`, `*_gpuprocs.csv`) for clock, power and throttling, and
for other processes on the GPU.

```bash
mkdir -p logs/output logs/error

# Slurm cluster:
DS_JOB_SCRIPT=tests/run_frozen.sh sbatch --account=<account> \
    --partition=<gpu-partition> --gres=gpu:1 --time=4:00:00 submit_apptainer.sh

# GPU server without a scheduler (one job at a time):
DS_JOB_SCRIPT=tests/run_frozen.sh setsid nohup bash submit_blackwell.sh \
    > logs/output/frozen.out 2>&1 < /dev/null &
```

`tests/run_frozen.sh` runs the same list on every GPU. `FROZEN_SECTIONS` picks
a subset (default: all, in this order):

| section | what it measures |
|---|---|
| `gate` | versions, test suites, strict mode (no fallback), bypass baseline vs plain JAX, op coverage, Nsight FP64/FFMA instruction counts |
| `purif` | density-matrix purification: FP64, DS kernel, DS auto, DS with native matmul, DS + emulation, emulation alone, FP32 |
| `accuracy` | math functions vs an exact reference, per-op FP64 diagnostics, multiply/divide range sweep to FLT_MAX |
| `bs` | Black-Scholes FP64 / DS / FP32 at 1K–16M, and rotated-order timing with bytes per option at 16M and 64M |
| `gauss` | Gaussian-kernel workload: accuracy on clustered points; n = 16384 with m = 64 and m = 4096 |
| `emu` | matmul backend sweep (native, XLA-cuBLAS, DS kernel, emulation default/eager, plain cuBLAS) |
| `fma` | FMA-cost stand-in for two_prod, with op counts |

The Blackwell run also set
`DS_EMU_SIZES="512 1024 1536 2048 3072 4096 8192 12288 16384"` and
`DS_VARIANT_SIZES="1048576,16777216,67108864"`. The L40S rows at 12288 and
16384 come from a separate run, `FROZEN_SECTIONS=emu DS_EMU_SIZES="12288 16384"`.

The other measurements have their own job scripts, passed the same way
through `DS_JOB_SCRIPT`:

| job script | measures |
|---|---|
| `tests/run_gauss.sh` with `GAUSS_SECTIONS="gram final" GAUSS_GRAM_N="2048 4096 8192" GAUSS_GRAM_D="16 64 128 256" GAUSS_FINAL_N="8192 16384" GAUSS_FINAL_M="64 128 256 512 1024 2048"` | rectangular crossovers between the DS kernel and emulation |
| `tests/run_exact_ref.sh` | per-op errors and Black-Scholes (1K, 64K, 1M) against a 50-digit reference |
| `tests/run_ops_binned.sh` | the same per-op errors, binned by result magnitude |
| `tests/run_probe_emu.sh` | cuBLAS emulation time and workspace on purification iterates and sparse/structured matrices |
| `tests/run_xla_emu_frozen.sh` | whether stock XLA reaches cuBLAS FP64 emulation on its own |
| `tests/run_blackwell_remaining.sh` | the previous two in one job |
| `tests/run_purif_eager.sh` | purification with cuBLAS's eager emulation strategy |
| `tests/run_compile_time.sh` | compile time, native vs DS, for Black-Scholes 16M and purification 4096: a fresh process per compile with caches off, and the pass timed alone on the plugin's captured input. The autotuning-off runs add `XLA_FLAGS=--xla_gpu_autotune_level=0 COMPILE_REPS=3` |

**No-composite experiment.** Apply `experiments/no_composite.patch` (it drops
`stablehlo-legalize-composite-to-call` from the pipeline) and run
`tests/check_fallback.py` with `DS_WARN_UNSUPPORTED=1`. The unhandled
`stablehlo.composite` then falls back to native FP64 like any unsupported op.

Each results file starts with its own metadata (GPU, driver, commit, image,
uncommitted changes). The frozen runs name development commit `5e1a866` and
tag `pasc27-freeze2`; the later measurement jobs name the development commit
that added their script (pass code unchanged). A run from this repository
names this repository's commit and tag instead; it runs the same code.

## Results in this artifact

| folder | system | contents |
|---|---|---|
| `results/blackwell_g7e/` | RTX PRO 6000 Blackwell Server Edition, AWS g7e.2xlarge, dedicated GPU | **source of every Blackwell timing.** Frozen run with gate; Gaussian crossovers; exact reference; emulation and XLA probes; eager purification; compile time with autotuning on (`compile_time_…_manual.txt`) and off (`compile_time_…_noat.txt`; the log's first line records `XLA_FLAGS`); host description (`host/`) and job logs (`logs/`) |
| `results/blackwell_stravinsky/` | the same GPU model on a shared workstation | frozen runs of 24 Nov: `1854` (gate + purification; **source of the Blackwell instruction counts**, since the AWS instance denies counter access), `1946` and its repeat `2049` (other sections). Timings are superseded by the G7e: this host adds ~0.5–0.9 ms to every call |
| `results/l40s/` | L40S 48 GB, AWS g6e.2xlarge | frozen run with gate (no Nsight: no counter access); matmul sweep at 12288 and 16384 (`frozen_…_1129-2219.txt`); emulation probe per purification iterate (`probe_emu_…_1129-1943.txt`); host description, job logs |
| `results/h100/` | H100 80GB HBM3 (control: fast FP64), Slurm cluster | frozen run (job 65170) with its gate folder; exact reference (66611); binned per-op (66616); emulation probe (66612, 66619 with sparsity cases, 67297 with workspace per matrix); eager purification (66615); XLA emulation probe (67287); no-composite experiment (67299); compile time with autotuning on (67576) and off (67889; `XLA_FLAGS` was set at submission and is not printed in the file); `development/`: two development runs from before the freeze that the paper cites (see below) |
| `results/figures/` | — | data behind Figure 2 (`fig2_matmul_speedup.csv`: matmul backends vs native FP64, Blackwell and L40S) and Figure 3 (`fig3_probe_per_iterate.csv`: one emulated product per purification iterate, all three GPUs). `tests/make_figure_data.py` regenerates both from the results files; each row names its source file |

Notes on reading the results:
- **Emulation actually ran** only when the emulated matmul's error stays at
  ~6–7e-16 at every size while native DGEMM's grows. If the `emu` error equals
  native's, cuBLAS declined and ran plain DGEMM. On the H100 the default
  strategy declines every size.
- The `diag_f64_ops.py` row "BS cndf(d1)" reports a huge DS relative error.
  These are far-tail values near 0, divided by the 1e-300 floor of the
  relative error. It is an artifact of the metric.
- On the L40S the memory columns (matmul sweep and emulation probe) read
  12 MB for every backend and are not valid: the memory processes ran with
  XLA's 75% pool preallocated, so the before/after reading does not see the
  product's memory or the emulation workspace. The timings are unaffected.
- In the L40S 12288/16384 sweep the GPU reached its 350 W power limit during
  the ds_gemm rows (SM clock 1425–1620 MHz instead of 2040; see the GPU log).
  That is the card's behaviour at full load; the emulation rows saw one capped
  sample (1890 MHz at 16384).
- `results/h100/development/` holds the raw output of two development runs
  made before the freeze, kept because the paper cites them: XLA's FP32
  divide and sqrt against correctly rounded results (`ds_64817.out`, commit
  `196e81c`, 21 Nov), and four FP32 sub-matmuls against the DS kernel
  (`NVIDIA-H100-80GB-HBM3_h100-kernel.txt`, commit `15083a2` with
  uncommitted changes, 31 Oct). The divide/sqrt check measures XLA's own
  FP32 operations, not the pass. Their commits name the development
  repository, not the frozen tag.
- Home-directory paths and shell prompts in a few raw logs were replaced by
  `<repo>` and `<user>`. Nothing else in the results was edited.

## Environment flags

| flag | effect |
|---|---|
| `PJRT_NAMES_AND_LIBRARY_PATHS=cuda:<plugin.so>` | load the DS proxy plugin (set by the job scripts) |
| `JAX_ENABLE_X64=1` | required: without it JAX downcasts FP64 before the pass sees it |
| `DS_BYPASS=1` | no transformation (native baseline through the same plugin) |
| `DS_STRICT=1` | abort if the pass fails or an unsupported op consumes a DS value |
| `DS_WARN_UNSUPPORTED=1` | list such ops on stderr |
| `DS_MATMUL=ds\|emu\|emu-eager\|cublas\|native\|auto` | FP64 matmul backend. Default `auto`: cuBLAS emulation when (MNK)^(1/3) ≥ 1536, K ≥ 512 and M, N ≥ 512, otherwise the DS kernel |
| `DS_ELEMENTWISE=0` | "emulation alone": only FP64 matmuls change, everything else stays native FP64 |
| `DS_RETURN_PAIRS=1` | a value returned twice comes back as the raw (hi, lo) pair |
| `DS_SPLIT`, `DS_MUL_RENORM=0`, `DS_ADD_RENORM=0` | A/B variants of the split and renormalization (not the defaults) |
| `DS_FAKE_FMA_TIMING=1` | FMA-cost stand-in for two_prod: **wrong results, timing only** |

An op the pass does not support reads the original FP64 value and runs as
native FP64, together with everything downstream of it. A fallback therefore
costs speed, not accuracy. `DS_STRICT=1` turns fallbacks into errors.

## Layout

| path | contents |
|---|---|
| `stablehlo_pass/` | the DS transform pass (`DsTransformPass.cpp`), the `mlir-ds-opt` driver, and the exp/log tables (`libmds/`) |
| `pjrt_plugin/` | PJRT proxy plugin: receives the program from JAX, runs the pass, forwards the result to the real CUDA plugin. `jax_plugin_ds/` is the JAX-side registration |
| `cpp/ds_gemm/` | DS matrix-multiply CUDA kernel, called from the pass through an XLA FFI custom call: `ds_gemm_kernel.cuh` (tiling; renormalization once per depth-8 tile), `ds_gemm_math.h` (`ds_mac`: FMA product error and TwoSum accumulation; `ds_finish`: renormalization), `ds_gemm_ffi.cu` (FFI handler), `ds_gemm_bench.cu` (standalone benchmark against cuBLAS) |
| `cpp/emu_gemm/` | XLA FFI wrapper for cuBLAS FP64 emulation (`DS_MATMUL=emu`, `emu-eager`, `auto`) |
| `cpp/*.cpp`, `cpp/*.cu` | earlier FFI kernels, still built by the Dockerfile; used only by the `DS_PASS_MODE=ffi` debug path |
| `Dockerfile`, `build_docker.sh` | the container image (CUDA 13.0.2, JAX 0.12.1, MLIR/StableHLO 1.16.3) |
| `ds_setup.sh` | builds the plugin and the FFI kernel libraries inside the container on the mounted repo |
| `submit_apptainer.sh` | runs a job script in the container on any Slurm cluster with Apptainer |
| `submit_blackwell.sh` | the same, directly on a GPU server without Slurm (used on the Blackwell and L40S hosts) |
| `tests/` | tests, benchmarks and diagnostics; `tests/run_*.sh` are the job scripts |
| `ported_library/double-single-libm/` | Dr. Christoph Lauter's double-single exp/log library (UTEP, MIT License); the pass's exp and log are ported from it |
| `ported_library/double-single-lib/` | Dr. Christoph Lauter's double-single arithmetic library (UTEP, MIT License); the pass's divide, sqrt, negate, abs and compare are ported from it |
| `experiments/` | `no_composite.patch`: the one-line change used for the no-composite experiment (not part of the frozen build) |
| `results/` | the measured results the paper quotes, one folder per system |
| `LICENSE` | MIT License for the repository |

## What this artifact contains

**Taken unchanged from `pasc27-freeze2`:** all code (`stablehlo_pass/`,
`pjrt_plugin/`, `cpp/`), the Dockerfile, `ds_setup.sh`, both submit scripts,
and every script under `tests/` that the paper's runs use.

**Added after the tag.** These scripts only measure; none changes the pass.
- Per-operation accuracy: `tests/run_exact_ref.sh`, `tests/run_ops_binned.sh`,
  `tests/diag_ds_ops_binned.py`.
- Emulation probes: `tests/probe_emu_data.py`, `tests/run_probe_emu.sh`,
  `tests/run_xla_emu_frozen.sh`, `tests/run_blackwell_remaining.sh`,
  `tests/run_purif_eager.sh`.
- Compile time: `tests/bench_compile_time.py`, `tests/run_compile_time.sh`.
- Figure data: `tests/make_figure_data.py`.

**Added: Dr. Christoph Lauter's two double-single libraries** (UTEP), which
the pass's algorithms are ported from, in `ported_library/`. Neither is built
by the artifact; they are included as the reference for those ports.
- `double-single-libm/`: exp and log. The C sources `exp.c` and `log.c`,
  their headers and tables, the Sollya script `log.sol`, and two test
  programs. `stablehlo_pass/libmds/` holds the same two tables.
- `double-single-lib/`: the arithmetic (add, subtract, multiply, divide,
  sqrt, negate, abs, compare, integer conversions) in `double-binary32.c` and
  `.h`, a C++ wrapper (`floatingpoint.hpp`, `floatingpointimplem.hpp`), a
  test (`test.cpp`) and a Makefile. `double-binary32.c` compiles as is;
  `test.cpp` does not build with GCC 11 (ambiguous `isinf`/`isnan`
  overloads), unchanged from the original.

**Changed.** The copyright headers of the double-single-libm files
(including the two tables in `stablehlo_pass/libmds/`) now state the MIT
License in place of "All rights reserved", with UTEP's and Dr. Lauter's
agreement; this is a comment-only change, so the compiled pass is unchanged.
The double-single-lib files had no header and received the same one. Comment
lines with site-specific account names became placeholders;
`build_docker.sh` changes to the submit directory instead of a hard-coded
path; `FREEZE.md` records the final gate status of each system.

**Left out:** early prototypes, development notes, development-only scripts,
and measurements from earlier code versions, except the two development
runs in `results/h100/development/` that the paper cites.

## Known limitations

- The DS low word goes subnormal below ~1e-30, so the usable range is about
  2e-31 to 3.4e38, against FP64's full range.
- Not transformed: multi-input reduce, ops with nested regions (while, scan,
  map), and log1p, expm1, tanh, sin, cos, pow, rsqrt. These run as native
  FP64. `erf` and `erfc` are transformed through their decompositions; there
  is no DS algorithm for them.
- `sqrt(0)` and `x/0` return NaN.
- The pass is pinned to StableHLO 1.16.3. An op newer than that, e.g.
  `lax.fma`, fails in JAX's serializer before the plugin runs.

## Third-party code and licensing

- The repository is released under the MIT License ([LICENSE](LICENSE)).
- `ported_library/double-single-libm/` is double-single-libm (Copyright 2026
  University of Texas at El Paso; contributor Christoph Lauter), released
  under the MIT License with the agreement of UTEP and Dr. Lauter.
  `stablehlo_pass/libmds/` (exp/log tables) and the exp/log algorithms in the
  pass are ported from it.
- `ported_library/double-single-lib/` is double-single-lib (Copyright 2026
  University of Texas at El Paso; contributor Christoph Lauter), released
  under the MIT License with the same agreement. The DS divide, sqrt,
  negate, abs and compare in the pass are ported from it.
- `pjrt_plugin/third_party/xla/` holds a PJRT C API header from OpenXLA
  (Apache License 2.0).
