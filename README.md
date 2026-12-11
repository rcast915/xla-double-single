# Automatic double-single arithmetic for JAX — PASC27 artifact

This repository holds the code, the job scripts and the measured results
behind the PASC27 paper. It contains a StableHLO compiler pass that rewrites
the f64 operations of an unmodified JAX program into double-single (DS)
arithmetic: each value is an unevaluated sum of two f32 values, which gives
close to f64 accuracy using only f32 arithmetic. The pass is loaded through a
PJRT proxy plugin, so the user's program does not change.

Every number in the paper comes from the frozen build described in
[FREEZE.md](FREEZE.md) (tag `pasc27-freeze2`, development commit `5e1a866`).
The code here is that commit's code, byte for byte apart from the license
line in two table headers; see
[What this artifact contains](#what-this-artifact-contains).

## Layout

| path | contents |
|---|---|
| `stablehlo_pass/` | the DS transform pass (`DsTransformPass.cpp`), the `mlir-ds-opt` driver, and the exp/log tables (`libmds/`) |
| `pjrt_plugin/` | PJRT proxy plugin: receives the program from JAX, runs the pass, forwards the result to the real CUDA plugin. `jax_plugin_ds/` is the JAX-side registration |
| `cpp/ds_gemm/` | DS matrix-multiply CUDA kernel, called from the pass through an XLA FFI custom call |
| `cpp/emu_gemm/` | XLA FFI wrapper for cuBLAS FP64 emulation (`DS_MATMUL=emu`, `emu-eager`, `auto`) |
| `cpp/*.cpp`, `cpp/*.cu` | earlier FFI kernels, still built by the Dockerfile; used only by the `DS_PASS_MODE=ffi` debug path |
| `Dockerfile`, `build_docker.sh` | the container image (CUDA 13.0.2, JAX 0.12.1, MLIR/StableHLO 1.16.3) |
| `ds_setup.sh` | builds the plugin, pass and FFI libraries inside the container on the mounted repo |
| `submit_apptainer.sh` | runs a job script in the container on any Slurm cluster with Apptainer |
| `submit_blackwell.sh` | the same, directly on a GPU server without Slurm (used on the Blackwell and L40S hosts) |
| `tests/` | tests, benchmarks and diagnostics; `tests/run_*.sh` are the job scripts |
| `ported_library/double-single-libm/` | Dr. Christoph Lauter's double-single exp/log library (UTEP, MIT License): C sources, tables, Sollya script and tests; the pass's exp and log are ported from it |
| `LICENSE` | MIT License for the repository |
| `experiments/` | `no_composite.patch`: the one-line change used for the no-composite experiment (not part of the frozen build) |
| `results/` | the measured results the paper quotes, one folder per system |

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
| `purif` | density-matrix purification: f64, DS kernel, DS auto, DS with native matmul, DS + emulation, emulation alone, f32 |
| `accuracy` | math functions vs an exact reference, per-op f64 diagnostics, multiply/divide range sweep to FLT_MAX |
| `bs` | Black-Scholes f64 / DS / f32 at 1K–16M, and rotated-order timing with bytes per option at 16M and 64M |
| `gauss` | Gaussian-kernel workload: accuracy on clustered points; n = 16384 with m = 64 and m = 4096 |
| `emu` | matmul backend sweep (native, XLA-cuBLAS, DS kernel, emulation default/eager, plain cuBLAS) |
| `fma` | FMA-cost stand-in for two_prod, with op counts |

The Blackwell run also set
`DS_EMU_SIZES="512 1024 1536 2048 3072 4096 8192 12288 16384"` and
`DS_VARIANT_SIZES="1048576,16777216,67108864"`.

The other paper measurements have their own job scripts (pass the same way
through `DS_JOB_SCRIPT`):

| job script | measures |
|---|---|
| `tests/run_gauss.sh` with `GAUSS_SECTIONS="gram final" GAUSS_GRAM_N="2048 4096 8192" GAUSS_GRAM_D="16 64 128 256" GAUSS_FINAL_N="8192 16384" GAUSS_FINAL_M="64 128 256 512 1024 2048"` | rectangular crossovers between the DS kernel and emulation |
| `tests/run_exact_ref.sh` | per-op errors and Black-Scholes (1K, 64K, 1M) against a 50-digit reference |
| `tests/run_ops_binned.sh` | the same per-op errors, binned by result magnitude |
| `tests/run_probe_emu.sh` | cuBLAS emulation time and workspace on purification iterates and sparse/structured matrices |
| `tests/run_xla_emu_frozen.sh` | whether stock XLA reaches cuBLAS FP64 emulation on its own |
| `tests/run_blackwell_remaining.sh` | the previous two in one job |
| `tests/run_purif_eager.sh` | purification with cuBLAS's eager emulation strategy |

**No-composite experiment.** Apply `experiments/no_composite.patch` (it drops
`stablehlo-legalize-composite-to-call` from the pipeline) and run
`tests/check_fallback.py` with `DS_WARN_UNSUPPORTED=1`. The result is in
`results/h100/nocomposite_*_67299.txt`: the unhandled `stablehlo.composite`
falls back to native f64 like any unsupported op.

Each results file starts with its own metadata (GPU, driver, commit, image,
uncommitted changes). The frozen runs in `results/` name development commit
`5e1a866` and tag `pasc27-freeze2`; the later measurement jobs name the
development commit that added their script (pass code unchanged). A run from
this repository names this repository's commit and tag instead; it runs the
same code.

## Results in this artifact

| folder | system | contents |
|---|---|---|
| `results/h100/` | H100 80GB HBM3 (control: fast FP64), Slurm cluster | frozen run (job 65170) with its gate folder; exact reference (66611); binned per-op (66616); emulation probe (66612, 66619 with sparsity cases, 67297 with workspace per matrix); eager purification (66615); XLA emulation probe (67287); no-composite experiment (67299) |
| `results/blackwell_g7e/` | RTX PRO 6000 Blackwell Server Edition, AWS g7e.2xlarge, dedicated GPU | **source of every Blackwell timing.** Frozen run with gate; Gaussian crossovers; exact reference; emulation and XLA probes; eager purification; host description (`host/`) and job logs (`logs/`) |
| `results/blackwell_stravinsky/` | the same GPU model on a shared workstation | frozen runs of 24 Nov: `1854` (gate + purification; **source of the Blackwell instruction counts**, since the AWS instance denies counter access), `1946` and its repeat `2049` (other sections). Timings are superseded by the G7e: this host adds ~0.5–0.9 ms to every call |
| `results/l40s/` | L40S 48 GB, AWS g6e.2xlarge | frozen run with gate (no Nsight: no counter access), host description, job log |
| `results/figures/` | — | the data behind Figure 1 (L40S matmul sweep) and Figure 2 (emulation time per purification iterate) |

Notes on reading the results:
- **Emulation actually ran** only when the emulated matmul's error stays at
  ~6–7e-16 at every size while native DGEMM's grows. If the `emu` error equals
  native's, cuBLAS declined and ran plain DGEMM. On the H100 the default
  strategy declines every size.
- The `diag_f64_ops.py` row "BS cndf(d1)" reports a huge DS relative error.
  These are far-tail values near 0, divided by the 1e-300 floor of the
  relative error. It is an artifact of the metric.
- The L40S matmul memory column reads 12 MB for every backend: it does not
  capture the emulation workspace.
- Home-directory paths and shell prompts in a few raw logs were replaced by
  `<repo>` and `<user>`. Nothing else in the results was edited.

## Environment flags

| flag | effect |
|---|---|
| `PJRT_NAMES_AND_LIBRARY_PATHS=cuda:<plugin.so>` | load the DS proxy plugin (set by the job scripts) |
| `JAX_ENABLE_X64=1` | required: without it JAX downcasts f64 before the pass sees it |
| `DS_BYPASS=1` | no transformation (native baseline through the same plugin) |
| `DS_STRICT=1` | abort if the pass fails or an unsupported op consumes a DS value |
| `DS_WARN_UNSUPPORTED=1` | list such ops on stderr |
| `DS_MATMUL=ds\|emu\|emu-eager\|cublas\|native\|auto` | f64 matmul backend. Default `auto`: cuBLAS emulation when (MNK)^(1/3) ≥ 1536, K ≥ 512 and M, N ≥ 512, otherwise the DS kernel |
| `DS_ELEMENTWISE=0` | "emulation alone": only f64 matmuls change, everything else stays native f64 |
| `DS_RETURN_PAIRS=1` | a value returned twice comes back as the raw (hi, lo) pair |
| `DS_SPLIT`, `DS_MUL_RENORM=0`, `DS_ADD_RENORM=0` | A/B variants of the split and renormalization (not the defaults) |
| `DS_FAKE_FMA_TIMING=1` | FMA-cost stand-in for two_prod: **wrong results, timing only** |

An op the pass does not support reads the original f64 value and runs as
native f64, together with everything downstream of it. A fallback therefore
costs speed, not accuracy. `DS_STRICT=1` turns fallbacks into errors.

## What this artifact contains

Taken unchanged from `pasc27-freeze2`: all code (`stablehlo_pass/`,
`pjrt_plugin/`, `cpp/`), the Dockerfile, `ds_setup.sh`, both submit scripts,
and every script under `tests/` that the paper's runs use.

Added after the tag. These scripts only measure; they don't change the pass:
`tests/diag_ds_ops_binned.py`, `tests/probe_emu_data.py`,
`tests/run_blackwell_remaining.sh`, `tests/run_exact_ref.sh`,
`tests/run_ops_binned.sh`, `tests/run_probe_emu.sh`,
`tests/run_purif_eager.sh` and `tests/run_xla_emu_frozen.sh`.

Added: Dr. Christoph Lauter's double-single exp/log library
(double-single-libm, UTEP) in `ported_library/double-single-libm/`: the C
sources `exp.c` and `log.c`, their headers and tables, the Sollya script
`log.sol`, and two test programs. The pass's exp and log are ported from it,
and `stablehlo_pass/libmds/` holds the same two tables. The library is not
built by the artifact; it is included as the reference for those ports.

Changed: the copyright headers of the double-single-libm files (including
the two tables in `stablehlo_pass/libmds/`) now state the MIT License in
place of "All rights reserved", with UTEP's and Dr. Lauter's agreement; a
comment-only change, so the compiled pass is unchanged. Comment lines with
site-specific account names became placeholders; `build_docker.sh` changes to the submit directory instead of a
hard-coded path; `FREEZE.md` records the final gate status of each system.

Left out: early prototypes, development notes, development-only scripts, and
measurements from earlier code versions.

## Known limitations

- The DS low word goes subnormal below ~1e-30, so the usable range is about
  2e-31 to 3.4e38, against f64's full range.
- Not transformed: multi-input reduce, ops with nested regions (while, scan,
  map), and log1p, expm1, tanh, sin, cos, pow, rsqrt. These run as native f64.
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
- The DS divide, sqrt, negate, abs and compare in the pass are ported from
  double-single-lib, also by Christoph Lauter (UTEP), released with the same
  agreement.
- `pjrt_plugin/third_party/xla/` holds a PJRT C API header from OpenXLA
  (Apache License 2.0).
