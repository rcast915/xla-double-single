# PASC27 frozen build

Tag **`pasc27-freeze2`** (commit `5e1a866` of the development repository). The code in this artifact is that commit's code, byte for byte apart from the license line in the headers of `stablehlo_pass/libmds/exp_table.h` and `log_table.h` (comment only); see README.md for what was added or left out. Every number in the paper comes from
this tag. A later code change gets a new tag, and the runs it affects are redone.

`pasc27-freeze` (commit `d3453d3`) is superseded. Its H100 control run (job
65146) found two problems, fixed here:
- The "DS native" purification row relied on `DS_GEMM_KERNEL=0`, which under
  the `auto` default sends large matmuls to emulation. It now sets
  `DS_MATMUL=native`.
- `auto` used cuBLAS's eager strategy, which on the H100 forces emulation
  slower than FP64 (purification n = 4096: 0.61× f64, against 0.97× with the
  default strategy). `auto` now uses the default strategy, and the Gram cut-off
  is K ≥ 512. On the Blackwell the default strategy engages at K = 512, but it
  declined K = 256.

## Software (all GPUs run the same container image)

| item | version |
|---|---|
| Container image | `docker://rcast915/ds-experiment@sha256:c15f74db18d915b4a1f0506269ecfa6bd1ce7c209d7c0fc20f0e9aad158ac7b1` (tag `cuda13`, pushed 2026-11-19; the submit scripts pull it by this digest) |
| CUDA toolkit (in image) | 13.0.2 |
| cuBLAS (pip wheel used by JAX) | 13.10.1.6 |
| cuDNN | 9.28.1.4 |
| JAX / jaxlib | 0.12.1 / 0.12.1 (StableHLO 1.25.3) |
| Python / NumPy | 3.12.3 / 2.5.5 |
| Pass (mlir-ds-opt) StableHLO | 1.16.3; the proxy reports it to JAX |

## GPUs and drivers

| GPU | host | driver | gate |
|---|---|---|---|
| H100 80GB HBM3 | UTEP cluster, Slurm | 595.71.05 | passed on `pasc27-freeze2` (job 65170, all 7 sections). Files: `results/h100/` |
| RTX PRO 6000 Blackwell Server Edition | Stravinsky (UO NIC), shared workstation | 610.43.02 | passed on `pasc27-freeze2` (24 Nov 18:54 UTC); source of the Blackwell instruction counts only. Timings superseded by the G7e (a ~0.5–0.9 ms per-call floor on this host). Files: `results/blackwell_stravinsky/` |
| RTX PRO 6000 Blackwell Server Edition | AWS EC2 g7e.2xlarge (us-east-2c), Deep Learning Base AMI ami-00190236a21f16738, Intel Xeon Platinum 8559C (8 vCPU), dedicated single GPU, 600 W limit | 595.91.07 | passed on `pasc27-freeze2` (26 Nov 21:09 UTC, `run_frozen.sh` all 7 sections) except the 4 Nsight steps (`ERR_NVGPUCTRPERM`, as on the L40S); instruction counts stay from Stravinsky. FP32:FP64 = 64:1. Source of every Blackwell timing in the paper. Files: `results/blackwell_g7e/` |
| L40S 48 GB | AWS EC2 g6e.2xlarge (us-east-2b), Deep Learning Base AMI ami-00190236a21f16738, Apptainer 1.5.5 | 595.91.07 | passed on `pasc27-freeze2` (26 Nov 04:17 UTC) except the Nsight step: no GPU performance-counter access on the instance (`ERR_NVGPUCTRPERM`), so no instruction counts on the L40S. Files: `results/l40s/` |

## Defaults at the freeze

- `DS_MATMUL=auto`. Emulation runs when (MNK)^(1/3) ≥ 1536 and K ≥ 512 and
  M, N ≥ 512, with cuBLAS's default strategy; otherwise the DS kernel runs.
  `DS_MATMUL=emu-eager` forces emulation at every size.
- Mask split. Multiply and add both end with Fast2Sum (the add is Joldeș
  Algorithm 6).
- erfc support: `lax.fmuladd` is lowered as multiply + add when the DS plugin
  is loaded (`pjrt_plugin/jax_plugin_ds`).

Frozen runs: `tests/run_frozen.sh` runs the same list on every GPU (gate,
purification, accuracy, Black-Scholes, Gaussian, matmul backends, FMA
stand-in); use `FROZEN_SECTIONS` to pick sections.

Each results file records its own versions (`tests/run_metadata.sh`).
Check its `Commit` and `Image` lines against this file.
