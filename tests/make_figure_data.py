"""Regenerate the data behind the paper's Figures 2 and 3 from the results files.

    python3 tests/make_figure_data.py

Writes results/figures/:
  fig2_matmul_speedup.csv     Figure 2: matmul backends vs native FP64, Blackwell (G7e) and L40S
                              (bench_matmul_backends.py sweeps in the frozen runs; L40S 12288/16384
                              from the separate L40S sweep once its file is in results/l40s/)
  fig3_probe_per_iterate.csv  Figure 3: one product P_k P_k per purification iterate, all three GPUs
                              (probe_emu_data.py; the H100 emulates only when forced: emu_eager_ms)
Times in ms (medians), errors relative Frobenius vs NumPy FP64; numbers copied as printed.
"""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "figures"

SWEEPS = {
    "Blackwell": [RES / "blackwell_g7e/frozen_NVIDIA-RTX-PRO-6000-Blackwell-Server-Edition_ip-172-31-32-186-1126-2109.txt"],
    "L40S": [RES / "l40s/frozen_NVIDIA-L40S_ip-172-31-20-132-1126-0417.txt"]
            + sorted((RES / "l40s").glob("frozen_NVIDIA-L40S_ip-172-31-20-132-1129-2219*.txt")),
}
PROBES = {
    "H100": RES / "h100/probe_emu_NVIDIA-H100-80GB-HBM3_67297.txt",
    "Blackwell": RES / "blackwell_g7e/probe_emu_NVIDIA-RTX-PRO-6000-Blackwell-Server-Edition_ip-172-31-32-186-1126-2315.txt",
    "L40S": RES / "l40s/probe_emu_NVIDIA-L40S_ip-172-31-20-132-1129-1943.txt",
}
BACKENDS = ["native", "xla-cublas", "ds", "emu", "emu-eager", "cublas"]
CELL = re.compile(r"([\d.]+) ms\s+([\d.]+e[+-]\d+)\s+(?:\d+|\?)\s*MB")
PROBE_MATRICES = {"normal": ("normal (dense random baseline)", ""), "P_0": ("P_0", 0), "P_1": ("P_1", 1),
                  "P_3": ("P_3", 3), "P_6": ("P_6", 6), "P_12": ("P_12", 12), "P_24": ("P_24", 24),
                  "P2_24": ("P2_24 (P_24 squared)", 24)}
NUM = r"([\d.]+)\s+([\d.]+e[+-]\d+)"


def sweep_rows(path):
    on, rows = False, {}
    for line in path.read_text().splitlines():
        if "matmul backend sweep" in line:
            on = True
        elif on and line.startswith("######## "):
            break
        m = re.match(r"\s+(\d+)\s+\d", line) if on else None
        cells = CELL.findall(line) if m else []
        if len(cells) == len(BACKENDS):
            rows[int(m.group(1))] = dict(zip(BACKENDS, cells))
    return rows


def probe_rows(path):
    n, rows = None, []
    for line in path.read_text().splitlines():
        m = re.match(r"\s+n = (\d+)", line)
        if m:
            n = int(m.group(1))
            continue
        m = re.match(r"\s+(normal|P2?_\d+)\s+[\d.]+%\s+[\d.]+\s+[\d.]+\s+(.*)", line)
        if not m or m.group(1) not in PROBE_MATRICES:
            continue
        # native, emu, emu-eager, ds: "ms err" pairs, with an optional MB column after the first three
        pairs = re.findall(NUM, re.sub(r"(e[+-]\d+)\s+\d+(?=\s)", r"\1", m.group(2)))
        name, it = PROBE_MATRICES[m.group(1)]
        rows.append([n, name, it] + [p[0] for p in pairs[:4]])
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    with open(OUT / "fig2_matmul_speedup.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gpu", "n", "native_ms", "ds_gemm_ms", "emu_default_ms", "emu_eager_ms",
                    "native_err", "ds_gemm_err", "emu_err", "ds_gemm_speedup", "emu_speedup", "source"])
        for gpu, files in SWEEPS.items():
            for f in files:
                for n, d in sorted(sweep_rows(f).items()):
                    nat = float(d["native"][0])
                    w.writerow([gpu, n, d["native"][0], d["ds"][0], d["emu"][0], d["emu-eager"][0],
                                d["native"][1], d["ds"][1], d["emu"][1],
                                f"{nat / float(d['ds'][0]):.2f}", f"{nat / float(d['emu'][0]):.2f}",
                                str(f.relative_to(ROOT))])
    with open(OUT / "fig3_probe_per_iterate.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gpu", "n", "matrix", "iterate", "native_ms", "emu_default_ms", "emu_eager_ms", "ds_gemm_ms", "source"])
        for gpu, f in PROBES.items():
            for r in probe_rows(f):
                w.writerow([gpu] + r + [str(f.relative_to(ROOT))])
    print("wrote", ", ".join(str(p.relative_to(ROOT)) for p in sorted(OUT.glob("fig[23]_*.csv"))))


if __name__ == "__main__":
    main()
