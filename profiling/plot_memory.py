"""Plot CUDA memory allocated over one training step from a torch.profiler chrome trace.

Usage:  python -I profiling/plot_memory.py [profiling/out/trace.json] [profiling/out/memory_timeline.png]

Needs profile_memory=True in the trace. Picks the middle of the profiled steps (steps are
separated by dips below 0.3 GiB: optimizer step / zero_grad) and plots its allocated memory.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

GIB = 2**30
trace = Path(sys.argv[1] if len(sys.argv) > 1 else "profiling/out/trace.json")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "profiling/out/memory_timeline.png")

events = json.loads(trace.read_text(encoding="utf-8"))["traceEvents"]
mem = sorted(
    (e["ts"], e["args"]["Total Allocated"] / GIB)
    for e in events
    if e.get("name") == "[memory]" and e.get("args", {}).get("Device Type") == 1
)
t0 = mem[0][0]
ts = [(t - t0) / 1e6 for t, _ in mem]
gb = [m for _, m in mem]

# A step = a long stretch between two consecutive low-memory samples (memory is high in between).
low = [i for i, g in enumerate(gb) if g < 0.3]
steps = [(a, b) for a, b in zip(low, low[1:]) if ts[b] - ts[a] > 5]
lo, hi = steps[len(steps) // 2] if steps else (0, len(ts) - 1)
t_s, g_s = ts[lo : hi + 1], gb[lo : hi + 1]
t_s = [t - t_s[0] for t in t_s]
peak_i = max(range(len(g_s)), key=g_s.__getitem__)

LINE, INK, MUTED, GRID, SURFACE = "#2a78d6", "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
fig, ax = plt.subplots(figsize=(9, 4.6), dpi=160)
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)
ax.step(t_s, g_s, where="post", color=LINE, linewidth=2)
ax.fill_between(t_s, g_s, step="post", color=LINE, alpha=0.10, linewidth=0)
ax.plot([t_s[peak_i]], [g_s[peak_i]], "o", color=LINE, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
ax.annotate(
    f"Peak {g_s[peak_i]:.1f} GiB\ndecoder cross-attention graph",
    (t_s[peak_i], g_s[peak_i]),
    xytext=(-12, -4),
    textcoords="offset points",
    ha="right",
    va="top",
    color=INK,
    fontsize=10,
)
ax.set_xlim(0, t_s[-1])
ax.set_ylim(0, 24)
ax.set_xlabel("host time within one training step (s)", color=MUTED, fontsize=10)
ax.set_ylabel("GPU memory allocated (GiB)", color=MUTED, fontsize=10)
ax.set_title("Memory climbs through the forward pass and peaks in the decoder", loc="left", color=INK, fontsize=12, pad=12)
ax.grid(axis="y", color=GRID, linewidth=1)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(colors=MUTED, length=0, labelsize=9)
fig.text(0.01, 0.01, "batch size 4, events padded to 50,000 nodes. torch.profiler memory timeline; x is CPU-side allocation time (GPU runs async, so shorter than the ~20 s step)", color=MUTED, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1))
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, facecolor=SURFACE)
print(f"wrote {out}  (step length {t_s[-1]:.1f}s, peak {g_s[peak_i]:.2f} GiB at {t_s[peak_i]:.1f}s)")
