"""plot_trace.py - top-down view of where the arm's end effector went, vs the three bowls.
Usage: python plot_trace.py trace12k.npz [out.png]"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

z = np.load(sys.argv[1])
out = sys.argv[2] if len(sys.argv) > 2 else "trace.png"
bowls = z["bowls"]
names = ["normal", "marked", "discard"]
colors = {"normal": "tab:blue", "marked": "tab:orange", "discard": "tab:green"}
fig, ax = plt.subplots(figsize=(6, 6))
for (x, y), n in zip(bowls, names):
    ax.add_patch(plt.Circle((y, x), 0.04, fill=False, color=colors[n], lw=2))
    ax.text(y, x + 0.045, n, ha="center", color=colors[n])
for k in z.files:
    if k == "bowls":
        continue
    p = z[k]
    tgt = k.split("_")[1]
    ax.plot(p[:, 1], p[:, 0], color=colors[tgt], alpha=0.6, label=k)
    ax.plot(p[-1, 1], p[-1, 0], "x", color=colors[tgt])
ax.set_xlabel("y (m)"); ax.set_ylabel("x (m)"); ax.set_aspect("equal")
ax.set_title("End-effector paths (x = end, colour = target bowl, circle = 4 cm success radius)")
ax.legend(fontsize=6)
fig.savefig(out, dpi=140, bbox_inches="tight")
print("saved", out)
