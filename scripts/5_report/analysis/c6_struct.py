"""Channels and parameters left per layer of YOLO26n after 50 % pruning, branch A vs branch B.

Prints one row per layer and saves the figure docs_thesis/DATN/Báo cáo/Hinh_ve/c6_cau_truc_sau_cat.pdf.

    PYTHONPATH=. python scripts/5_report/analysis/c6_struct.py

Output format: one row per layer, "<layer> <block> <channels of the baseline> kênh A <kept channels %>/<kept params %>
B <...>", then SAVED once the figure is written.
"""
import re, collections, warnings
import torch
warnings.filterwarnings("ignore")
from ultralytics import YOLO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PATHS = {"base": "weights/ppe9/0_base/yolo26n_sho.pt",
         "A": "weights/ppe9/A_prune_direct/pruned/p50.pt",
         "B": "weights/ppe9/B_distill_first/pruned/p50.pt"}
NAMES = {0: "Conv", 1: "Conv", 2: "C3k2", 3: "Conv", 4: "C3k2", 5: "Conv", 6: "C3k2", 7: "Conv", 8: "C3k2", 9: "SPPF", 10: "C2PSA",
         13: "C3k2", 16: "C3k2", 17: "Conv", 19: "C3k2", 20: "Conv", 22: "C3k2", 23: "Detect"}


def per_layer(path):
    m = YOLO(path).model.float().eval()
    out = collections.OrderedDict()
    for n, mod in m.named_modules():
        if isinstance(mod, torch.nn.Conv2d):
            L = int(re.match(r"model\.(\d+)\.", n).group(1))
            ch, pa = out.get(L, (0, 0))
            out[L] = (ch + mod.out_channels, pa + sum(p.numel() for p in mod.parameters()))
    return out


d = {k: per_layer(p) for k, p in PATHS.items()}
layers = list(d["base"].keys())
for g, rng in (("backbone", range(0, 11)), ("neck", range(11, 23)), ("head", range(23, 24))):
    pb = sum(d["base"][L][1] for L in layers if L in rng)
    row = [g, f"{pb/1e3:.0f}k ({pb/sum(v[1] for v in d['base'].values())*100:.0f}%)"]
    for k in ("A", "B"):
        pk = sum(d[k][L][1] for L in layers if L in rng)
        row.append(f"{k}: {pk/1e3:.0f}k, còn {pk/pb*100:.0f}%")
    print(*row, sep=" | ")
for L in layers:
    print(L, NAMES.get(L, ""), d["base"][L][0], "kênh", *[f"{k} {d[k][L][0]/d['base'][L][0]*100:.0f}%/{d[k][L][1]/d['base'][L][1]*100:.0f}%" for k in ("A", "B")])

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(9, 3.2))
x = range(len(layers)); w = 0.38
ax.bar([i - w / 2 for i in x], [d["A"][L][1] / d["base"][L][1] * 100 for L in layers], w, label="Nhánh A", color="#4A72AD")
ax.bar([i + w / 2 for i in x], [d["B"][L][1] / d["base"][L][1] * 100 for L in layers], w, label="Nhánh B", color="#5A9640")
ax.axhline(50, color="#888888", lw=0.8, ls="--")
ax.set_xticks(list(x)); ax.set_xticklabels([f"{L}\n{NAMES.get(L, '')}" for L in layers], fontsize=7)
ax.set_ylabel("Tham số còn lại (%)"); ax.set_ylim(0, 110); ax.legend(frameon=False, ncol=2, loc="upper right")
fig.tight_layout(); fig.savefig("docs_thesis/DATN/Báo cáo/Hinh_ve/c6_cau_truc_sau_cat.pdf")
print("SAVED")
