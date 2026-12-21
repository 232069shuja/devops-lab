"""Draws the two block diagrams in the paper: python make_diagrams.py (needs matplotlib)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, FILLS = "#222222", {"data": "#e8eef7", "model": "#fdf0e3", "eval": "#e9f4ea", "sys": "#f1ebf7", "ops": "#f3f3f0"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.995)
    return fig, ax


def box(ax, x, y, w, h, title, body="", kind="data"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=FILLS[kind], ec=INK, lw=0.8))
    if body:
        ax.text(x + w / 2, y + h - 2.5, title, ha="center", va="top", weight="bold", color=INK)
        ax.text(x + w / 2, y + (h - 6) / 2, body, ha="center", va="center", fontsize=7, color=INK, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", weight="bold", color=INK)


def arrow(ax, a, b, label="", dx=0, dy=0, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=9, lw=0.9, color=INK, shrinkA=0, shrinkB=0))
    if label:
        ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, label, ha="center", va="center", fontsize=6.5, color=INK)


# ---------------------------------------------------------------- research framework
fig, ax = canvas(7.2, 4.1)
box(ax, 1, 70, 21, 28, "1. Corpus", "Measuring Hate Speech\n39,565 comments\n135,556 ratings\n7,912 annotators")
box(ax, 28, 70, 43, 28, "2. Labels: who labels?", "Dataset label (all annotators)\nLiberal | conservative annotators\nRandom splits of the same sizes (control)\nPooled | balanced (mitigation test)")
box(ax, 77, 70, 22, 28, "3. Models", "TF-IDF +\nlogistic regression\nFine-tuned BERT\n5 runs each", "model")
box(ax, 77, 37, 22, 25, "4. Evaluation", "Accuracy, F1, AUC\nBias AUCs\nFalse-positive rate\nfor 13 target groups", "eval")
box(ax, 28, 37, 43, 25, "5. Findings", "BERT better by about 3 points\nConservative labels: 6-7 points more false\npositives for white and Christian targets\nNo gap in random splits", "eval")
box(ax, 1, 37, 21, 25, "6. Exported model", "One JSON file, checked\nagainst scikit-learn in\nPython, PHP and\nTypeScript", "model")
box(ax, 1, 3, 98, 26, "7. Reproducible platform", "Angular front end  >  PHP interface  >  Python model service, with MariaDB\nSeparate pipelines  >  combined end-to-end gate  >  Docker Compose on AWS EC2  >  Ansible\nAnyone can rebuild it, query the model and repeat the bias probe", "sys")
arrow(ax, (22, 84), (28, 84)); arrow(ax, (71, 84), (77, 84)); arrow(ax, (88, 70), (88, 62))
arrow(ax, (77, 49), (71, 49)); arrow(ax, (28, 49), (22, 49)); arrow(ax, (11.5, 37), (11.5, 29))
fig.savefig("figures/fig_framework.png", dpi=300); plt.close(fig)

# ---------------------------------------------------------------- architecture and pipeline
fig, ax = canvas(7.2, 4.6)
ax.text(1, 98, "Delivery pipeline (GitHub Actions)", weight="bold", va="top")
box(ax, 1, 66, 14, 22, "Git push", "path\nfilters", "ops")
for y, name, body in ((81, "PHP workflow", ""), (71.5, "Front-end workflow", ""), (62, "Model workflow", "")):
    box(ax, 23, y, 22, 8, name, body, "ops"); arrow(ax, (15, 77), (23, y + 4))
box(ax, 23, 51, 22, 8, "End-to-end gate", "", "eval"); arrow(ax, (15, 70), (23, 55))
box(ax, 53, 51, 20, 8, "All tests pass?", "", "eval"); arrow(ax, (45, 55), (53, 55))
box(ax, 81, 51, 18, 8, "Deploy", "", "sys"); arrow(ax, (73, 55), (81, 55), "yes", dy=2.6)
box(ax, 53, 66, 20, 8, "Blocked", "", "ops"); arrow(ax, (63, 59), (63, 66), "no", dx=3)
ax.add_patch(FancyBboxPatch((16, 2), 83, 40, boxstyle="round,pad=0,rounding_size=1.2", fc="none", ec=INK, lw=0.8, ls="--"))
ax.text(18, 40, "AWS EC2: Docker Compose on a private bridge network", weight="bold", va="top")
arrow(ax, (90, 51), (90, 42))
box(ax, 1, 13, 12, 17, "Browser", "", "ops")
box(ax, 20, 13, 17, 17, "Front end", "Angular\nNginx, port 80", "sys")
box(ax, 45, 13, 18, 17, "PHP interface", "accounts, records\nfallback scorer", "sys")
box(ax, 75, 22, 21, 13, "Model service", "Python, Flask", "model")
box(ax, 75, 5, 21, 13, "Database", "MariaDB", "data")
arrow(ax, (13, 21.5), (20, 21.5)); arrow(ax, (37, 21.5), (45, 21.5), "/api/php", dy=2.6)
arrow(ax, (63, 23), (75, 28), "text, score", dx=-1, dy=3.2, style="<|-|>"); arrow(ax, (63, 20), (75, 11.5), style="<|-|>")
ax.text(18, 5, "Ansible installs and verifies tools in all four containers", fontsize=7, va="center")
fig.savefig("figures/fig_architecture.png", dpi=300); plt.close(fig)
