"""Shared look of the report figures: one type family, one palette, quiet axes."""
import matplotlib.pyplot as plt

PLAIN, RESID, NAVY, TEAL = "#C96A12", "#2E6BD9", "#14213D", "#138A7E"
PLAIN_T, RESID_T = "#F7E6D3", "#DCE7FA"
INK, MUTED, RULE, GREY = "#1B2330", "#5F6B7A", "#DDE2E8", "#8A94A0"


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Noto Sans", "DejaVu Sans"], "font.size": 8.5,
        "pdf.fonttype": 42, "mathtext.fontset": "stixsans",
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.8, "axes.labelcolor": MUTED, "axes.labelsize": 8.5,
        "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 8,
        "xtick.color": INK, "ytick.color": MUTED, "xtick.labelsize": 7.6, "ytick.labelsize": 8,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 5,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": RULE, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 8, "legend.handlelength": 1.1, "legend.handletextpad": 0.5,
        "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
    })


def value(ax, x, y, text, dy=2.0, size=7.5, weight="normal", color=INK, **kw):
    ax.text(x, y + dy, text, ha="center", va="bottom", fontsize=size, color=color, weight=weight, **kw)
