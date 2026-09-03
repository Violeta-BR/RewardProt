"""Shared visual style for the D3.2 report figures.

The reference is the per-amino-acid calibration figure (fig8_peraa_calibration, produced
by make_composition_comparison.py). Its palette and typography are the house style; this
module simply makes them available to every other figure so the set matches it.

Palette semantics -- these are meanings, not decoration, and every figure honours them:

    OURS       our sequences: the delivered set, the winning campaign, the good outcome
    OURS_PALE  our sequences in a secondary reading: group-adjusted, shuffled, earlier
    TARGET     the target, or the reference series being matched against
    POS        a surplus, an improvement, a value above the line
    NEG        a shortfall, a failure, a value below the line
    REF        neutral baseline material: random, natural, feed, earlier stages
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# taken verbatim from make_composition_comparison.py's _PAL
OURS      = "#81B29A"   # observed_bar
OURS_MID  = "#A6C8B7"   # midpoint of OURS..OURS_PALE, for a 3-step ramp
OURS_PALE = "#C8DFD7"   # adjusted_bar
TARGET    = "#1D3557"   # target_bar
POS       = "#2EC4B6"   # pos_diff
NEG       = "#D95F5F"   # neg_diff
NEUTRAL   = "#A0A0A0"
REF       = "#B0C4DE"
BG        = "#FAFAFA"
AXBG      = "#FFFFFF"
INK       = "#2B2B2B"
GRID      = "#ECECEC"

# aliases kept so existing call sites read naturally
DARK, WARN, REF_DARK, RULE, LABEL = TARGET, NEG, NEUTRAL, NEUTRAL, INK

BARW = 0.62
BARKW = dict(edgecolor="white", linewidth=0.5)

# One common output width, matching the calibration figure (15 in wide, panels 4 in tall).
# Every figure is written at this width so that, scaled to a fixed column in the report,
# they are all reduced by the same factor and their text lands the same size on the page.
FIGW = 15.0
ROWH = 4.6      # height of a figure that is one row of panels
TALLH = 5.4     # height of a single-panel figure that needs vertical room


def apply(base_size=11):
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": AXBG, "savefig.facecolor": BG,
        "axes.edgecolor": NEUTRAL, "axes.labelcolor": INK, "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.alpha": 0.6,
        "axes.axisbelow": True,
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": base_size,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": base_size + 2, "axes.titleweight": "semibold",
        "axes.labelweight": "medium",
        "savefig.dpi": 200, "savefig.bbox": "tight",
        "legend.frameon": True, "legend.framealpha": 0.95,
        "legend.edgecolor": NEUTRAL, "legend.fontsize": base_size - 2,
        "lines.linewidth": 2.2,
    })


def title(ax, text, pad=10):
    """House titles are centred and semibold, as in the calibration figure."""
    ax.set_title(text, pad=pad)


def bars(ax, labels, vals, colors, ylabel=None, ylim=None, fmt="{:.2f}",
         label_vals=True, rotate=0):
    x = range(len(labels))
    ax.bar(x, vals, width=BARW, color=colors, zorder=3, **BARKW)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=rotate, ha="right" if rotate else "center")
    if ylabel:
        ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    if label_vals:
        lo, hi = ax.get_ylim()
        for i, v in enumerate(vals):
            if v is None:
                continue
            ax.text(i, v + (hi - lo) * 0.022, fmt.format(v), ha="center",
                    fontsize=plt.rcParams["font.size"] - 2.5, color=INK, zorder=5)


def note(ax, x, y, text, color=None, ha="left"):
    ax.text(x, y, text, fontsize=plt.rcParams["font.size"] - 2.5,
            color=color or INK, va="center", ha=ha, zorder=5)


def save(fig, name, outdir, pdf=True):
    fig.tight_layout()
    fig.savefig(f"{outdir}/{name}.png", bbox_inches="tight", facecolor=BG)
    if pdf:
        fig.savefig(f"{outdir}/{name}.pdf", bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print("wrote", name)
