# One plot style for the whole project, matched to the LaTeX report:
# - the same font as the report (Latin Modern, \usepackage{lmodern}), loaded from kod/fonts,
# - figures drawn at the report's text width (WIDTH), so LaTeX does not rescale them
#   and 9-10 pt on the figure is 9-10 pt on the page,
# - no titles inside saved figures (the LaTeX caption says what the figure shows);
#   panels are labelled (a), (b), ...
# Figures go to figures/ as PDF (report, vector) and 600 dpi PNG (slides).
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import ScalarFormatter

from .config import ROOT, project_path

# \textwidth of the report: A4 (210 mm) minus 2 x 19 mm margins = 172 mm
WIDTH = 172 / 25.4

# same colour for the same class on every figure
COLORS = {"BENIGN": "#4C78A8", "DoS Hulk": "#D1495B", "FTP-Patator": "#EDAE49"}
NAMES = {"BENIGN": "ruch normalny", "DoS Hulk": "DoS Hulk", "FTP-Patator": "FTP-Patator"}
GREY = "#B8BDC4"
# same colour for the same model on every figure
MODEL_COLORS = {"drzewo (gł. 3)": GREY, "las losowy": "#2F7F6F", "MLP": "#6A4C93"}
# features the attacker may change (mask) against the rest
MASK_COLOR, NON_MASK_COLOR = "#C8601E", "#C9CDD3"
INK, MUTED = "#222222", "#555555"


def set_style():
    for path in sorted((ROOT / "fonts").glob("*.otf")):
        font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "figure.facecolor": "white", "savefig.facecolor": "white", "figure.constrained_layout.use": True,
        # Latin Modern Math fills in glyphs missing from Latin Modern Roman (e.g. ε, ≤)
        "font.family": ["LMRoman10", "Latin Modern Math"], "mathtext.fontset": "cm",
        "font.size": 10, "axes.titlesize": 10, "axes.titleweight": "normal", "axes.titlelocation": "left",
        "axes.titlepad": 6, "axes.labelsize": 10, "axes.labelcolor": INK, "text.color": INK,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "legend.title_fontsize": 9,
        "axes.edgecolor": "#444444", "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E3E3E3", "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": "#444444", "ytick.color": "#444444", "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "lines.linewidth": 1.6, "lines.markersize": 4.5, "patch.linewidth": 0,
        "legend.frameon": False, "legend.handlelength": 1.8, "legend.borderaxespad": 0.3,
        "pdf.fonttype": 42,
    })


def save_fig(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(project_path("figures", f"{name}.{ext}"))


# Polish number format: space as thousands separator, decimal comma.
def pl(x, decimals=0):
    return f"{x:,.{decimals}f}".replace(",", " ").replace(".", ",")


# Short Polish axis labels: 2500 -> "2,5 tys.", 3e6 -> "3 mln".
def pl_short(x, _pos=None):
    for div, unit in ((1e9, " mld"), (1e6, " mln"), (1e3, " tys.")):
        if abs(x) >= div:
            return f"{x / div:.3g}".replace(".", ",") + unit
    return f"{x:.3g}".replace(".", ",")


# Black or white text, whichever reads better on the given background colour.
def text_color(background):
    r, g, b = (int(background[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return INK if 0.299 * r + 0.587 * g + 0.114 * b > 0.6 else "white"


# Decimal comma on numeric axes (0.25 -> 0,25), e.g. decimal_comma(ax) or decimal_comma(ax, "x").
class _CommaFormatter(ScalarFormatter):
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def decimal_comma(ax, axes="xy"):
    for name in axes:
        getattr(ax, f"{name}axis").set_major_formatter(_CommaFormatter(useOffset=False))
