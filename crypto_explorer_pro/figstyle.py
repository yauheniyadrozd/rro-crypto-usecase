import matplotlib.pyplot as plt

PASTEL = {
    "rose":   "#d96c8f",
    "amber":  "#dfb060",
    "blue":   "#7fa8c9",
    "violet": "#a98fc9",
    "green":  "#7fb98a",
    "red":    "#d98989",
    "gray":   "#b4bac2",
}


def apply():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#cccccc",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
    })
