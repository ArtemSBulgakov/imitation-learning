"""Consistent figure style + method colours."""

import matplotlib as mpl

COLORS = {
    "Expert": "#2b2d42",
    "kNN-BC": "#adb5bd",
    "Linear-BC": "#8d99ae",
    "BC": "#e63946",
    "MLP-BC": "#e63946",
    "BC+DART": "#f4a261",
    "DART": "#f4a261",
    "DAgger": "#2a9d8f",
    "MLP-DAgger": "#2a9d8f",
    "kNN-DAgger": "#76c7bd",
    "Linear-DAgger": "#4f7cac",
}


def apply_style():
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.bbox": "tight",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "legend.frameon": False,
        }
    )
