"""Shared matplotlib settings and device choice for the notebooks."""
import matplotlib.pyplot as plt
import torch


def setup():
    plt.rcParams.update({"figure.figsize": (5.0, 3.4), "figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                         "font.size": 10, "legend.frameon": False})
    torch.set_default_dtype(torch.float32)


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"
