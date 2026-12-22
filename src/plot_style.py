# Written by Claude Opus 5.6 (claude-opus-5-6). User prompt: "I like really the colors of diagrams written in latex can
# we make plots same style or same colors even"
# Shared look of the report plots = the TikZ diagrams: light fill, dark outline, grey axes, LaTeX font.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

EDGE = {"blue": "#000099", "orange": "#D96C00", "green": "#007300"}  # blue!60!black, orange!85!black, green!45!black
FILL = {"blue": "#E6E6FF", "orange": "#FFE3C7", "green": "#D1FFD1"}  # blue!10, orange!22, green!18
DIVERGING = LinearSegmentedColormap.from_list("report", ["#FFB266", "white", "#8080FF"])  # orange!60, white, blue!50

plt.rcParams.update({
    "font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "font.size": 11,
    "axes.edgecolor": "0.45", "xtick.color": "0.45", "ytick.color": "0.45", "xtick.labelcolor": "black", "ytick.labelcolor": "black",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "grid.color": "0.9", "grid.linewidth": 0.7,
})
