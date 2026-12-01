"""The charts' theme: light and dark palettes, and recessive axes.

Copied from metalog-jax's benchmark charts (nature/shared/theme.py), so that
this repository's report matches the metalog-jax README's charts.
"""

THEMES = {
    "light": dict(
        surface="#fcfcfb",
        ink="#0b0b0b",
        ink2="#52514e",
        muted="#898781",
        grid="#e1e0d9",
        axis="#c3c2b7",
        feasible="#2a78d6",
        ols="#eb6834",
    ),
    "dark": dict(
        surface="#1a1a19",
        ink="#ffffff",
        ink2="#c3c2b7",
        muted="#898781",
        grid="#2c2c2a",
        axis="#383835",
        feasible="#3987e5",
        ols="#d95926",
    ),
}

# Lines for the comparison chart, one per device, and the sampling chart, one per kind
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1f9d6b", "#8a5cd1", "#c43c5c")


def style_axes(ax, c):
    """Recessive axes: hairline solid grid, no top/right spines, muted ticks."""
    ax.set_facecolor(c["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(c["axis"])
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=c["muted"], labelsize=9, length=0, pad=6)
    ax.grid(True, which="major", color=c["grid"], linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
