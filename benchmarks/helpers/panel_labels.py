"""Shared helper for stamping bold subpanel letters (A, B, C, ...) on figures."""

import string


def label_axes(axes, fontsize=13, fontweight="bold", dx=-0.12, dy=1.08):
    """Stamp sequential bold letters at the top-left of each axes, in order.

    `axes` must be an explicit, caller-ordered sequence (never `fig.axes`
    directly) so hidden filler axes and non-reading-order creation sequences
    are handled by what the caller passes in.
    """
    for letter, ax in zip(string.ascii_uppercase, axes):
        ax.text(dx, dy, letter, transform=ax.transAxes,
                 fontsize=fontsize, fontweight=fontweight, va="bottom", ha="right")
