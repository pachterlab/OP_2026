"""Figure 1 (fig:ping_overview): overview of PING, from single-cell perturbation screens to interpretable predictions.

A schematic, not a result: built with the SVG composer in benchmarks/helpers/schematic.py from the icons and
style file in benchmarks/helpers/overview_icons/ (cells, plate, Cas9, heatmap, Gaussian contours, program network
with and without highlighted direct targets, response bars, program loadings). Writes OUT.svg and converts it to
OUT.pdf with Inkscape.

Usage: python benchmarks/helpers/paper_overview_figure.py --output figures/shared/ping_overview.pdf [--inkscape PATH]
"""
import argparse
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--output", required=True, help="PDF path; the SVG is written beside it")
p.add_argument("--inkscape", default="inkscape", help="Inkscape executable (SVG to PDF, fonts embedded)")
args = p.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parent))
from schematic import Figure, hue  # noqa: E402

PDF = Path(args.output).resolve()
SVG = PDF.with_suffix(".svg")
# One meaning per hue (at most four besides gray): perturbation a blue, perturbation b green, gene programs and
# their network orange, the pair a + b and PING's predictions of it vermillion; controls and context gray.
A, B, PROG, PRED = "blue", "green", "orange", "vermillion"
W, H = 672, 296
fig = Figure(W, H, title="PING overview", font="Arial", min_px=10.67)
ink = lambda h: hue(h, "ink")  # noqa: E731


icon = fig.icon


def sub(x, y, parts, size=11, anchor="middle", color=None):
    """One line of text with subscripts: parts is a list of (text, is_subscript[, hue of this part])."""
    color = color or hue("text")
    spans = ""
    for t, s, *h in parts:
        attrs = f' baseline-shift="sub" font-size="{size * 0.8:.2f}"' if s else ""
        attrs += f' fill="{ink(h[0])}"' if h else ""
        spans += f"<tspan{attrs}>{t}</tspan>"
    fig.raw(f'<text xml:space="preserve" x="{x}" y="{y}" font-family="{fig.font}" font-size="{size}" text-anchor="{anchor}" '
            f'fill="{color}">{spans}</text>')


# Stage panels and centered titles.
stages = [(6, 116, "Screens"), (128, 116, "Gene programs"), (250, 124, "Gaussian model"),
          (380, 160, "Prediction"), (546, 120, "Interpretation")]
for x, w, title in stages:
    fig.panel(x, 8, w, H - 16)
    fig.text(x + w / 2, 30, title, size="title", weight="bold")
for x0 in (122, 244, 374, 540):
    fig.arrow([(x0, H / 2), (x0 + 6, H / 2)], head=6)

# Screens: drugs and CRISPR perturbations; cells as controls, singles and pairs.
cx = 64
icon("well_plate", cx - 26, 68, width=44, hue="gray")
fig.text(cx - 26, 102, "Drugs", size="min")
icon("cas9", cx + 26, 68, width=46, hues={"blue": "gray", "vermillion": "gray", "green": "gray"})
fig.text(cx + 26, 102, "CRISPR", size="min")
fig.arrow([(cx, 112), (cx, 130)])
cells = [(cx - 30, 156, "gray", "Control"), (cx + 30, 156, A, "a"),
         (cx - 30, 216, B, "b"), (cx + 30, 216, PRED, "a + b")]
for x, y, h, label in cells:
    icon("cell_round", x, y, width=34, hue=h)
    fig.text(x, y + 30, label, size="min", color=ink(h) if h != "gray" else hue("text"))
fig.text(cx, 272, "Single-cell RNA-seq", size="min")

# Gene programs: cells x genes summarized into disjoint, non-negative programs.
cx = 186
icon("heatmap", cx, 76, width=58, hue="gray")
fig.text(cx, 118, "Cells × genes", size="min")
fig.arrow([(cx, 128), (cx, 146)])
icon("program_loadings", cx, 198, width=40, hue=PROG)
fig.text(cx, 258, "Gene programs", size="min", color=ink(PROG))
fig.text(cx, 272, "GO labels", size="min")

# Gaussian model in program space: a condition's response against its controls is its single effect, shrunk by its
# noise (the bars the pair model combines); all conditions share one precision matrix among the programs.
cx = 312
icon("gaussian_contours", cx - 30, 70, width=50, hue="gray")
icon("gaussian_contours", cx + 28, 56, width=50, hue=A)
fig.arrow([(cx - 30, 70), (cx + 24, 57)], head=6)
fig.text(cx - 30, 100, "Control", size="min")
fig.text(cx + 30, 88, "Condition", size="min", color=ink(A))
sub(cx, 118, [("r", 0), ("a", 1), (" = μ", 0), ("a", 1), (" − μ", 0), ("0", 1)], color=ink(A))
fig.arrow([(cx - 36, 126), (cx - 36, 146)], head=6)
fig.text(cx - 28, 140, "noise-shrunk", size="min", anchor="start")
icon("response_bars", cx, 164, width=44, hue=A)
sub(cx, 196, [("Single effect δ", 0), ("a", 1)], size=fig.min_px, color=ink(A))
icon("program_network", cx, 232, width=44, hue=PROG)
fig.text(cx, 272, "Precision Ω", size="min", color=ink(PROG))

# Prediction: pairs from singles, new perturbations.
cx = 460
fig.text(cx, 62, "Pairs from singles", size="label", weight="bold")
icon("response_bars", cx - 56, 92, width=40, hue=A)
fig.text(cx - 32, 96, "+", size="label")
icon("response_bars", cx - 8, 92, width=40, hue=B)
fig.arrow([(cx + 16, 92), (cx + 30, 92)], head=6)
icon("response_bars", cx + 54, 92, width=40, hue=PRED)
sub(cx, 130, [("r", 0, PRED), ("ab", 1, PRED), (" = c", 0), ("0", 1), ("(", 0), ("δ", 0, A), ("a", 1, A), (" + ", 0),
              ("δ", 0, B), ("b", 1, B), (") + ", 0), ("v", 0, A), ("a", 1, A), (" + ", 0), ("v", 0, B), ("b", 1, B)])
fig.divider(154, cx - 74, cx + 74)
fig.text(cx, 182, "New perturbation", size="label", weight="bold")
# Its single effect is extrapolated from similar perturbations (blue: it takes a's place), then paired with b.
fig.text(cx - 46, 220, "from fingerprints or GO", size="min", anchor="start")
fig.arrow([(cx - 56, 200), (cx - 56, 230)], head=6)
icon("response_bars", cx - 56, 252, width=40, hue=A)
fig.text(cx - 32, 256, "+", size="label")
icon("response_bars", cx - 8, 252, width=40, hue=B)
fig.arrow([(cx + 16, 252), (cx + 30, 252)], head=6)
icon("response_bars", cx + 54, 252, width=40, hue=PRED)

# Interpretation: a response, and each perturbation's change in combination, are read as changes of named programs.
cx = 606
icon("response_bars", cx, 74, width=50, hue=PRED)
sub(cx, 108, [("Program changes ", 0), ("r", 0, PRED), ("ab", 1, PRED)], size=fig.min_px)
fig.arrow([(cx, 124), (cx, 156)], head=6)
icon("program_loadings", cx, 200, width=44, hue=PROG)
fig.text(cx, 258, "Named programs", size="min", color=ink(PROG))
fig.text(cx, 272, "raised or lowered", size="min")

PDF.parent.mkdir(parents=True, exist_ok=True)
fig.save(str(SVG))
subprocess.run([args.inkscape, str(SVG), f"--export-file={PDF}"], check=True, capture_output=True)
print("wrote", SVG, "and", PDF)
