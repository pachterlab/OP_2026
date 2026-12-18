#!/usr/bin/env python3
"""Compose cartoon schematics as SVG from an icon library and a style file (used by paper_overview_figure.py).

Requires: Python 3.8+, standard library only. The style (overview_icons/style.json) and the icons
(overview_icons/*.svg) are beside this file. Writes only the file you name.

Use as a library from a figure script:

    from schematic import Figure
    fig = Figure(672, 300)                       # final size in px (96 px = 1 in)
    fig.icon("cell_round", 40, 60, width=40, hue="blue")
    fig.arrow([(90, 80), (150, 80)])
    fig.text(120, 70, "Dissociate")
    fig.save("method.svg")

Usage from the shell:

    python3 schematic.py icons              # list icons and what each depicts
    python3 schematic.py sheet sheet.svg    # contact sheet of every icon in every hue role

Exit status: 0 on success, 2 on a usage error; a missing icon exits with a message naming the
available icons.

Icons are authored in the reference hue "blue" (plus "gray", and "vermillion"/"green" in a few
multi-group icons). `hue="purple"` recolors every blue tone to the matching purple tone; `hues={...}`
remaps several reference hues at once. Stroke widths are rescaled so that they stay at the style's
widths at final size whatever the icon's scale.
"""
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
# Style file and icons.
ASSETS = os.path.join(HERE, "overview_icons")
SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)


def load_style(path=None):
    with open(path or os.path.join(ASSETS, "style.json")) as fh:
        return json.load(fh)


STYLE = load_style()
ROLES = ("wash", "fill", "shade", "ink", "base")


def hue(name, role="fill"):
    """Color of a hue role, e.g. hue('green', 'shade'). Neutral names: text, line, outline, mid, light, white."""
    if name in STYLE["neutral"]:
        return STYLE["neutral"][name]
    return STYLE["hues"][name][role]


def _fmt(x):
    return ("%.2f" % x).rstrip("0").rstrip(".")


def _esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def icon_names():
    return sorted(f[:-4] for f in os.listdir(ASSETS) if f.endswith(".svg"))


def _read_icon(name):
    """Library icon by name, or a path to a project icon in the same format (ends in .svg)."""
    path = name if name.endswith(".svg") else os.path.join(ASSETS, name + ".svg")
    if not os.path.exists(path):
        raise SystemExit(f"schematic.py: no icon '{name}'. Available: {', '.join(icon_names())}.")
    root = ET.parse(path).getroot()
    vb = [float(v) for v in root.get("viewBox").split()]
    desc = root.find(f"{{{SVG_NS}}}desc")
    return root, vb, (desc.text if desc is not None else "")


def _recolor_map(mapping):
    """{'blue': 'purple'} -> {'#B8D8E9': '#F1D9E6', ...} over every role. A target hue that is not
    itself remapped is swapped back to the source, so a second group drawn in that hue stays distinct."""
    mapping = dict(mapping)
    for src, dst in list(mapping.items()):
        if dst not in mapping and dst != src:
            mapping[dst] = src
    out = {}
    for src, dst in mapping.items():
        for role in ROLES:
            out[STYLE["hues"][src][role].upper()] = STYLE["hues"][dst][role]
    return out


class Figure:
    def __init__(self, width, height, background=None, title=None, font=None, min_px=None):
        """font: put another family first (the style's list follows as fallbacks). min_px: raise the smallest text
        size, e.g. to 8 pt (10.67 px) when the cartoon prints beside plots."""
        self.w, self.h = width, height
        self.parts = []
        self.title = title
        fams = list(STYLE["font"]["family"])
        if font:
            fams = [font] + [f for f in fams if f.lower() != font.lower()]
        self.font = ", ".join(fams)
        self.min_px = max(STYLE["font"]["min_size_px"], min_px or 0)
        if background:
            self.parts.append(f'<rect x="0" y="0" width="{_fmt(width)}" height="{_fmt(height)}" fill="{background}"/>')

    # ---- icons -----------------------------------------------------------------------------
    def icon(self, name, x, y, width=None, height=None, scale=None, hue=None, hues=None,
             rotate=0, flip=False, anchor="center"):
        """Place an icon. (x, y) is its center (anchor='center') or top-left (anchor='topleft')."""
        root, (vx, vy, vw, vh), _ = _read_icon(name)
        if scale is None:
            scale = (width / vw) if width else (height / vh) if height else 1.0
        mapping = dict(hues or {})
        if hue:
            mapping["blue"] = hue
        cmap = _recolor_map(mapping)
        inner = []
        for child in root:
            if child.tag.endswith("desc"):
                continue
            for el in child.iter():
                for attr in ("fill", "stroke"):
                    v = el.get(attr)
                    if v and v.upper() in cmap:
                        el.set(attr, cmap[v.upper()])
                sw = el.get("stroke-width")
                if sw:
                    el.set("stroke-width", _fmt(float(sw) / scale))
            inner.append(ET.tostring(child, encoding="unicode").replace(f' xmlns="{SVG_NS}"', ""))
        if anchor == "center":
            tx, ty = x - vw * scale / 2, y - vh * scale / 2
        else:
            tx, ty = x, y
        t = f"translate({_fmt(tx)} {_fmt(ty)})"
        if rotate:
            t += f" rotate({_fmt(rotate)} {_fmt(vw*scale/2)} {_fmt(vh*scale/2)})"
        t += f" scale({_fmt(scale)})"
        if flip:
            t += f" translate({_fmt(vw)} 0) scale(-1 1)"
        self.parts.append(f'<g data-icon="{os.path.basename(name)}" transform="{t}">' + "".join(inner) + "</g>")
        return (tx, ty, vw * scale, vh * scale)

    # ---- connectors ------------------------------------------------------------------------
    def arrow(self, points, color=None, width=None, head=7.0, curved=False, dashed=False):
        """Process arrow along a polyline (or a smooth curve through the points if curved=True),
        with a filled triangular head at the last point."""
        color = color or STYLE["neutral"]["line"]
        width = width or STYLE["stroke_px"]["arrow"]
        pts = [tuple(map(float, p)) for p in points]
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        ang = math.atan2(y1 - y0, x1 - x0)
        # shorten the shaft so it ends inside the head
        sx, sy = x1 - math.cos(ang) * head * 0.8, y1 - math.sin(ang) * head * 0.8
        shaft = pts[:-1] + [(sx, sy)]
        if curved and len(shaft) >= 3:
            d = self._smooth(shaft)
        else:
            d = "M" + " L".join(f"{_fmt(a)},{_fmt(b)}" for a, b in shaft)
        dash = f' stroke-dasharray="{_fmt(width*2.5)} {_fmt(width*2)}"' if dashed else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{_fmt(width)}"{dash}/>')
        hw = head * 0.55
        p1 = (x1, y1)
        p2 = (x1 - math.cos(ang) * head + math.sin(ang) * hw, y1 - math.sin(ang) * head - math.cos(ang) * hw)
        p3 = (x1 - math.cos(ang) * head - math.sin(ang) * hw, y1 - math.sin(ang) * head + math.cos(ang) * hw)
        self.parts.append(f'<path d="M{_fmt(p1[0])},{_fmt(p1[1])} L{_fmt(p2[0])},{_fmt(p2[1])} '
                          f'L{_fmt(p3[0])},{_fmt(p3[1])} Z" fill="{color}" stroke="{color}" '
                          f'stroke-width="{_fmt(STYLE["stroke_px"]["detail"])}"/>')

    def block_arrow(self, x, y, length, thickness=14, direction="right", color=None):
        """Wide workflow arrow (main step between stages). (x, y) is the tail center."""
        color = color or STYLE["hues"]["gray"]["shade"]
        t, hl = thickness / 2, thickness * 0.9
        body = length - hl
        pts = [(0, -t), (body, -t), (body, -t * 1.9), (length, 0), (body, t * 1.9), (body, t), (0, t)]
        rot = {"right": 0, "down": 90, "left": 180, "up": 270}[direction] if isinstance(direction, str) else direction
        d = "M" + " L".join(f"{_fmt(a)},{_fmt(b)}" for a, b in pts) + " Z"
        self.parts.append(f'<path d="{d}" transform="translate({_fmt(x)} {_fmt(y)}) rotate({_fmt(rot)})" '
                          f'fill="{color}" stroke="{color}" stroke-width="{_fmt(STYLE["stroke_px"]["detail"])}"/>')

    def line(self, points, color=None, width=None, dashed=False, curved=False):
        color = color or STYLE["neutral"]["line"]
        width = width or STYLE["stroke_px"]["detail"]
        pts = [tuple(map(float, p)) for p in points]
        d = self._smooth(pts) if curved and len(pts) >= 3 else "M" + " L".join(f"{_fmt(a)},{_fmt(b)}" for a, b in pts)
        dash = ' stroke-dasharray="3 3"' if dashed else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{_fmt(width)}"{dash}/>')

    @staticmethod
    def _smooth(pts):
        d = f"M{_fmt(pts[0][0])},{_fmt(pts[0][1])}"
        for i in range(len(pts) - 1):
            p0 = pts[i - 1] if i > 0 else pts[i]
            p1, p2 = pts[i], pts[i + 1]
            p3 = pts[i + 2] if i + 2 < len(pts) else p2
            c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
            c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
            d += f" C{_fmt(c1[0])},{_fmt(c1[1])} {_fmt(c2[0])},{_fmt(c2[1])} {_fmt(p2[0])},{_fmt(p2[1])}"
        return d

    # ---- containers ------------------------------------------------------------------------
    def panel(self, x, y, w, h, hue_name="gray", outline=False):
        """Soft rounded background grouping one stage of a workflow."""
        r = STYLE["corner_radius_px"]
        stroke = (f' stroke="{hue(hue_name, "shade")}" stroke-width="{_fmt(STYLE["stroke_px"]["detail"])}"'
                  if outline else ' stroke="none"')
        self.parts.append(f'<rect x="{_fmt(x)}" y="{_fmt(y)}" width="{_fmt(w)}" height="{_fmt(h)}" rx="{r}" '
                          f'fill="{hue(hue_name, "wash")}"{stroke}/>')

    def inset(self, cx, cy, r, hue_name="gray", source=None):
        """Circular zoom inset. If source=(x, y, r0) is given, draws dashed tangent-ish lines from the
        zoomed region to the inset. Draw the inset's contents after calling this."""
        if source:
            sx, sy, r0 = source
            ang = math.atan2(cy - sy, cx - sx)
            for s in (1, -1):
                a = ang + s * math.pi / 2
                self.line([(sx + r0 * math.cos(a), sy + r0 * math.sin(a)),
                           (cx + r * math.cos(a), cy + r * math.sin(a))], color=STYLE["neutral"]["mid"], dashed=True)
            self.parts.append(f'<circle cx="{_fmt(sx)}" cy="{_fmt(sy)}" r="{_fmt(r0)}" fill="none" '
                              f'stroke="{STYLE["neutral"]["mid"]}" stroke-width="{_fmt(STYLE["stroke_px"]["detail"])}" stroke-dasharray="3 3"/>')
        self.parts.append(f'<circle cx="{_fmt(cx)}" cy="{_fmt(cy)}" r="{_fmt(r)}" fill="{hue(hue_name, "wash")}" '
                          f'stroke="{hue(hue_name, "shade")}" stroke-width="{_fmt(STYLE["stroke_px"]["outline"])}"/>')

    def divider(self, y, x0=0, x1=None):
        """Dotted horizontal separator between stages."""
        x1 = self.w if x1 is None else x1
        self.parts.append(f'<path d="M{_fmt(x0)},{_fmt(y)} L{_fmt(x1)},{_fmt(y)}" stroke="{STYLE["neutral"]["mid"]}" '
                          f'stroke-width="{_fmt(STYLE["stroke_px"]["detail"])}" stroke-dasharray="0.1 4"/>')

    # ---- text ------------------------------------------------------------------------------
    def text(self, x, y, s, size="label", anchor="middle", weight="normal", color=None, italic=False):
        """Text at baseline (x, y). size: 'label', 'title', 'panel_letter', 'min', or a number in px.
        Use '\\n' for line breaks."""
        px = {"label": STYLE["font"]["label_px"], "title": STYLE["font"]["title_px"],
              "panel_letter": STYLE["font"]["panel_letter_px"], "min": self.min_px}.get(size, size)
        color = color or STYLE["neutral"]["text"]
        style = ' font-style="italic"' if italic else ""
        lines = s.split("\n")
        tsp = "".join(f'<tspan x="{_fmt(x)}" dy="{0 if i == 0 else _fmt(px*1.2)}">{_esc(t)}</tspan>'
                      for i, t in enumerate(lines))
        self.parts.append(f'<text x="{_fmt(x)}" y="{_fmt(y)}" font-family="{self.font}" font-size="{_fmt(px)}" '
                          f'font-weight="{weight}" text-anchor="{anchor}" fill="{color}"{style}>{tsp}</text>')

    def raw(self, svg_fragment):
        """Hand-drawn SVG (paths, shapes) in the style's colors and widths."""
        self.parts.append(svg_fragment)

    def save(self, path):
        title = f"<title>{_esc(self.title)}</title>" if self.title else ""
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{_fmt(self.w)}" height="{_fmt(self.h)}" '
               f'viewBox="0 0 {_fmt(self.w)} {_fmt(self.h)}" stroke-linejoin="round" stroke-linecap="round">\n'
               + title + "\n".join(self.parts) + "\n</svg>\n")
        with open(path, "w") as fh:
            fh.write(svg)
        return path


def _sheet(path):
    names = icon_names()
    cols, cw, ch = 5, 130, 130
    rows = math.ceil(len(names) / cols)
    fig = Figure(cols * cw, rows * ch + 10, background="#FFFFFF")
    for i, n in enumerate(names):
        cx, cy = (i % cols) * cw + cw / 2, (i // cols) * ch + 55
        root, vb, _ = _read_icon(n)
        sc = min(95 / vb[2], 80 / vb[3], 1.4)
        fig.icon(n, cx, cy, scale=sc)
        fig.text(cx, (i // cols) * ch + 120, n, size="min")
    fig.save(path)
    print(f"wrote {path} ({len(names)} icons)")


def main(argv):
    if any(a in ("-h", "--help") for a in argv):
        print(__doc__)
        return 0
    if len(argv) >= 1 and argv[0] == "icons":
        for n in icon_names():
            print(f"{n:15s} {_read_icon(n)[2]}")
        return 0
    if len(argv) == 2 and argv[0] == "sheet":
        _sheet(argv[1])
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
