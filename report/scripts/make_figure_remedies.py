"""Figure "remedies" of the CV report: tasks solved with plain, with each of four published remedies, with the residual predictor
and with the residual predictor plus the length loss. Six panels show the standard goals, and two panels show the far goals.
Run: /scratch/js16012/envs/hjepa/bin/python report/scripts/make_figure_remedies.py   (from the repository root)
     optional arguments: the data file, then the output file (defaults: report/data/baselines_dec22.json and report/figures/remedies.pdf)
     An output file with an ending other than .pdf is written as an image with 200 dots per inch.
report/scripts/baselines_table.py writes the data file. This script reads it at run time and holds no result value.
Rules for a cell (they follow baselines_table.py):
- A cell is drawn when its three planner seeds have finished (n == 3). Any other cell is written as "n.f.".
  The row with both changes was never run in Reacher: a standard-goal cell of this row without any result (n == 0) is written as "not run".
- A non-empty "mark" denotes GRASP with 150 of the authors' 750 steps per planning call. It adds a double dagger to the value.
- A dagger denotes a value that was measured on the second cluster (cluster "bursting"). Reacher takes none, as all of its values are from that cluster.
- The best mean of an environment is bold (ties: all bold), among the cells that are drawn.
The three dots of a bar are planner seeds 42, 43 and 44, from top to bottom.
Rules for the far goals. The field "far" of a row holds the cells "fourroom3" and "ant5". They are the two panels on the right.
- A far cell is written as "not run" only if its "not_run" is true. GRASP was not run at far goals.
- Any other far cell is drawn when n == 3 and is written as "n.f." when n < 3.
- The marks, the rule for bold and the scale of the x axis are those of the six panels on the left.
- The script stops with an error if a far cell is missing, if its "name" is not the title of its panel, if "not_run" is not true or
  false, if n is not the number of its planner seeds (0 to 3), or if a cell with "not_run" true holds a result.
Rules for the layout:
- Each group of panels has its title above a line ("standard goals", "far goals"), and a wider gap separates the two groups.
  The light line between the remedies and the rows with the residual predictor has the same gap.
- A panel title has one or two lines. The last lines of all titles are on one row, and so are the first lines of the two-line titles.
- The x axis of a panel has labels at 0 and 100 only, because a label at 50 does not fit. The grid lines are at 50 and 100.
- The script gives a warning about the drawn figure if a value, the text of an empty cell or a line of a title leaves its panel,
  if a group title leaves its group, if two texts are closer than 0.5 points, if a text is closer than 0.5 points to a bar or to
  a seed dot, or if the drawing leaves the page."""
import json, os, sys, tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.patheffects import withStroke
from matplotlib.textpath import TextPath
from matplotlib.transforms import Bbox, blended_transform_factory

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle
from figstyle import PLAIN, RESID, NAVY, INK, MUTED, RULE
figstyle.apply()
# This script measures text to set the layout. Without hinting, a measured width is the width in the PDF. With the default hinting,
# the two differ by up to 3 points for a row label, and an image of the figure differs from the PDF.
plt.rcParams["text.hinting"] = "no_hinting"

ME = os.path.basename(__file__)
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data", "baselines_dec22.json")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "figures", "remedies.pdf")
ENVS = [("ant", "AntMaze"), ("fourroom", "FourRoom"), ("pusht", "Push-T"), ("cube", "Cube"), ("scene", "Scene"), ("reacher", "Reacher")]
FAR = [("fourroom3", "FourRoom,\nthree doors"), ("ant5", "AntMaze,\nfive cells")]   # the two lines of a title, with a space between them, are the "name" of the cell in the data file
GROUPS = [("standard goals", "env", ENVS), ("far goals", "far", FAR)]              # title of the group, field of a row in the data file, panels
PANELS = [(g, field, env, title) for g, (_, field, panels) in enumerate(GROUPS) for env, title in panels]
# Key in the data file, method, added cost, color. Plain, residual and the row with both changes keep their colors of the
# report (Figure 6 draws the row with both changes in navy). The first six colors in this order pass validate_palette.js of the
# dataviz skill on white, for neighbouring rows and for all pairs: lightness band, chroma, contrast of at least 3:1, and
# color-blind distance (worst pair 9.1, target 8). With navy as the seventh color the validator fails two checks, the lightness
# band (0.25, band 0.43 to 0.78) and the chroma floor (0.056, floor 0.10). Its color-blind distance to the blue is 31.7.
ROWS = [("plain", "plain", "", PLAIN),
        ("awm", "+ AWM", "(second training phase)", "#DA6FBA"),
        ("acid", "+ ACID", "(second model in the planner)", "#A80F39"),
        ("grasp", "+ GRASP", "(10 to 12 times the planning time)", "#7D1B9F"),
        ("skill", "+ Skill-JEPA", "(re-trained action encoder)", "#1DA871"),
        ("resid", "residual, ours", "(no added cost)", RESID),
        ("both", "residual + length loss", "(added loss term)", NAVY)]  # with ", ours" the label column is 2.15 in wide
SPLIT = 5                                           # a light line and extra space separate the rows from this index on
NOT_RUN = {"both"}                                  # rows in which a standard-goal cell without any result was never run
W, H = 7.0, 1.80                                    # inches: the exact size of the page
LEFT, RIGHT, TOP, BOTTOM = 2.5, 1.5, 28.0, 18.0     # points from the page edges to the row labels, the last panel and the axes
GAP_LABEL, GAP_PANEL, GAP_GROUP = 5.0, 3.0, 15.0    # points between the row labels and the first panel, between two panels of a group, and between the groups
FS_ROW, FS_VAL, FS_TITLE, FS_AXIS = 7.0, 6.5, 7.0, 7.0   # points; panel titles and group titles have one size, and with 7.5 points "three doors" leaves its panel
TITLE_PAD, TITLE_STEP = 2.5, 8.0                    # points from the axes to the baseline of the last line of a title, and between the baselines of its two lines
RULE_UP, GROUP_UP = 7.0, 3.0                        # points from the baseline of the first line of a two-line title to the line of a group, and from this line to the baseline of the group title
BAR, EXTRA, END = 0.60, 0.30, 0.46                  # in rows: thickness of a bar, extra space at the line, centre of the first or last row to the edge of the axes
DOT, DOT_EDGE, DOT_STEP = 2.5, 0.45, 2.15           # points: seed dot, its white edge, vertical step between the seeds
PAD_BAR, PAD_DOT = 1.6, 2.8                         # points between the end of a bar, or the last dot, and the value
MAX_LABEL_COLUMN = 2.1                              # inches
CLEAR = 0.5                                         # points: the smallest distance from a text to another text, to a bar or to a seed dot


def fail(msg):
    sys.exit("%s: error: %s" % (ME, msg))


def warn(msg):
    print("%s: warning: %s" % (ME, msg), file=sys.stderr)


def load(path):
    """One record per (method, panel), with the rules of baselines_table.py."""
    if not os.path.isfile(path):
        fail("the data file %s does not exist (report/scripts/baselines_table.py writes it)" % path)
    try:
        with open(path) as f:
            d = json.load(f)
    except ValueError as e:
        fail("the data file %s is not valid JSON (%s)" % (path, e))
    cells = {}
    for key, _, _, _ in ROWS:
        for _, field, env, title in PANELS:
            far = field == "far"
            try:
                c = d[key][field][env]
                done = c["n"] == 3
                seeds = [float(v) for _, v in sorted(c["per_planner_seed"].items())] if done else []
                mean = float(c["mean"]) if done else None
                mark, dagger = bool(c["mark"]), c["cluster"] == "bursting" and env != "reacher"
                name, not_run, found = (c["name"], c["not_run"], len(c["per_planner_seed"])) if far else (None, key in NOT_RUN and c["n"] == 0, None)
            except (KeyError, TypeError, ValueError) as e:
                fail("the cell %s / %s of %s is missing or malformed (%r)" % (key, env, path, e))
            if far and name != title.replace("\n", " "):
                fail("the far cell %s / %s of %s has the name %r, and the title of its panel is %r" % (key, env, path, name, title.replace("\n", " ")))
            if far and not isinstance(not_run, bool):
                fail("the far cell %s / %s of %s has not_run = %r, and only true and false are valid" % (key, env, path, not_run))
            if far and (type(c["n"]) is not int or not 0 <= c["n"] <= 3 or c["n"] != found):
                fail("the far cell %s / %s of %s has n = %r and %d planner seeds, and n must be their number, from 0 to 3" % (key, env, path, c["n"], found))
            if far and not_run and found:
                fail("the far cell %s / %s of %s has not_run = true and holds %d results" % (key, env, path, found))
            if done and (len(seeds) != 3 or not 0 <= min(seeds + [mean]) <= max(seeds + [mean]) <= 100):
                fail("the cell %s / %s of %s has n = 3 but not three values from 0 to 100 (mean %s, planner seeds %s)" % (key, env, path, mean, seeds))
            if done and abs(sum(seeds) / 3 - mean) > 0.051:
                warn("the mean %s of the cell %s / %s is not the mean of its planner seeds %s" % (mean, key, env, seeds))
            cells[key, env] = {"done": done, "mean": mean, "seeds": seeds, "mark": mark, "dagger": dagger, "empty": "not run" if not_run else "n.f."}
    return cells


def faces():
    """Regular and bold face of the figure font. Matplotlib does not select the bold instance of a variable font, and
    Noto Sans is one on this cluster, so the bold instance is written to a temporary static file."""
    regular = fm.FontProperties(family=plt.rcParams["font.family"])
    path = fm.findfont(regular)
    if "noto" not in os.path.basename(path).lower():
        warn("this interpreter does not find Noto Sans, the font of the report figures (it uses %s)" % os.path.basename(path))
    try:
        from fontTools.ttLib import TTFont
        from fontTools.varLib import instancer
        font = TTFont(path, recalcTimestamp=False)
        if "fvar" in font and any(a.axisTag == "wght" and a.minValue <= 700 <= a.maxValue for a in font["fvar"].axes):
            keep = tempfile.TemporaryDirectory()
            static = os.path.join(keep.name, "bold.ttf")
            instancer.instantiateVariableFont(font, {"wght": 700}, inplace=True, updateFontNames=True)
            font.save(static)
            return regular, fm.FontProperties(fname=static), keep
    except Exception as e:  # the fallback below still gives a correct figure
        warn("no bold instance of %s (%r)" % (path, e))
    bold = fm.FontProperties(family=plt.rcParams["font.family"], weight="bold")
    if fm.findfont(bold) == path:
        warn("the font has no bold face, so the best values are not bold")
    return regular, bold, None


def main():
    cells = load(DATA)
    regular, bold, keep = faces()
    fig = plt.figure(figsize=(W, H))
    rend = fig.canvas.get_renderer()
    px = fig.dpi / 72.0                                                  # pixels per point of the layout renderer
    rows = [i + (EXTRA if i >= SPLIT else 0) for i in range(len(ROWS))]
    ylim = (rows[-1] + END, -END)
    bottom, height = BOTTOM / 72 / H, 1 - (BOTTOM + TOP) / 72 / H
    pitch = height * H * 72 / (ylim[0] - ylim[1])                        # points per row
    axes = [fig.add_axes([0.5, bottom, 0.1, height]) for _ in PANELS]    # the horizontal positions are set below
    for ax in axes:
        ax.set_ylim(*ylim)

    def width(text, face, size=FS_VAL):
        probe = fig.text(0, 0, text, fontproperties=face)
        probe.set_fontsize(size)
        w = probe.get_window_extent(rend).width / px
        probe.remove()
        return w

    def ink(t):
        """Box of the glyphs of a drawn text of one line, in points. The box that matplotlib gives has the height of a full line of the font."""
        box, face = t.get_window_extent(rend), t.get_fontproperties()
        probe = fig.text(0, 0, t.get_text(), fontproperties=face)                    # the same text with its baseline on the lower edge of the page
        base = (box.y0 - probe.get_window_extent(rend).y0) / px
        probe.remove()
        glyphs = TextPath((0, 0), t.get_text(), prop=face).get_extents()             # from the start of the baseline, points
        return Bbox.from_extents(box.x0 / px + glyphs.x0, base + glyphs.y0, box.x0 / px + glyphs.x1, base + glyphs.y1)

    # Row labels, once, at the left of the first panel: the method in dark ink and its added cost in muted grey.
    at = blended_transform_factory(fig.transFigure, axes[0].transData)
    labels = []
    for (_, name, cost, _), y in zip(ROWS, rows):
        parts = [TextArea(t, textprops={"color": c, "fontsize": FS_ROW}) for t, c in ((name, INK), (cost, MUTED)) if t]
        box = AnnotationBbox(HPacker(children=parts, align="baseline", pad=0, sep=0.26 * FS_ROW), (LEFT / 72 / W, y), xycoords=at,
                             box_alignment=(0, 0.5), frameon=False, pad=0, annotation_clip=False)
        axes[0].add_artist(box)
        labels.append(box)
    fig.canvas.draw()
    column = max(b.offsetbox.get_window_extent(rend).x1 for b in labels) / px          # right end of the widest label, points
    if (column + GAP_LABEL) / 72 > MAX_LABEL_COLUMN:
        warn("the label column is %.2f in wide (limit %.2f in)" % ((column + GAP_LABEL) / 72, MAX_LABEL_COLUMN))

    # The value of each drawn cell: its text, its face (bold for the best mean of the panel) and its width in points.
    value = {}
    for _, _, env, _ in PANELS:
        drawn = [cells[key, env]["mean"] for key, _, _, _ in ROWS if cells[key, env]["done"]]
        for key, _, _, _ in ROWS:
            c = cells[key, env]
            if c["done"]:
                text = "%.1f" % c["mean"] + ("‡" if c["mark"] else "") + ("†" if c["dagger"] else "")
                face = bold if c["mean"] == max(drawn) else regular
                value[key, env] = (text, face, width(text, face))

    # Panels. One scale for all of them: a full bar with a bold value fits, and so does every value of this data file.
    x0 = column + GAP_LABEL
    gaps = [GAP_PANEL if a[0] == b[0] else GAP_GROUP for a, b in zip(PANELS, PANELS[1:])]
    wp = (W * 72 - RIGHT - x0 - sum(gaps)) / len(PANELS)                             # width of a panel, points
    left = [x0 + i * wp + sum(gaps[:i]) for i in range(len(PANELS))]                 # left edge of each panel, points
    scale = (wp - 1.0 - width("100.0", bold) - DOT / 2 - PAD_DOT) / 100.0            # points per unit of the x axis
    for (key, env), (_, _, w) in value.items():
        for reach, pad in ((cells[key, env]["mean"], PAD_BAR), (max(cells[key, env]["seeds"]), DOT / 2 + PAD_DOT)):
            if reach > 0:
                scale = min(scale, (wp - 1.0 - w - pad) / reach)
    if scale <= 0:
        fail("the panels are too narrow for the values (panel width %.1f points)" % wp)
    xmax = wp / scale
    edge = (DOT + DOT_EDGE) / 2                                                      # radius of a seed dot with its white edge, points
    texts, placed, marks = [], [], []                                                # for the checks: all texts, the texts with a right limit, the bars with their dots
    for i, ((_, _, env, title), ax) in enumerate(zip(PANELS, axes)):
        ax.set_position([left[i] / 72 / W, bottom, wp / 72 / W, height])
        ax.set_xlim(0, xmax)
        ax.set_ylim(*ylim)
        ax.grid(False)
        ax.set_yticks([])
        ax.set_xticks([0, 100])
        ax.tick_params(axis="x", labelsize=FS_VAL, labelcolor=MUTED, pad=0)
        ax.spines["bottom"].set_bounds(0, 100)
        ax.patch.set_visible(False)
        for x in (50, 100):
            ax.axvline(x, color=RULE, linewidth=0.7, zorder=0)
        lines = title.split("\n")
        for j, line in enumerate(lines):
            t = ax.annotate(line, (0, 1), xycoords="axes fraction", xytext=(0, TITLE_PAD + (len(lines) - 1 - j) * TITLE_STEP),
                            textcoords="offset points", ha="left", va="baseline", fontsize=FS_TITLE, color=INK)
            texts.append((t, 'the title line "%s" of %s' % (line, env)))
            placed.append((t, left[i] + wp, 'the title line "%s" of %s' % (line, env), "panel"))
        for (key, _, _, color), y in zip(ROWS, rows):
            c, name = cells[key, env], "%s / %s" % (key, env)
            if not c["done"]:
                t = ax.annotate(c["empty"], (0, y), xytext=(0.8, -0.34 * FS_VAL), textcoords="offset points", ha="left", va="baseline",
                                fontsize=FS_VAL, color=MUTED)
                texts.append((t, "the text of the empty cell " + name))
                placed.append((t, left[i] + wp, "the text of the empty cell " + name, "panel"))
                continue
            ax.barh(y, c["mean"], height=BAR, color=color, linewidth=0, zorder=2)
            ax.scatter(c["seeds"], [y + (j - 1) * DOT_STEP / pitch for j in range(3)], s=DOT ** 2, facecolor=INK, edgecolor="white",
                       linewidth=DOT_EDGE, zorder=3, clip_on=False)
            text, face, _ = value[key, env]
            start = max(c["mean"] + PAD_BAR / scale, max(c["seeds"]) + (DOT / 2 + PAD_DOT) / scale)
            t = ax.annotate(text, (start, y), xytext=(0, -0.34 * FS_VAL), textcoords="offset points", ha="left", va="baseline",
                            color=INK, fontproperties=face, zorder=2.5, path_effects=[withStroke(linewidth=1.8, foreground="white")])
            t.set_fontsize(FS_VAL)
            texts.append((t, "the value of " + name))
            placed.append((t, left[i] + wp, "the value of " + name, "panel"))
            marks.append((ax, y, left[i] + min(0.0, min(c["seeds"]) * scale - edge), left[i] + max(c["mean"] * scale, max(c["seeds"]) * scale + edge),
                          "the bar and the dots of " + name))

    # A line above each group of panels, with the title of the group on it. The light line between the remedies and the rows with
    # the residual predictor has the same gap between the groups. One axis label under the eight panels.
    yrule = (H * 72 - TOP + TITLE_PAD + (max(len(title.split("\n")) for _, _, _, title in PANELS) - 1) * TITLE_STEP + RULE_UP) / 72 / H
    ysep = axes[0].transData.transform((0, (rows[SPLIT - 1] + rows[SPLIT]) / 2))[1] / fig.dpi / H
    for g, (name, _, _) in enumerate(GROUPS):
        a = min(left[i] for i, p in enumerate(PANELS) if p[0] == g)                  # left and right edge of the group, points
        b = max(left[i] for i, p in enumerate(PANELS) if p[0] == g) + wp
        fig.add_artist(Line2D([a / 72 / W, b / 72 / W], [yrule, yrule], transform=fig.transFigure, color=MUTED, linewidth=0.5))
        fig.add_artist(Line2D([(LEFT if g == 0 else a) / 72 / W, b / 72 / W], [ysep, ysep], transform=fig.transFigure, color=RULE, linewidth=0.7))
        t = fig.text(a / 72 / W, yrule + GROUP_UP / 72 / H, name, ha="left", va="baseline", fontsize=FS_TITLE, color=MUTED)
        texts.append((t, 'the group title "%s"' % name))
        placed.append((t, b, 'the group title "%s"' % name, "group"))
    centre = (left[0] + left[-1] + 100 * scale) / 2
    t = fig.text(centre / 72 / W, 3.0 / 72 / H, "tasks solved (%)", ha="center", va="baseline", fontsize=FS_AXIS, color=MUTED)
    texts.append((t, "the axis label"))

    # Checks on the drawn figure: no text leaves its panel, no text is close to another text, to a bar or to a seed dot, and nothing leaves the page.
    fig.canvas.draw()
    for t, limit, name, frame in placed:
        if t.get_window_extent(rend).x1 / px > limit + 0.5:
            warn("%s leaves its %s" % (name, frame))
    boxes = [(name, ink(t)) for t, name in texts]
    boxes += [("the tick label %s of %s" % (t.get_text(), env), ink(t)) for (_, _, env, _), ax in zip(PANELS, axes) for t in ax.get_xticklabels()]
    boxes += [("the label of the row %s" % key, Bbox(part.get_window_extent(rend).get_points() / px))
              for (key, _, _, _), label in zip(ROWS, labels) for part in label.offsetbox.get_children()]
    blocks = []
    for ax, y, x_lo, x_hi, name in marks:
        yc, half = ax.transData.transform((0, y))[1] / px, max(BAR * pitch / 2, DOT_STEP + edge)
        blocks.append((name, Bbox.from_extents(x_lo, yc - half, x_hi, yc + half)))
    for k, (name, box) in enumerate(boxes):
        for other, b in boxes[k + 1:] + blocks:
            if min(box.x1, b.x1) - max(box.x0, b.x0) > -CLEAR and min(box.y1, b.y1) - max(box.y0, b.y0) > -CLEAR:
                warn("%s and %s are closer than %.1f points" % (name, other, CLEAR))
    tight = fig.get_tightbbox(rend)
    if tight.x0 < -0.005 or tight.y0 < -0.005 or tight.x1 > W + 0.005 or tight.y1 > H + 0.005:
        warn("the drawing (%.2f to %.2f in, %.2f to %.2f in) leaves the page of %.2f x %.2f in" % (tight.x0, tight.x1, tight.y0, tight.y1, W, H))

    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    pdf = OUT.lower().endswith(".pdf")
    fig.savefig(OUT, bbox_inches=Bbox([[0, 0], [W, H]]), dpi=None if pdf else 200, metadata={"CreationDate": None} if pdf else None)
    plt.close(fig)
    if keep is not None:
        keep.cleanup()
    listed = {text: ", ".join("%s/%s" % (k, e) for k, _, _, _ in ROWS for _, _, e, _ in PANELS if not cells[k, e]["done"] and cells[k, e]["empty"] == text)
              for text in ("n.f.", "not run")}
    print("wrote %s (%.2f x %.2f in; label column %.2f in; x axis to %.0f; n.f.: %s; not run: %s)" % (
        os.path.relpath(OUT), W, H, (column + GAP_LABEL) / 72, xmax, listed["n.f."] or "none", listed["not run"] or "none"))


if __name__ == "__main__":
    main()
