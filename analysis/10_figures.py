# 10_figures.py: the figures of Study 1 (paper Figures 2, 3, 4; two figures of the Supplement), the portraits of the key
# thinkers (Figure 5), and the assembly of Figures 7 and 8 from the panels of 09_figures.R.
# Names used in the paper: Main = pair D0, Godless = pair P0 (no religious vocabulary), Nine pairs = M1-M9 combined (Mmax).
#
# Reads:   results/tables/ (Study 1 tables, justifications), results/figures/ (panels of 7 and 8), materials/portraits/
# Writes:  results/figures/{fig2, fig3, fig4, fig5, fig7, fig8, figS_embedding_gpt, figS_embedding_gpt_time}.png
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image, ImageChops, ImageDraw
from scipy import stats

from common import FIGURES, GREY, INWARD, NAVY, OUTWARD, PURPLE, TABLES, loess_band, style


def table(name):
    return pd.read_csv(f"{TABLES}/{name}.csv")


def save(fig, name, dpi=170, tight=True):
    fig.savefig(f"{FIGURES}/{name}.png", dpi=dpi, **({"bbox_inches": "tight"} if tight else {}))
    plt.close(fig)


def letter(fig, axis, text, dx, y=.985):
    fig.text(axis.get_position().x0 - dx, y, text, fontsize=24, fontweight="bold", va="top")


# crops chosen by hand: (centre x, top, width) as fractions of the image; height follows the 3:4 ratio
CROPS = {"confucius": (.50, .03, .52), "aquinas": (.42, .08, .50), "augustine": (.62, .08, .50), "boethius": (.52, .10, .22),
         "bunyan": (.50, .02, .42), "lucretius": (.50, .05, .60), "tolstoy": (.52, .02, .75), "laozi": (.47, .12, .65)}


def portrait(slug, ring, w=96, h=128):
    """Rectangular 3:4 portrait cropped from the top of the image, with a coloured frame."""
    im = Image.open(f"data/portraits/{slug}.jpg")
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        background = Image.new("RGBA", im.size, (255, 255, 255, 255))
        background.alpha_composite(im)
        im = background
    im = im.convert("RGB")
    W, H = im.size
    if slug in CROPS:
        centre, top, fraction = CROPS[slug]
        cw = int(W * fraction)
        ch = int(cw * h / w)
        left, t = min(max(int(W * centre - cw / 2), 0), W - cw), int(H * top)
        im = im.crop((left, t, left + cw, min(t + ch, H))).resize((w, h))
    else:
        cw = min(W, int(H * w / h))
        left = (W - cw) // 2
        im = im.crop((left, 0, left + cw, min(int(cw * h / w), H))).resize((w, h))
    ImageDraw.Draw(im).rectangle((0, 0, w - 1, h - 1), outline=ring, width=5)
    return np.asarray(im)


h1 = table("h1").set_index("model")
h2 = table("h2").set_index("model")
A = table("author_scores_openai")
B = table("author_scores_bge")
W = A[A.in_window & A.date.notna()].copy()
W["z"] = (W.score_D0 - W.score_D0.mean()) / W.score_D0.std(ddof=1)

# ------------------------------------------------------------------ Figure 2: rise over the primary window and its specificity
null = table("null_slopes")
fig = plt.figure(figsize=(17, 5.2), facecolor="white")
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=.28, left=.06, right=.99, top=.9, bottom=.14)
ax = fig.add_subplot(gs[0, 0])
style(ax)
ax.scatter(W.date, W.z, s=9, color=INWARD, alpha=.22, linewidths=0)
decades = W.assign(decade=(W.date // 10 * 10).astype(int)).groupby("decade").z.mean()
ax.plot(decades.index + 5, decades.values, "-o", color=NAVY, ms=5, lw=1.8, label="decade mean")
line = np.polyfit(W.date / 100, W.z, 1)
xs = np.array([1740, 1949])
ax.plot(xs, np.polyval(line, xs / 100), color=OUTWARD, lw=2.4, label="OLS")
main = h1.loc["openai"]
ax.text(.03, .96, f"slope = {main.slope:.2f} SD per century\n95% CI [{main.lo:.2f}, {main.hi:.2f}]\nn = {len(W):,} authors",
        transform=ax.transAxes, va="top", fontsize=10.5)
ax.set_xlabel("Date (author birth year + 35)", color=GREY)
ax.set_ylabel("Main score (author level, standardised)", color=GREY)
ax.legend(loc="lower right", frameon=False)
axb, axc = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
style(axb, "y")
style(axc, "y")
for model, colour, label in (("openai", OUTWARD, "OpenAI"), ("bge", INWARD, "bge-m3")):
    n = null[null.model == model]
    axb.hist(n[n.kind == "random direction"].slope, bins=50, color=colour, alpha=.4, edgecolor="white",
             label=f"{label}: {h2.loc[model].random_share_abs_ge:.1%} of |slopes| >= Main")
    axb.axvline(h1.loc[model].slope, color=colour, lw=2.8)
    axc.hist(n[n.kind == "permuted dates"].slope, bins=60, color=colour, alpha=.4, edgecolor="white",
             label=f"{label}: p = {h2.loc[model].perm_p:.4f}")
    axc.axvline(h1.loc[model].slope, color=colour, lw=2.8)
axb.set_xlabel("Slope of 1,000 random directions (SD per century)", color=GREY)
axb.set_ylabel("Directions", color=GREY)
axc.set_xlabel("Slope after permuting dates (10,000 permutations)", color=GREY)
axc.set_ylabel("Permutations", color=GREY)
axb.legend(loc="upper left", frameon=False, fontsize=9)
axc.legend(loc="upper left", frameon=False, fontsize=9)
fig.canvas.draw()
for a, text in ((ax, "a"), (axb, "b"), (axc, "c")):
    letter(fig, a, text, .045)
save(fig, "fig2", dpi=150)

# ------------------------------------------------------------------ Figure 3: thirty well-known authors
canonical = table("canonical_authors")
C = canonical[(canonical.metric == "D0") & (canonical.model == "openai")].sort_values("mean", ascending=False).reset_index(drop=True)
auc = table("auc").set_index(["model", "pair"]).auc[("openai", "D0")]
fig, ax = plt.subplots(figsize=(7.2, 8.8), facecolor="white")
style(ax, "x")
xmin = C.lo.min() - .95
for i, r in C.iterrows():
    colour = INWARD if r.group == "expected inward" else OUTWARD
    ax.plot([r.lo, r.hi], [i, i], color=colour, lw=2.6, solid_capstyle="round", zorder=2)
    ax.plot(r["mean"], i, "o", ms=8, color=colour, zorder=3)
    slug = r.author.lower().replace(" ", "_").replace(".", "")
    ax.add_artist(AnnotationBbox(OffsetImage(portrait(slug, colour), zoom=.165), (xmin + .05, i), frameon=False, box_alignment=(0, .5)))
    ax.text(xmin + .27, i, r.author, va="center", ha="left", fontsize=10, color="#222222")
ax.axvline(0, color="#cccccc", lw=1.2, zorder=1)
ax.set_xlim(xmin, C.hi.max() + .1)
ax.set_ylim(len(C) - .4, -.8)
ax.set_yticks([])
ax.set_xlabel("Author mean of the standardised Main score (95% bootstrap CI over passages)", fontsize=10, color=GREY)
dot = lambda colour, label: plt.Line2D([], [], marker="o", ls="", color=colour, label=label)
ax.legend(handles=[dot(INWARD, "expected inward"), dot(OUTWARD, "expected outward")], loc="lower right", frameon=False, fontsize=11)
ax.set_title(f"{len(C)} canonical authors on the inward-outward axis (Main pair, AUC {auc:.2f})", loc="left", fontsize=13, fontweight="bold")
fig.tight_layout()
save(fig, "fig3")

# ------------------------------------------------------------------ Figure 4: robustness (a) and correlations between variants (b)
ROWS = [("Main", None), ("Godless", "P0"), ("Nine pairs", "nine pairs (max |cos|)"), ("Weighted by passages", "weighted by n passages"),
        ("At least 50 passages", "authors with >= 50 passages"), ("At least 5 books per decade\n(1680-1949)", "window min 5 books"),
        ("At least 20 books per decade\n(1790-1929)", "window min 20 books")]
robust = table("robustness").set_index(["model", "check"])
fig = plt.figure(figsize=(15, 6.4), facecolor="white")
gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1], wspace=.28, left=.14, right=.97, top=.86, bottom=.14)
ax, axm = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
style(ax, "x")
for k, (model, colour, label) in enumerate((("openai", INWARD, "OpenAI"), ("bge", OUTWARD, "bge-m3"))):
    for i, (name, key) in enumerate(ROWS):
        r = h1.loc[model] if key is None else robust.loc[(model, key)]
        y = i + (-.17 if k == 0 else .17)
        ax.plot([r.lo, r.hi], [y, y], color=colour, lw=3, solid_capstyle="round")
        ax.plot(r.slope, y, "o", color=colour, ms=8, label=label if i == 0 else None)
ax.axvline(0, color="black", lw=1)
ax.set_yticks(range(len(ROWS)))
ax.set_yticklabels([r[0] for r in ROWS], fontsize=11)
ax.set_ylim(len(ROWS) - .4, -.6)
ax.set_xlabel("Slope per century (SD of the author score, 95% CI)", fontsize=11, color=GREY)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=11)
ax.set_box_aspect(1)
window_a = A[A.in_window].set_index("author")
window_b = B[B.in_window].set_index("author").loc[window_a.index]
variants = {"score_D0": "Main", "score_P0": "Godless", "score_Mmax": "Nine pairs"}
R = pd.DataFrame({f"{v} | {m}": d[k].values for m, d in (("OpenAI", window_a), ("bge-m3", window_b))
                  for k, v in variants.items()}).corr(method="spearman")
R.to_csv(f"{TABLES}/variant_correlations.csv")
im = axm.imshow(R.values, cmap="RdBu_r", vmin=-1, vmax=1)
for i in range(6):
    for j in range(6):
        v = R.values[i, j]
        axm.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=11.5, fontweight="bold", color="white" if abs(v) > .75 else "#111111")
labels = [c.replace(" | ", "\n") for c in R.columns]
axm.set_xticks(range(6))
axm.set_xticklabels(labels, fontsize=9.5)
axm.set_yticks(range(6))
axm.set_yticklabels(labels, fontsize=9)
axm.xaxis.tick_top()
axm.tick_params(length=0)
for spine in axm.spines.values():
    spine.set_visible(False)
axm.axhline(2.5, color="white", lw=4)
axm.axvline(2.5, color="white", lw=4)
cb = fig.colorbar(im, ax=axm, fraction=.046, pad=.03)
cb.set_label("Spearman correlation", fontsize=10)
cb.set_ticks([-1, -.5, 0, .5, 1])
cb.outline.set_visible(False)
axm.set_box_aspect(1)
fig.canvas.draw()
letter(fig, ax, "a", .115, .965)
letter(fig, axm, "b", .035, .965)
save(fig, "fig4", dpi=150)

# ------------------------------------------------------------------ Figure 5: name-only scores of the key thinkers of Table 2
scores = table("justifications").set_index("name_en")
KEY = [("Laozi", "Laozi"), ("Confucius", "Confucius"), ("Plato", "Plato"), ("Aristotle", "Aristotle"), ("Zeno", "Zeno of Citium"),
       ("Augustine", "Augustine of Hippo"), ("Descartes", "René Descartes"), ("Kant", "Immanuel Kant"),
       ("Fichte", "Johann Gottlieb Fichte"), ("Kierkegaard", "Søren Kierkegaard"), ("Nietzsche", "Friedrich Nietzsche"),
       ("Sartre", "Jean-Paul Sartre")]
fig, ax = plt.subplots(figsize=(12.5, 5.2), facecolor="white")
style(ax, "y")
years = []
for i, (short, name) in enumerate(KEY):
    year, s = int(scores.impact_year[name]), int(scores.inwardness_score[name])
    years.append(f"{short}\n{-year} BCE" if year < 0 else f"{short}\n{year} CE")
    colour = INWARD if s > 4 else (OUTWARD if s < 4 else GREY)
    ax.add_artist(AnnotationBbox(OffsetImage(portrait(short.lower(), colour), zoom=.55), (i, s), frameon=False))
    ax.text(i, s - 1.07, f"score {s}", ha="center", va="center", fontsize=11, fontweight="bold", color=colour)
ax.set_xlim(-.7, len(KEY) - .3)
ax.set_ylim(.4, 8.1)
ax.set_yticks(range(1, 8))
ax.set_xticks(range(len(KEY)))
ax.set_xticklabels(years, fontsize=9)
ax.set_ylabel("Name-only inwardness score (GPT-4o, 1-7)", color=GREY)
ax.axhline(4, color="#dddddd", lw=1.2, ls="--", zorder=0)
fig.text(.5, -.02, "Thinkers in chronological order of impact year (birth + 35); the horizontal axis is not to scale.",
         ha="center", fontsize=9, color=GREY)
fig.tight_layout()
save(fig, "fig5")

# ------------------------------------------------------------------ Figure 7: the three validation panels side by side
fig = plt.figure(figsize=(18, 5.6), facecolor="white")
gs = fig.add_gridspec(1, 3, wspace=.04, width_ratios=[1, 1, 1.45])
for k, text in enumerate("abc"):
    ax = fig.add_subplot(gs[0, k])
    ax.imshow(Image.open(f"{FIGURES}/fig7{text}.png").convert("RGB"))
    ax.axis("off")
    ax.text(0, 1.0, text, transform=ax.transAxes, fontsize=24, fontweight="bold", va="bottom", ha="left")
save(fig, "fig7", dpi=150)


# ------------------------------------------------------------------ Figure 8: schools (a) and the twentieth century (b)
def trim(im, pad=12):
    box = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    return im.crop((max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, im.width), min(box[3] + pad, im.height)))


height, gap = 1400, 160
panels = [trim(Image.open(f"{FIGURES}/fig8{k}.png").convert("RGB")) for k in "ab"]
panels = [im.resize((int(im.width * height / im.height), height)) for im in panels]
canvas = Image.new("RGB", (panels[0].width + gap + panels[1].width, height + 120), "white")
canvas.paste(panels[0], (0, 120))
canvas.paste(panels[1], (panels[0].width + gap, 120))
fig = plt.figure(figsize=(canvas.width / 150, canvas.height / 150), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(canvas)
ax.axis("off")
for text, x in (("a", 10), ("b", panels[0].width + gap + 10)):
    ax.text(x, 100, text, fontsize=26, fontweight="bold", va="bottom", ha="left")
save(fig, "fig8", dpi=150, tight=False)

# ------------------------------------------------------------------ Supplement: embeddings against GPT-4o
both = table("gpt_authors")
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), facecolor="white")
rng = np.random.default_rng(1)
for ax, (column, label) in zip(axes, [("nameonly", "GPT-4o name-only score (1-7)"),
                                      ("gpt_mean", "Mean GPT-4o score of the author's passages (no name)")]):
    style(ax)
    d = both.dropna(subset=[column])
    x = d[column].values + (rng.uniform(-.1, .1, len(d)) if column == "nameonly" else 0)
    y = d.score_D0.values
    ax.scatter(x, y, s=34, color=INWARD, alpha=.45, edgecolor=INWARD)
    line = np.polyfit(d[column], y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, np.polyval(line, xs), color=OUTWARD, lw=2.6)
    ax.text(.98, .03, f"Spearman ρ = {stats.spearmanr(d[column], y)[0]:.2f}, n = {len(d)} authors", transform=ax.transAxes,
            ha="right", fontsize=11)
    ax.set_xlabel(label, fontsize=11)
    ax.set_ylabel("Embedding score, Main (standardised)", fontsize=11)
fig.tight_layout()
save(fig, "figS_embedding_gpt", tight=False)

fig, ax = plt.subplots(figsize=(11, 6.2), facecolor="white")
style(ax)
d = both[both.impact_year > 1000].dropna(subset=["nameonly"])
standard = lambda v: (v - v.mean()) / v.std()
for column, label, colour in [("score_D0", "Embedding, Main", INWARD), ("gpt_mean", "GPT-4o, mean of passages", PURPLE),
                              ("nameonly", "GPT-4o, name-only", OUTWARD)]:
    ax.scatter(d.impact_year, standard(d[column]), s=22, color=colour, alpha=.3)
    loess_band(ax, d.impact_year.values, standard(d[column]).values, colour, label=label, frac=.7)
ax.set_xlabel("Impact year", fontsize=12)
ax.set_ylabel("Score (standardised)", fontsize=12)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
save(fig, "figS_embedding_gpt_time", tight=False)
