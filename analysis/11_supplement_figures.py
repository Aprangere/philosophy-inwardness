# 11_supplement_figures.py: the flowcharts and summary figures of the Supplement. Every number drawn is read from the result
# tables written by the earlier scripts.
#
# Reads:   results/tables/
# Writes:  results/figures/figS_{summary, embedding_fullspan, cleaning_flow, sample_flow, matching_flow, correction_scheme, correction,
#          interval_width, convergence, name_cue, embedding_flow, regions, dating}.png
import ast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import FIGURES, GREY, INWARD, OUTWARD, TABLES, loess_band, style

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
WIDTH, DPI = 6.7, 220                         # inches: the text width of the Word document, so that font sizes stay true
INK, MUTED, EDGE = "#222222", "#6b6a66", "#8a8984"
FILL = {"plain": "#ffffff", "names": "#fbe9e3", "texts": "#e3eef2", "out": "#f1f0ed"}


def table(name):
    return pd.read_csv(f"{TABLES}/{name}.csv")


def save(fig, name):
    fig.savefig(f"{FIGURES}/figS_{name}.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


numbers = table("numbers").set_index(["topic", "quantity"]).value


def number(topic, quantity):
    return numbers[(topic, quantity)]


n = lambda v: f"{int(v):,}"


# ------------------------------------------------------------------ flowchart helpers (coordinates are inches)
def canvas(height):
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(height, 0)                    # y grows downwards, as one reads
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, text="", kind="plain", bold=True):
    """Box with its top-left corner at (x, y): a bold title and optional smaller lines."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=FILL[kind], ec=EDGE, lw=.8))
    if text:
        ax.text(x + w / 2, y + .09, title, ha="center", va="top", fontsize=8.5, fontweight="bold", color=INK, linespacing=1.25)
        ax.text(x + w / 2, y + .09 + .17 * (title.count("\n") + 1), text, ha="center", va="top", fontsize=7.8, color=INK, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=8.5 if bold else 8, fontweight="bold" if bold else "normal",
                color=INK, linespacing=1.3)


def arrow(ax, start, end, label="", dx=.08):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, lw=.9, color=EDGE, shrinkA=0, shrinkB=0))
    if label:
        ax.text((start[0] + end[0]) / 2 + dx, (start[1] + end[1]) / 2, label, ha="left", va="center", fontsize=7.5, color=MUTED)


def funnel(steps, name, kind, step_height=.50, gap=.30):
    """Vertical chain of boxes; each step may remove thinkers, shown in a side box."""
    height = len(steps) * (step_height + gap) - gap + .1
    fig, ax = canvas(height)
    y = .05
    for i, (title, text, removed) in enumerate(steps):
        box(ax, .5, y, 2.7, step_height, title, text, kind if i == len(steps) - 1 else "plain")
        if i < len(steps) - 1:
            arrow(ax, (1.85, y + step_height), (1.85, y + step_height + gap))
            if removed:
                mid = y + step_height + gap / 2
                ax.plot([1.85, 3.65], [mid, mid], color=EDGE, lw=.8)
                arrow(ax, (3.5, mid), (3.7, mid))
                box(ax, 3.7, mid - .2, 2.9, .4, removed, kind="out", bold=False)
        y += step_height + gap
    save(fig, name)


# ------------------------------------------------------------------ the year slope under every analysis of the name-only scores
checks = table("checks").set_index("check")
sens = table("sensitivity").set_index(["sample", "random_effects"])
raw = table("raw_vs_clean").set_index("check")
random = table("random_effects").set_index("structure")
regions = table("regional_slopes").set_index("macro_region")
ppi = table("correction").set_index(["window", "method"])
without = table("no_occupation").set_index("model")
Z = 1.96
REGION = {"Middle-East and Africa (MENA)": "Middle East and North Africa"}


def from_se(b, se):
    return b, b - Z * se, b + Z * se


def check(name):
    return from_se(checks.estimate[name], checks.se[name])


main = from_se(random.b["Random intercepts (main)"], random.se["Random intercepts (main)"])
strict = sens.loc[("without NO and UNSURE", "intercepts")]
corrected = lambda w: tuple(ppi.loc[(w, "ppi_py PPI++ (main)"), ["slope_nameonly_scale", "ci_low_nameonly_scale", "ci_high_nameonly_scale"]])
GROUPS = [
    ("Main model", [("Impact year ≥ 1000, 4,758 thinkers", main)]),
    ("Model choices", [("Random slopes by region", from_se(random.b["Correlated random slopes"], random.se["Correlated random slopes"])),
                            ("Without occupation controls", tuple(without.loc["year only", ["b", "ci_low", "ci_high"]])),
                            ("Stricter homonym cleaning", from_se(strict.b, strict.se))]),
    ("Macro-regions", [(REGION.get(r, r), (regions.b[r], regions.ci_low[r], regions.ci_high[r])) for r in
                              ["Western Europe", "North America", "Eastern Europe", "Asia", "Middle-East and Africa (MENA)"]]),
    ("Countries, no controls", [("United Kingdom", check("Year slope, United Kingdom")), ("Germany", check("Year slope, Germany")),
                                       ("France", check("Year slope, France"))]),
    ("Sources of the Self, no occupation controls",
     [("Thinkers the book leaves out", check("Year slope, not discussed in Sources of the Self")),
      ("Thinkers the book discusses", check("Year slope, discussed in Sources of the Self"))]),
    ("Three models, 289 thinkers, no controls", [("GPT-4o", check("Cross-model year slope, GPT-4o")),
                                                 ("Claude Haiku 4.5", check("Cross-model year slope, Claude Haiku 4.5")),
                                                 ("Mistral Large", check("Cross-model year slope, Mistral Large"))]),
    ("Corrected with the texts, no controls", [("From 1000 CE", corrected("post-1000")), ("1000–1950 CE", corrected("1000-1950"))])]
rows = sum(len(g[1]) + 1 for g in GROUPS)
fig, ax = plt.subplots(figsize=(WIDTH, .205 * rows + .5))
style(ax, "x")
y, ticks, labels, heads = 0, [], [], []
for head, items in GROUPS:
    heads.append((y, head))
    y += 1
    for label, (b, lo, hi) in items:
        colour = INWARD if head == "Main model" else GREY
        ax.plot([lo, hi], [y, y], color=colour, lw=2, solid_capstyle="round")
        ax.plot(b, y, "o", color=colour, ms=5 if head != "Main model" else 7)
        ax.text(.80, y, f"{b:.2f}", va="center", ha="right", fontsize=7.8, color=INK, transform=ax.get_yaxis_transform(which="grid") if False else ax.transData)
        ticks.append(y)
        labels.append(label)
        y += 1
ax.axvline(0, color=INK, lw=1)
ax.axvline(main[0], color=INWARD, lw=.8, ls="--", zorder=0)
ax.set_yticks(ticks)
ax.set_yticklabels(labels, fontsize=7.8)
for pos, head in heads:
    ax.text(-.02, pos, head, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8, fontweight="bold", color=INK)
ax.set_ylim(y - .4, -.6)
ax.set_xlim(-.03, .81)
ax.set_xlabel("Rise in inwardness per century (points on the 1–7 scale, 95% CI)", color=GREY)
save(fig, "summary")

# ------------------------------------------------------------------ cleaning of homonyms
shared = table("shared_names").query("not outcome.str.contains('unique name')").drop_duplicates("name_en").action.value_counts()
assert int(shared.sum()) == 41
answers = ast.literal_eval(number("cleaning", "verification answers"))
review = ast.literal_eval(number("cleaning", "review decisions"))
flow = table("funnel").set_index("step").thinkers
raw_n, clean_n = int(number("cleaning", "raw: thinkers")), int(number("cleaning", "clean: thinkers"))
dropped = review["substitution: drop"]
corrected_n = clean_n + dropped
controls = number("cleaning", "positive controls detected").replace(" / ", " of ")
fig, ax = canvas(7.05)
box(ax, 1.9, .05, 2.9, .42, f"Annotated sample: {n(raw_n)} thinkers")
arrow(ax, (2.4, .47), (1.7, .72))
arrow(ax, (4.3, .47), (5.0, .72))
box(ax, .15, .72, 3.1, .95, "Step 1: names shared by several entries",
    f"{int(shared.sum())} names\nscore moved to another entry: {shared['reassign']}\nentry already right: {shared['keep']}\nname dropped: {shared['drop']}")
box(ax, 3.45, .72, 3.1, .95, "Step 2: periods that do not match",
    "all names screened for a justification\nthat contradicts the impact year\n11 names dropped")
arrow(ax, (1.7, 1.67), (2.4, 1.92))
arrow(ax, (5.0, 1.67), (4.3, 1.92))
box(ax, 1.9, 1.92, 2.9, .42, f"{n(corrected_n)} thinkers")
arrow(ax, (3.35, 2.34), (3.35, 2.59))
box(ax, .15, 2.59, 6.4, .62, "Step 3: does each justification describe the right person?  (GPT-4o)",
    f"asked about all {n(corrected_n)} thinkers   (control: {controls} known errors detected)")
passed = answers["YES"] + answers["UNSURE"]
kept_no = answers["NO"] - dropped
assert passed + kept_no == clean_n
arrow(ax, (1.7, 3.21), (1.7, 3.55))
arrow(ax, (5.0, 3.21), (5.0, 3.55))
box(ax, .15, 3.55, 3.1, .78, f"Yes or unsure: {n(passed)}", f"yes {n(answers['YES'])}, unsure {answers['UNSURE']}\nall kept")
box(ax, 3.45, 3.55, 3.1, .78, f"No: {answers['NO']}", "each one read by hand")
arrow(ax, (5.0, 4.33), (5.0, 4.62))
box(ax, 3.45, 4.62, 3.1, .95, "Result of the reading",
    f"someone else: {dropped}  → dropped\nright person, wrong record: {review['right person, metadata error: keep']}  → kept\n"
    f"uncertain: {review['uncertain']}, no score: {review['no score']}  → kept")
box(ax, 1.0, 6.35, 4.7, .58, f"Clean sample: {n(clean_n)} thinkers", f"{n(passed)} + {kept_no}, used in every analysis", "names")
arrow(ax, (1.7, 4.33), (1.7, 6.35), f"{n(passed)} kept")
arrow(ax, (4.4, 5.57), (4.4, 6.35), f"{kept_no} kept")
ax.plot([5.95, 5.95], [5.57, 5.86], color=EDGE, lw=.8)
arrow(ax, (5.95, 5.8), (5.95, 5.95))
box(ax, 5.35, 5.95, 1.2, .34, f"{dropped} dropped", kind="out", bold=False)
save(fig, "cleaning_flow")

# ------------------------------------------------------------------ from the database query to the main model
v = [int(flow[k]) for k in flow.index]
funnel([(f"{n(v[0])} individuals", "query of the Cultura database", f"− {n(v[0] - v[1])}: no region or impact year"),
        (f"{n(v[1])}", "with a region and an impact year", f"− {n(v[1] - v[2])}: familiarity score below 4"),
        (f"{n(v[2])}", "well known to the model", f"− {v[2] - v[3]}: same name as another entry"),
        (f"{n(v[3])}", "one entry per name", f"− {v[3] - v[4]}: namesake scored instead (cleaning)"),
        (f"{n(v[4])}", "clean sample", f"− {v[4] - v[5]}: the model gave no score"),
        (f"{n(v[5])}", "with an inwardness score", f"− {v[5] - v[6]}: before 1000 CE or no region"),
        (f"{n(v[6])} thinkers", "main model", "")], "sample_flow", "names", step_height=.46, gap=.34)

# ------------------------------------------------------------------ matching thinkers to their texts
thinkers, books = number("matching", "matched thinkers / books").split(" / ")
authors_n = int(number("matching", "authors with texts / years").split(" / ")[0])
passages_n, scored_n, kept_authors = number("agreement", "passages / scored / authors").split(" / ")
few = int(number("matching", "authors with fewer than 50 scored passages"))
unscored = int(number("matching", "authors with 50 scored passages but no name-only score"))
audit_n = int(number("agreement", "rho name-only vs passage mean, authors with >= 50 passages").split("n = ")[1].split(",")[0])
kept_authors, thinkers = int(kept_authors), int(thinkers)
assert kept_authors - few - unscored == audit_n
retained = int(table("funnel").set_index("step").thinkers["familiarity score >= 4"])
fig, ax = canvas(6.73)
box(ax, 1.0, .05, 4.7, .5, f"{n(retained)} thinkers retained by the familiarity filter", "each searched for in Project Gutenberg")
for i, (title, key) in enumerate([("Gutenberg author ID\nin Wikidata", "wikidata"), ("Same Wikipedia\npage", "wikipedia"),
                                  ("Same name and birth\nyear, checked by hand", "name_year")]):
    arrow(ax, (3.35 + (i - 1) * 1.3, .55), (1.15 + i * 2.15, .83))
    box(ax, .15 + i * 2.15, .83, 2.0, .68, title, f"{number('matching', f'thinkers matched by {key}')} thinkers")
    arrow(ax, (1.15 + i * 2.15, 1.51), (2.0 + (i - 1) * .5, 1.82))
steps = [(f"{thinkers} thinkers matched", f"{n(books)} books", f"− {thinkers - authors_n}: no text of their own"),
         (f"{authors_n} authors, all used", "up to 200 passages each, drawn at random\nfirst batch 206 authors, second batch 194",
          f"− {authors_n - kept_authors}: namesake of the thinker"),
         (f"{kept_authors} authors, {n(passages_n)} passages", f"scored without the author’s name\n{n(scored_n)} received a score",
          f"− {few}: under 50 scored passages"),
         (f"{kept_authors - few} authors", "at least 50 scored passages", f"− {unscored}: no score from the name"),
         (f"Audit: {audit_n} authors", f"a text score and a name-only score\n{int(ppi.n_audit[('post-1000', 'ppi_py PPI++ (main)')])} of them from 1000 CE on (main correction)", "")]
y = 1.82
for i, (title, text, removed) in enumerate(steps):
    h = .68 if "\n" in text else .5
    box(ax, .15, y, 3.7, h, title, text, "texts" if i == len(steps) - 1 else "plain")
    if i < len(steps) - 1:
        arrow(ax, (2.0, y + h), (2.0, y + h + .42))
        ax.plot([2.0, 4.1], [y + h + .21] * 2, color=EDGE, lw=.8)
        arrow(ax, (3.95, y + h + .21), (4.15, y + h + .21))
        box(ax, 4.15, y + h + .02, 2.45, .38, removed, kind="out", bold=False)
    y += h + .42
save(fig, "matching_flow")

# ------------------------------------------------------------------ how the correction works
a1000 = ppi.loc[("post-1000", "ppi_py PPI++ (main)")]
fig, ax = canvas(2.75)
box(ax, .15, .05, 3.0, .85, f"Audit: {int(a1000.n_audit)} authors", "name-only score  AND  text score\n→ how far apart are they,\nand does the gap change with time?", "texts")
box(ax, 3.55, .05, 3.0, .85, f"Rest of the corpus: {n(a1000.n_rest)} thinkers", "name-only score only\n→ a precise slope that may\ncarry the model’s error", "names")
arrow(ax, (1.65, .90), (2.85, 1.35))
arrow(ax, (5.05, .90), (3.85, 1.35))
box(ax, .85, 1.35, 5.0, .62, "Corrected slope of the text score",
    "slope(text, audit)  +  λ × [ slope(name, rest)  −  slope(name, audit) ]")
ax.text(3.35, 2.17, "λ sets how much the large name-only sample is used: 0 = audit alone, 1 = full correction (PPI).\n"
        "PPI++ chooses the λ that gives the most precise estimate.  Counts: from 1000 CE on.", ha="center", va="top", fontsize=7.8, color=MUTED)
save(fig, "correction_scheme")

# ------------------------------------------------------------------ every corrected estimate
METHODS = [("ppi_py PPI++ (main)", "PPI++ (main estimate)"), ("ppi_py PPI++ weighted", "PPI++, audit reweighted"),
           ("classical (audit only)", "Audit only (λ = 0)"), ("PPI, raw scale (lambda = 1)", "PPI, λ = 1"),
           ("PPI, rescaled (lambda = sd ratio)", "PPI, λ = SD ratio"), ("explicit PPI++ (variance-minimising lambda)", "PPI++, own code"),
           ("explicit PPI++ weighted", "PPI++, own code, reweighted")]
WINDOWS = [("post-1000", "From 1000 CE"), ("1000-1950", "1000–1950 CE"), ("full timespan", "All years")]
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.6), sharey=True, sharex=True)
for ax, (w, label) in zip(axes, WINDOWS):
    style(ax, "x")
    for i, (key, _) in enumerate(METHODS):
        r = ppi.loc[(w, key)]
        colour = INWARD if i == 0 else GREY
        ax.plot([r.ci_low_nameonly_scale, r.ci_high_nameonly_scale], [i, i], color=colour, lw=2, solid_capstyle="round")
        ax.plot(r.slope_nameonly_scale, i, "o", color=colour, ms=5)
    ax.axvline(0, color=INK, lw=.9)
    ax.axvline(ppi.loc[(w, METHODS[0][0])].slope_nameonly_rest, color=OUTWARD, ls="--", lw=1.2)
    ax.set_title(label)
axes[0].set_yticks(range(len(METHODS)))
axes[0].set_yticklabels([m[1] for m in METHODS], fontsize=7.8)
axes[0].set_ylim(len(METHODS) - .5, -.5)
fig.supxlabel("Slope per century, name-only scale (95% CI).  Dashed: uncorrected name-only slope.", fontsize=8, color=GREY)
fig.tight_layout()
save(fig, "correction")

# ------------------------------------------------------------------ width of the interval by window
w = table("window_widths")
w = w[~w.rescaled].copy()
w["x"] = w.year_max.replace(np.inf, 2025)
w = w.sort_values("x")
fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
style(ax, "y")
for column, colour, label in [("ci_width_ppi_py", INWARD, "PPI++"), ("ci_width_audit_only", OUTWARD, "audit only")]:
    ax.plot(w.x, w[column], "-o", color=colour, lw=2, ms=5)
    ax.text(w.x.iloc[-1] + 3, w[column].iloc[-1], label, color=INK, va="center", fontsize=8.5)
ax.set_xticks(w.x)
ax.set_xticklabels([str(int(x)) for x in w.x[:-1]] + ["all"])
ax.set_xlim(1893, 2048)
ax.set_ylim(0, None)
ax.set_xlabel("Last impact year included (all windows start at 1000 CE)", color=GREY)
ax.set_ylabel("Width of the 95% interval", color=GREY)
ax.axvspan(1950, 2048, color="#f4f3f0", zorder=0)
ax.text(1953, .008, "few or no audit authors here", fontsize=7.8, color=MUTED)
save(fig, "interval_width")

# ------------------------------------------------------------------ passages needed per author
curves = table("convergence_curves")
fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
style(ax, "y")
for _, c in curves.groupby(["author", "book"], sort=False):
    if c.passages.max() <= 100:             # two short books: too few passages to compare
        continue
    c = c[(c.passages >= 5) & (c.passages <= 300)]
    ax.plot(c.passages, c.p95_error, color=GREY, lw=1, alpha=.65)
ax.axhline(.3, color=INWARD, lw=1.4, ls="--")
ax.text(298, .315, "0.3 point", color=INK, ha="right", va="bottom", fontsize=8)
ax.axvline(200, color=OUTWARD, lw=1.4)
ax.text(204, .86, "200 passages drawn per author", color=INK, va="top", fontsize=8)
ax.set_xlim(0, 300)
ax.set_ylim(0, .9)
ax.set_xlabel("Number of passages drawn from a book", color=GREY)
ax.set_ylabel("Error on the book’s mean score\n(95th percentile, points)", color=GREY)
save(fig, "convergence")

# ------------------------------------------------------------------ does the model score the passage or the name?
cue = table("name_cue")
labels = ["Wrong name  vs  same passage without name", "Wrong name  vs  name-only score of that wrong author",
          "Correct name  vs  name-only score of the author", "No name  vs  name-only score of the author"]
fig, ax = plt.subplots(figsize=(WIDTH, 1.55))
style(ax, "x")
ax.barh(range(4), cue.rho, height=.6, color=GREY)
for i, r in enumerate(cue.rho):
    ax.text(r + .012, i, f"{r:.2f}", va="center", fontsize=8, color=INK)
ax.set_yticks(range(4))
ax.set_yticklabels(labels, fontsize=7.8)
ax.invert_yaxis()
ax.set_xlim(0, .85)
ax.set_xlabel("Spearman correlation between the two scores", color=GREY)
save(fig, "name_cue")

# ------------------------------------------------------------------ Study 1 from books to tests
h1 = table("h1").set_index("model")
books_n, passages_total, undated = number("embeddings", "books / passages / undated books").split(" / ")
window_books, window_authors, _ = number("embeddings", "primary window books / authors / passages").split(" / ")
fig, ax = canvas(3.75)
box(ax, .15, .05, 3.0, .62, f"{n(books_n)} English philosophy books", f"cut into {n(passages_total)} passages\nof about 260 words")
box(ax, 3.55, .05, 3.0, .62, "Two anchor sentences", "“authority … from within”\n“authority … from without”")
arrow(ax, (1.65, .67), (1.65, .95))
arrow(ax, (5.05, .67), (5.05, .95))
box(ax, .15, .95, 3.0, .5, "Embedding of each passage", "OpenAI, and bge-m3 as a check")
box(ax, 3.55, .95, 3.0, .5, "Axis", "inward embedding − outward embedding")
arrow(ax, (1.65, 1.45), (2.85, 1.75))
arrow(ax, (5.05, 1.45), (3.85, 1.75))
box(ax, 1.35, 1.75, 4.0, .5, "Passage score = position along the axis", "author score = mean over the author’s passages", "texts")
arrow(ax, (3.35, 2.25), (3.35, 2.5))
box(ax, 1.35, 2.5, 4.0, .5, f"Window 1740–1949: {n(window_authors)} authors", f"{n(window_books)} books dated by the author’s birth year + 35")
arrow(ax, (2.35, 3.0), (1.65, 3.2))
arrow(ax, (4.35, 3.0), (5.05, 3.2))
box(ax, .15, 3.2, 3.0, .5, "H1: does the score rise?", "slope of author score on date")
box(ax, 3.55, 3.2, 3.0, .5, "H2: more than by chance?", "random directions, permuted dates")
save(fig, "embedding_flow")

# ------------------------------------------------------------------ Study 1 over the full time span
A = table("author_scores_openai")
A = A[A.date.notna()]
dense = A[A.date >= 1000]
fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
style(ax)
ax.axvspan(1740, 1949, color="#e3eef2", zorder=0)
ax.scatter(A.date, A.score_D0, s=6, color=INWARD, alpha=.25, linewidths=0)
loess_band(ax, dense.date.values, dense.score_D0.values, INWARD, frac=.4)
ax.set_xlabel("Date (author birth year + 35)", color=GREY)
ax.set_ylabel("Main score\n(standardised over passages)", color=GREY)
ax.text(.01, .96, f"{len(A):,} dated authors; curve drawn from 1000 CE", transform=ax.transAxes, va="top", fontsize=7.8, color=MUTED)
save(fig, "embedding_fullspan")

# ------------------------------------------------------------------ slopes by macro-region
r = table("regional_slopes").sort_values("n", ascending=False).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(WIDTH, 2.5))
style(ax, "x")
for i, row in r.iterrows():
    small = row.n <= 100
    colour = "#b9b8b3" if small else GREY
    ax.plot([max(row.ci_low, -.5), min(row.ci_high, 1.0)], [i, i], color=colour, lw=2.2, solid_capstyle="round")
    if row.b <= 1.0:
        ax.plot(row.b, i, "o", color=colour, ms=6)
    else:
        ax.annotate("", xy=(1.04, i), xytext=(.99, i), arrowprops=dict(arrowstyle="->", color=colour, lw=2.2))
        ax.text(.97, i - .38, f"{row.b:.2f}, off the chart", ha="right", va="center", fontsize=7.5, color=MUTED)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(range(len(r)))
ax.set_yticklabels([f"{REGION.get(m, m)}  ({n(k)})" for m, k in zip(r.macro_region, r.n)], fontsize=7.8)
ax.invert_yaxis()
ax.set_xlim(-.5, 1.07)
ax.set_xlabel("Rise per century (95% CI). Light grey: 100 thinkers or fewer, too imprecise to read.", color=GREY)
save(fig, "regions")

# ------------------------------------------------------------------ dating the turn
d = table("dating")
d["label"] = [a if pd.isna(y) else f"{a}, {int(y)}" for a, y in zip(d.account, d.year)]
fig, ax = plt.subplots(figsize=(WIDTH, 3.5))
style(ax, "x")
ax.barh(range(len(d)), d.delta_AIC_spline, height=.66, color=GREY)
for i, value in enumerate(d.delta_AIC_spline):
    ax.text(value + 1, i, f"{value:.1f}", va="center", fontsize=7.5, color=INK)
ax.set_yticks(range(len(d)))
ax.set_yticklabels(d.label, fontsize=7.8)
ax.invert_yaxis()
ax.set_xlim(0, d.delta_AIC_spline.max() * 1.1)
ax.set_xlabel("Distance from the best model (ΔAIC; shorter bar = better fit)", color=GREY)
save(fig, "dating")
print("supplement figures written to", FIGURES)
