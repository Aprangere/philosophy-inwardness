# common.py: folders, data loaders and plot style shared by the Python scripts. All paths are relative to the repository root.
import os
import re

import numpy as np
import pandas as pd

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

DATA = "data"
TABLES, FIGURES, DERIVED = "results/tables", "results/figures", "results/derived"
for folder in (TABLES, FIGURES, DERIVED):
    os.makedirs(folder, exist_ok=True)

EMBEDDINGS = f"{DATA}/embeddings"
FULLTEXT = [f"{DATA}/texts/fulltext/{s}" for s in ("philosophy_fulltext_clean.csv", "philosophy_fulltext_pre1500_clean.csv")]
MIN_PASSAGES = 50                    # authors with a stable passage mean
OCCUPATIONS = ["intellectual", "logic.and.mathematics", "physical.sciences", "life.sciences.and.medicine", "social.sciences",
               "history.and.documentation", "language.and.textual.scholarship", "literature.and.poetry", "religion", "education",
               "politics.and.law", "communication.and.media", "business.and.finance", "military", "music", "visual.arts",
               "manual.labor", "exploration", "sports"]


# ------------------------------------------------------------------ data (the derived files are written by 00_prepare.py)
def sample(raw=False):
    """Name-only annotated thinkers: the clean sample used everywhere, or the raw one used for comparison."""
    return pd.read_excel(f"{DATA}/names/annotations_raw.xlsx" if raw else f"{DERIVED}/clean_sample.xlsx")


def exclusions():
    return pd.read_csv(f"{TABLES}/excluded_entries.csv")


def passages():
    """Validation passages of the clean sample, index and list files removed, with the author's name-only score."""
    p = pd.read_csv(f"{DERIVED}/passages.csv", low_memory=False)
    for c in ["chunk_inwardness_score", "chunk_ambiguity_score", "inwardness_score_nameonly", "ambiguity_score_nameonly", "impact_year"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    return p


def authors(p=None):
    """One row per validation author: passage mean, number of scored passages, name-only score, impact year."""
    p = passages() if p is None else p
    a = p.groupby("wikidata_id").agg(name=("name_en", "first"), year=("impact_year", "first"),
                                     nameonly=("inwardness_score_nameonly", "first"), text=("chunk_inwardness_score", "mean"),
                                     n=("chunk_inwardness_score", "count"))
    return a.dropna(subset=["nameonly", "text"]).reset_index()


# ------------------------------------------------------------------ Study 1: dating rule of the pre-registration
def death_year(a):
    if not isinstance(a, str):
        return np.nan
    m = re.search(r",\s*-\s*(\d{1,4})\??\s*(BCE?|B\.C\.)?", a.split(";")[0])
    return (-int(m.group(1)) if m.group(2) else int(m.group(1))) if m else np.nan


def longest_run(books_per_decade, k):
    """Longest run of consecutive decades with at least k books: (length, start index, end index)."""
    best, start = (0, 0, -1), None
    for i, v in enumerate(np.asarray(books_per_decade) >= k):
        if not v:
            start = None
            continue
        start = i if start is None else start
        if i - start + 1 > best[0]:
            best = (i - start + 1, start, i)
    return best


# ------------------------------------------------------------------ figures: orange = inward / main, blue = outward / comparison
INWARD, OUTWARD, PURPLE, NAVY, GREY = "#cf5c3c", "#2d6a80", "#7a5aa6", "#333333", "#52514e"


def style(ax, grid="both"):
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(True, axis=grid, color="#ebebeb", lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=GREY, length=0)


def loess_band(ax, x, y, color, label=None, frac=0.6, n_boot=200, seed=0):
    """LOESS curve with a bootstrap 95% band."""
    from statsmodels.nonparametric.smoothers_lowess import lowess
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    grid = np.linspace(x.min(), x.max(), 120)

    def fit(xx, yy):
        s = lowess(yy, xx, frac=frac, return_sorted=True)
        return np.interp(grid, s[:, 0], s[:, 1])

    boots = np.array([fit(x[i], y[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(n_boot))])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    ax.fill_between(grid, lo, hi, color=color, alpha=.15, lw=0)
    ax.plot(grid, fit(x, y), color=color, lw=2.6, label=label)
