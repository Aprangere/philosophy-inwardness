"""
02 — Prediction-powered inference (PPI) on the friendship demonstration.

Reviewer 2, point 2: the audit should not only gate the analysis but correct
the estimate. This script applies the simplest prediction-powered estimator
(the difference estimator; Angelopoulos et al., 2023, Science; see also
Egami et al., 2023, NeurIPS) to the same design as scripts/01:

  theta_PP = slope(LLM on year, unlabeled corpus) - slope(LLM - human on year, audit)

The rectifier (second term) is exactly the Procedure B regression: the same
audit does double duty, diagnosis and correction.

Three estimates are compared, all in points of the 0-6 scale per decade:
  1. classical  : human annotations only (n = 99)          -> valid, imprecise
  2. imputation : LLM annotations only (N = 11,008)        -> precise, biased if gamma != 0
  3. PPI        : LLM corpus corrected by the audit         -> valid regardless of bias

The audited games are excluded from the unlabeled corpus so the two terms
are independent (99 / 11,008 overlap would be negligible anyway).

Deterministic (no simulation). Run: python3 scripts/02_friendship_ppi.py
Outputs: ../outputs/friendship_ppi_results.csv + printed log.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import t as tdist, norm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "outputs")
os.makedirs(OUT, exist_ok=True)

rows = []


def log(m):
    print(m, flush=True)


def rec(**kw):
    rows.append(kw)


def ols(y, x):
    """OLS slope of y on x with SE (t-based CI)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    n = len(x)
    xc = x - x.mean(); yc = y - y.mean()
    Sxx = (xc * xc).sum()
    b = (xc * yc).sum() / Sxx
    resid = yc - b * xc
    se = np.sqrt((resid ** 2).sum() / (n - 2) / Sxx)
    p = 2 * tdist.sf(abs(b / se), n - 2)
    ci = tdist.ppf(0.975, n - 2) * se
    return b, se, p, (b - ci, b + ci), n


corpus = pd.read_csv(os.path.join(DATA, "friendship_corpus.csv"))
audit = pd.read_csv(os.path.join(DATA, "friendship_audit.csv"))

corpus = (corpus.dropna(subset=["friendship_llm", "Year"])
                .groupby("Name", as_index=False)
                .agg(Year=("Year", "min"), friendship_llm=("friendship_llm", "mean")))

audited_names = set(audit["Name"]) if "Name" in audit.columns else set()
if audited_names:
    unlabeled = corpus[~corpus["Name"].isin(audited_names)]
else:
    unlabeled = corpus
log(f"Corpus: {len(corpus)} unique games; unlabeled (audit excluded): {len(unlabeled)}; audit: {len(audit)}")
rec(quantity="unlabeled_N", value=len(unlabeled), note="corpus minus audited games")

dec_u = unlabeled["Year"] / 10.0
dec_a = audit["Year"] / 10.0

# 1. classical: human only
b_h, se_h, p_h, ci_h, n_h = ols(audit["friendship_human"], dec_a)
log(f"\n1. CLASSICAL (human only, n={n_h}): {b_h:+.3f} pts/decade "
    f"[{ci_h[0]:+.3f}, {ci_h[1]:+.3f}], p = {p_h:.4f}, SE = {se_h:.3f}")
rec(quantity="classical_slope", value=round(b_h, 4), note=f"human only, n={n_h}, SE={se_h:.4f}, CI [{ci_h[0]:.3f},{ci_h[1]:.3f}], p={p_h:.4f}")

# 2. imputation: LLM only (potentially biased)
b_f, se_f, p_f, ci_f, n_f = ols(unlabeled["friendship_llm"], dec_u)
log(f"2. IMPUTATION (LLM only, N={n_f}): {b_f:+.3f} pts/decade "
    f"[{ci_f[0]:+.3f}, {ci_f[1]:+.3f}], SE = {se_f:.4f}")
rec(quantity="imputation_slope", value=round(b_f, 4), note=f"LLM only, N={n_f}, SE={se_f:.4f}, CI [{ci_f[0]:.3f},{ci_f[1]:.3f}]")

# 3. PPI: rectifier = Procedure B regression (LLM - human on year, audit)
diff = audit["friendship_llm"] - audit["friendship_human"]
b_r, se_r, p_r, ci_r, n_r = ols(diff, dec_a)
log(f"   rectifier (LLM-human on year, audit): {b_r:+.3f} pts/decade, SE = {se_r:.3f} "
    f"(= the Procedure B regression)")
rec(quantity="rectifier_slope", value=round(b_r, 4), note=f"audit n={n_r}, SE={se_r:.4f}, p={p_r:.4f}")

b_pp = b_f - b_r
se_pp = np.sqrt(se_f ** 2 + se_r ** 2)
z = norm.ppf(0.975)
ci_pp = (b_pp - z * se_pp, b_pp + z * se_pp)
p_pp = 2 * norm.sf(abs(b_pp / se_pp))
log(f"3. PPI (corpus corrected by audit): {b_pp:+.3f} pts/decade "
    f"[{ci_pp[0]:+.3f}, {ci_pp[1]:+.3f}], SE = {se_pp:.3f}, p = {p_pp:.2e}")
rec(quantity="ppi_slope", value=round(b_pp, 4), note=f"SE={se_pp:.4f}, CI [{ci_pp[0]:.3f},{ci_pp[1]:.3f}], p={p_pp:.2e}")

# CI width comparison
w_h = ci_h[1] - ci_h[0]
w_pp = ci_pp[1] - ci_pp[0]
log(f"\nCI width: classical {w_h:.3f} vs PPI {w_pp:.3f} "
    f"-> PPI interval is {w_h / w_pp:.2f}x narrower than human-only, and valid under bias")
rec(quantity="ci_width_ratio", value=round(w_h / w_pp, 3), note="classical width / PPI width")

pd.DataFrame(rows).to_csv(os.path.join(OUT, "friendship_ppi_results.csv"), index=False)
log(f"\nSaved -> {os.path.join(OUT, 'friendship_ppi_results.csv')}")
