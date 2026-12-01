# 05_correction.py: corrects the name-only trend with the full texts, by prediction-powered inference (paper Section 3.2; Supplement S8).
#
# Target: the slope of the text score (mean passage score of an author) on impact year over the whole corpus. The audit holds the
# authors with at least 50 scored passages (text and name-only score); the rest of the corpus has name-only scores only.
#   theta(lambda) = slope_audit(text) + lambda * [slope_rest(name-only) - slope_audit(name-only)]
# lambda = 0: audit only; lambda = 1: PPI; lambda = SD ratio: PPI after rescaling; PPI++ (Angelopoulos, Duchi & Zrnic, 2024)
# chooses lambda to minimise the variance. Main estimate: the reference implementation ppi_py (ppi_ols_ci, lambda tuned for the
# slope). Control: the same estimator written out with influence-function standard errors, checked by a bootstrap that re-tunes
# lambda. Sensitivity: audit reweighted to the corpus on impact year and Wikidata sitelinks (weights trimmed at the 99th
# percentile, held fixed in the bootstrap). Values "on the name-only scale" are text-scale values divided by the SD ratio.
#
# Reads:   results/derived/{passages.csv, clean_sample.xlsx}, data/database/sitelinks.csv
# Writes:  results/tables/{correction, window_widths, with_controls, audit_representativeness}.csv
import numpy as np
import pandas as pd
from patsy import dmatrix
from ppi_py import ppi_ols_ci, ppi_ols_pointestimate
from scipy.stats import mannwhitneyu, norm
from sklearn.linear_model import LogisticRegression

from common import DATA, MIN_PASSAGES, OCCUPATIONS, TABLES, authors, sample

ALPHA, N_BOOT = 0.05, 2000
z = norm.ppf(1 - ALPHA / 2)
rng = np.random.default_rng(2026)

audit_all = authors().query("n >= @MIN_PASSAGES")
corpus = sample()
corpus = corpus[corpus.inwardness_score.notna()].merge(pd.read_csv(f"{DATA}/database/sitelinks.csv"), on="wikidata_id", how="left")
corpus["log_sitelinks"] = np.log1p(corpus.sitelinks)


def split(year_min, year_max=np.inf):
    """Audit authors and the rest of the corpus within a window of impact years."""
    a = audit_all[(audit_all.year >= year_min) & (audit_all.year <= year_max)]
    f = corpus[(corpus.impact_year >= year_min) & (corpus.impact_year <= year_max)]
    return a, f[~f.wikidata_id.isin(a.wikidata_id)], f


def arrays(a, u):
    x, y, yh = a.year.to_numpy() / 100, a.text.to_numpy(), a.nameonly.to_numpy()
    xu, yhu = u.impact_year.to_numpy() / 100, u.inwardness_score.to_numpy()
    X, Xu = np.column_stack([np.ones(len(x)), x]), np.column_stack([np.ones(len(xu)), xu])
    return x, y, yh, xu, yhu, X, Xu


def ppi_py_fit(X, y, yh, Xu, yhu, w=None):
    """Estimate, interval and tuned lambda of ppi_py for the slope; lambda is recovered from the estimate, linear in it."""
    point = lambda lam: ppi_ols_pointestimate(X, y, yh, Xu, yhu, lam=lam, coord=1, w=w)[1]
    est, at0, at1 = point(None), point(0), point(1)
    lo, hi = (b[1] for b in ppi_ols_ci(X, y, yh, Xu, yhu, alpha=ALPHA, coord=1, w=w))
    return est, lo, hi, (est - at0) / (at1 - at0)


def slope_influence(x, y, w):
    """Weighted OLS slope of y on x and its influence function (weights have mean 1)."""
    xc = x - np.average(x, weights=w)
    b = np.sum(w * xc * y) / np.sum(w * xc ** 2)
    r = y - np.average(y, weights=w) - b * xc
    return b, w * xc * r / np.mean(w * xc ** 2)


def explicit(x, y, yh, xu, yhu, w, lam=None):
    """The estimator written out: estimate, standard error and lambda; lam=None tunes it."""
    b_text, g_text = slope_influence(x, y, w)
    b_name, g_name = slope_influence(x, yh, w)
    b_rest, g_rest = slope_influence(xu, yhu, np.ones(len(xu)))
    n, N = len(x), len(xu)
    if lam is None:
        lam = np.clip(np.cov(g_text, g_name)[0, 1] / (np.var(g_name, ddof=1) + n / N * np.var(g_rest, ddof=1)), 0, 1)
    est = b_text + lam * (b_rest - b_name)
    se = np.sqrt(np.var(g_text - lam * g_name, ddof=1) / n + lam ** 2 * np.var(g_rest, ddof=1) / N)
    return est, se, lam


def shift_weights(a, u):
    """Density-ratio weights making the audit resemble the rest of the corpus on impact year and sitelinks."""
    audit = a.rename(columns={"year": "impact_year"}).merge(corpus[["wikidata_id", "log_sitelinks"]], on="wikidata_id", how="left")
    both = pd.concat([audit.assign(in_audit=1), u.assign(in_audit=0)], ignore_index=True).dropna(subset=["log_sitelinks"])
    feats = np.column_stack([np.asarray(dmatrix("cr(impact_year, df=5) - 1", both)), both.log_sitelinks.to_numpy()])
    feats = (feats - feats.mean(0)) / feats.std(0)
    p = LogisticRegression(max_iter=5000).fit(feats, both.in_audit).predict_proba(feats)[:, 1]
    w = ((1 - p) / p)[both.in_audit.to_numpy() == 1]
    w = np.minimum(w, np.quantile(w, 0.99))
    ids = both.loc[both.in_audit == 1, "wikidata_id"].to_numpy()
    w = pd.Series(w / w.mean(), index=ids).reindex(a.wikidata_id).to_numpy()
    return np.where(np.isnan(w), 1.0, w)


# ------------------------------------------------------------------ S8.2: every estimator in three windows
def correction(window, year_min, year_max=np.inf):
    a, u, _ = split(year_min, year_max)
    x, y, yh, xu, yhu, X, Xu = arrays(a, u)
    ones, weights = np.ones(len(a)), shift_weights(a, u)
    ratio = a.text.std() / a.nameonly.std()
    rows = []

    def add(method, est, se, lo, hi, lam, **boot):
        rows.append(dict(window=window, method=method, lam=lam, slope_text=est, se=se, ci_low=lo, ci_high=hi,
                         p=2 * norm.sf(abs(est / se)), slope_nameonly_scale=est / ratio, ci_low_nameonly_scale=lo / ratio,
                         ci_high_nameonly_scale=hi / ratio, **boot))

    for method, w in [("ppi_py PPI++ (main)", None), ("ppi_py PPI++ weighted", weights)]:
        est, lo, hi, lam = ppi_py_fit(X, y, yh, Xu, yhu, w)
        add(method, est, (hi - lo) / (2 * z), lo, hi, lam)
    for method, w, lam in [("classical (audit only)", ones, 0.0), ("PPI, raw scale (lambda = 1)", ones, 1.0),
                           ("PPI, rescaled (lambda = sd ratio)", ones, ratio),
                           ("explicit PPI++ (variance-minimising lambda)", ones, None), ("explicit PPI++ weighted", weights, None)]:
        est, se, tuned = explicit(x, y, yh, xu, yhu, w, lam)
        boot = []
        for _ in range(N_BOOT):
            i, j = rng.integers(0, len(x), len(x)), rng.integers(0, len(xu), len(xu))
            boot.append(explicit(x[i], y[i], yh[i], xu[j], yhu[j], w[i] / w[i].mean(), lam)[0])
        add(method, est, se, est - z * se, est + z * se, tuned,
            boot_ci_low=np.quantile(boot, ALPHA / 2), boot_ci_high=np.quantile(boot, 1 - ALPHA / 2))
    out = pd.DataFrame(rows)
    out["n_audit"], out["n_rest"], out["sd_ratio"] = len(a), len(u), ratio
    out["r_text_nameonly"] = np.corrcoef(y, yh)[0, 1]
    out["slope_nameonly_rest"] = slope_influence(xu, yhu, np.ones(len(xu)))[0]
    out["weights_effective_n"] = weights.sum() ** 2 / (weights ** 2).sum()
    return out


main = pd.concat([correction("post-1000", 1000), correction("1000-1950", 1000, 1950), correction("full timespan", -np.inf)],
                 ignore_index=True)
main.to_csv(f"{TABLES}/correction.csv", index=False)
print(main[["window", "method", "lam", "slope_nameonly_scale", "ci_low_nameonly_scale", "ci_high_nameonly_scale"]].round(3).to_string(index=False))


# ------------------------------------------------------------------ S8.3: why the ppi_py interval widens when the corpus extends
def widths(year_max, rescale=False):
    a, u, _ = split(1000, year_max)
    x, y, yh, xu, yhu, X, Xu = arrays(a, u)
    if rescale:                                    # name-only mapped onto the text scale, with the audit's mean and SD
        m, s, mt, st = yh.mean(), yh.std(), y.mean(), y.std()
        yh, yhu = (yh - m) / s * st + mt, (yhu - m) / s * st + mt
    est, lo, hi, lam = ppi_py_fit(X, y, yh, Xu, yhu)
    n, xc = len(x), x - x.mean()
    b = (xc * y).sum() / (xc ** 2).sum()
    se = np.sqrt(((y - y.mean() - b * xc) ** 2).sum() / (n - 2) / (xc ** 2).sum())
    return dict(year_max=year_max, rescaled=rescale, n_audit=n, n_corpus=len(u),
                pct_corpus_after_audit=round(100 * (u.impact_year > a.year.max()).mean(), 1), lam=round(lam, 2), slope=round(est, 3),
                ci_width_ppi_py=round(hi - lo, 3), ci_width_audit_only=round(2 * z * se, 3))


w = pd.DataFrame([widths(np.inf), widths(np.inf, rescale=True)] + [widths(u) for u in (1900, 1950, 1975, 2000)])
w["width_ratio"] = (w.ci_width_ppi_py / w.ci_width_audit_only).round(2)
w.to_csv(f"{TABLES}/window_widths.csv", index=False)

# ------------------------------------------------------------------ S8.4: the year coefficient with the controls of the main model
controlled = corpus[corpus.macro_region.notna()]
occupations = [c for c in OCCUPATIONS if c in controlled and 0.05 <= controlled[c].mean() <= 0.80]
text_of = authors().set_index("wikidata_id").text


def with_controls(window, year_min, year_max=np.inf):
    f = controlled[(controlled.impact_year >= year_min) & (controlled.impact_year <= year_max)]
    in_audit = f.wikidata_id.isin(audit_all.wikidata_id)
    a, u = f[in_audit].assign(text=f[in_audit].wikidata_id.map(text_of)), f[~in_audit]
    regions = [r for r in sorted(f.macro_region.unique())[1:] if (a.macro_region == r).sum() >= 10 and (u.macro_region == r).sum() > 0]
    used = [c for c in occupations if a[c].std() > 0 and u[c].std() > 0]

    def design(d):
        cols = [np.ones(len(d)), d.impact_year.to_numpy() / 100] + [d[c].to_numpy(float) for c in used]
        return np.column_stack(cols + [(d.macro_region == r).to_numpy(float) for r in regions])

    def ols(M, v):
        b = np.linalg.lstsq(M, v, rcond=None)[0]
        res = v - M @ b
        cov = np.linalg.inv(M.T @ M) * (res @ res) / (len(v) - M.shape[1])
        return b[1], np.sqrt(cov[1, 1])

    X, Xu = design(a), design(u)
    y, yh, yhu = a.text.to_numpy(), a.inwardness_score.to_numpy(), u.inwardness_score.to_numpy()
    ratio = y.std() / yh.std()
    rows = []
    b, se = ols(np.vstack([X, Xu]), np.concatenate([yh, yhu]))
    rows.append(dict(window=window, method="uncorrected name-only, whole corpus", slope_nameonly_scale=b,
                     ci_low_nameonly_scale=b - z * se, ci_high_nameonly_scale=b + z * se))
    b, se = ols(X, y)
    est = ppi_ols_pointestimate(X, y, yh, Xu, yhu, coord=1)[1]
    lo, hi = (v[1] for v in ppi_ols_ci(X, y, yh, Xu, yhu, alpha=ALPHA, coord=1))
    for method, e, l, h in [("audit only (text)", b, b - z * se, b + z * se), ("PPI++ ppi_py", est, lo, hi)]:
        rows.append(dict(window=window, method=method, slope_text=e, ci_low=l, ci_high=h, slope_nameonly_scale=e / ratio,
                         ci_low_nameonly_scale=l / ratio, ci_high_nameonly_scale=h / ratio))
    return pd.DataFrame(rows).assign(n_audit=len(a), n_rest=len(u), n_controls=X.shape[1] - 2)


pd.concat([with_controls("post-1000", 1000), with_controls("1000-1950", 1000, 1950)], ignore_index=True) \
    .to_csv(f"{TABLES}/with_controls.csv", index=False)

# ------------------------------------------------------------------ S8.5: are the audit authors representative?
audit_ids = set(audit_all[audit_all.year > 1000].wikidata_id)
r = sample()
r = r[r.impact_year >= 1000][["wikidata_id", "impact_year", "Score_Knowledge"]].copy()
r["audit"] = r.wikidata_id.isin(audit_ids)
r = r.merge(pd.read_csv(f"{DATA}/database/sitelinks.csv"), on="wikidata_id", how="left").fillna({"sitelinks": 0})
rows = []
for window, d in [("after 1000 CE", r), ("1000-1950 CE", r[r.impact_year <= 1950])]:
    a, b = d[d.audit], d[~d.audit]
    rows.append(dict(window=window, n_audit=len(a), n_rest=len(b),
                     median_sitelinks_audit=a.sitelinks.median(), median_sitelinks_rest=b.sitelinks.median(),
                     iqr_audit=f"{a.sitelinks.quantile(.25):.0f}-{a.sitelinks.quantile(.75):.0f}",
                     iqr_rest=f"{b.sitelinks.quantile(.25):.0f}-{b.sitelinks.quantile(.75):.0f}",
                     pct_score5_audit=100 * (a.Score_Knowledge == 5).mean(), pct_score5_rest=100 * (b.Score_Knowledge == 5).mean(),
                     p_mannwhitney_sitelinks=mannwhitneyu(a.sitelinks, b.sitelinks).pvalue))
pd.DataFrame(rows).to_csv(f"{TABLES}/audit_representativeness.csv", index=False)
