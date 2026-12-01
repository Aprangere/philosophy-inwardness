"""
01 — Empirical demonstration for the manuscript revision (Reviewer 2, point 4).

Applies the paper's two procedures to a real, in-progress annotation study
(Javelle et al., work in progress): the rise of friendship content in
video games, 1993-2016.

Data (extracted in ../data/):
  friendship_corpus.csv : one row per game (Name, Year = first release,
                          friendship_llm = LLM score 0-6, ING_28, averaged over
                          re-releases of the same title). Built from the Gaming
                          project's corpus_canonical.csv.
  friendship_audit.csv  : the 99 games hand-coded by A. Javelle blind to the
                          LLM scores (D05_Friendship, 0-6 integers), joined to
                          the LLM scores and first-release year.

What this script does:
  1. The planned test: OLS friendship ~ year (standardized), on the full corpus.
  2. Procedure A (false negatives): intrinsic rho* for this design (beta, N),
     Fisher-inflated observed requirement for the actual audit size n, compared
     to the observed Spearman rho between LLM and human scores.
  3. Procedure B (false positives): the model-minus-human regression on year
     (the audit), the fatal bias gamma_fatal at this N, the detection power of
     the actual audit, the minimum audit size, and the largest corpus this
     audit can police.
  4. Sanity check: the trend on the human annotations alone.

Seeded, deterministic. Run: python3 scripts/01_friendship_demo.py
Outputs: ../outputs/friendship_demo_results.csv + printed log.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import t as tdist, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "outputs")
os.makedirs(OUT, exist_ok=True)

ALPHA = 0.05
POWER_TARGET = 0.80
FATAL = 0.50
MC = int(os.environ.get("MC", "2000"))
CHUNK = 100
N_CATS = 7  # ordinal 0-6, the spec default

rows = []


def log(m):
    print(m, flush=True)


def rec(**kw):
    rows.append(kw)


# ------------------------------------------------------------------ data
corpus = pd.read_csv(os.path.join(DATA, "friendship_corpus.csv"))
audit = pd.read_csv(os.path.join(DATA, "friendship_audit.csv"))

# grain: one row per game (Year = first release, LLM score averaged over re-releases)
corpus = (corpus.dropna(subset=["friendship_llm", "Year"])
                .groupby("Name", as_index=False)
                .agg(Year=("Year", "min"), friendship_llm=("friendship_llm", "mean")))
N = len(corpus)
n_audit = len(audit)
log(f"Corpus: N = {N} unique games, years {int(corpus.Year.min())}-{int(corpus.Year.max())}")
log(f"Audit : n = {n_audit} hand-coded games")
rec(quantity="corpus_N", value=N, note="unique games, friendship_llm non-missing")
rec(quantity="audit_n", value=n_audit, note="hand-coded by A. Javelle, blind to LLM scores")


def ols(y, x):
    """OLS slope of y on x with SE, t, p, 95% CI."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    n = len(x)
    xc = x - x.mean(); yc = y - y.mean()
    Sxx = (xc * xc).sum()
    b = (xc * yc).sum() / Sxx
    resid = yc - b * xc
    se = np.sqrt((resid ** 2).sum() / (n - 2) / Sxx)
    t = b / se
    p = 2 * tdist.sf(abs(t), n - 2)
    ci = tdist.ppf(0.975, n - 2) * se
    return b, se, t, p, (b - ci, b + ci)


# ------------------------------------------------- 1. the planned test
year_sd = corpus["Year"].std(ddof=1)
ann_sd = corpus["friendship_llm"].std(ddof=1)
xz = (corpus["Year"] - corpus["Year"].mean()) / year_sd
yz = (corpus["friendship_llm"] - corpus["friendship_llm"].mean()) / ann_sd
beta_std, se_b, t_b, p_b, ci_b = ols(yz, xz)
slope_decade, _, _, _, ci_dec = ols(corpus["friendship_llm"], corpus["Year"] / 10.0)
log("\n1. PLANNED TEST — friendship ~ year, full corpus (LLM annotations)")
log(f"   standardized beta = {beta_std:+.4f} (p = {p_b:.2e}), "
    f"slope = {slope_decade:+.3f} points/decade [{ci_dec[0]:+.3f}, {ci_dec[1]:+.3f}]")
rec(quantity="corpus_standardized_beta", value=round(beta_std, 4), note=f"N={N}, p={p_b:.2e}")
rec(quantity="corpus_slope_per_decade", value=round(slope_decade, 4),
    note=f"0-6 points per decade, CI [{ci_dec[0]:.3f}, {ci_dec[1]:.3f}]")

# ------------------------------------------------- ordinal machinery (spec default)
def cutpoints(sd):
    """Equiprobable-ish cutpoints for a N(0, sd^2) latent onto 0..6 (spec default)."""
    from scipy.stats import norm
    qs = np.arange(1, N_CATS) / N_CATS
    return norm.ppf(qs) * sd


def digitize(latent, cuts):
    return np.digitize(latent, cuts)


def power_ordinal(beta, N, sigma, mc=MC, alpha=ALPHA, seed=0):
    """Power of the OLS slope test when the ordinal 0-6 annotation is degraded
    by additive Gaussian noise sigma on the latent before binning."""
    rng = np.random.default_rng(seed)
    tc = tdist.ppf(1 - alpha / 2, N - 2)
    cuts = cutpoints(np.sqrt(beta ** 2 + 1.0 + sigma ** 2))
    hits, done = 0, 0
    while done < mc:
        m = min(CHUNK, mc - done)
        X = rng.standard_normal((m, N))
        Ystar = beta * X + rng.standard_normal((m, N))
        proxy = digitize(Ystar + sigma * rng.standard_normal((m, N)), cuts).astype(float)
        xc = X - X.mean(1, keepdims=True)
        yc = proxy - proxy.mean(1, keepdims=True)
        Sxx = (xc * xc).sum(1); Sxy = (xc * yc).sum(1); Syy = (yc * yc).sum(1)
        b = Sxy / Sxx
        se = np.sqrt(np.maximum(Syy - b * Sxy, 1e-12) / (N - 2) / Sxx)
        hits += int((np.abs(b / se) > tc).sum())
        done += m
    return hits / mc


def rho_ordinal(beta, sigma, n=200_000, seed=11):
    """Population Spearman rho between the oracle ordinal annotation and its
    degraded proxy (both binned)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal(n)
    Ystar = beta * X + rng.standard_normal(n)
    cuts_o = cutpoints(np.sqrt(beta ** 2 + 1.0))
    cuts_p = cutpoints(np.sqrt(beta ** 2 + 1.0 + sigma ** 2))
    oracle = digitize(Ystar, cuts_o).astype(float)
    proxy = digitize(Ystar + sigma * rng.standard_normal(n), cuts_p).astype(float)
    return float(spearmanr(oracle, proxy).statistic)


def rho_star_ordinal(beta, N, seed=0):
    lo, hi = 0.0, 30.0
    if power_ordinal(beta, N, hi, seed=seed) >= POWER_TARGET:
        return rho_ordinal(beta, hi), hi, "target met even at extreme degradation"
    if power_ordinal(beta, N, lo, seed=seed) < POWER_TARGET:
        return None, None, "underpowered by design"
    for _ in range(16):
        mid = (lo + hi) / 2
        if power_ordinal(beta, N, mid, seed=seed) >= POWER_TARGET:
            lo = mid
        else:
            hi = mid
    sig = (lo + hi) / 2
    return rho_ordinal(beta, sig), sig, "ok"


def fisher_inflate(rho_star, n, z=1.645):
    se = 1.03 / np.sqrt(max(n - 3, 1))
    return float(np.tanh(np.arctanh(np.clip(rho_star, -0.999, 0.999)) + z * se))


# ------------------------------------------------- 2. Procedure A
log("\n2. PROCEDURE A — required annotation quality for this design")
rho_obs = float(spearmanr(audit["friendship_llm"], audit["friendship_human"]).statistic)
log(f"   observed Spearman rho (LLM vs human, n={n_audit}): {rho_obs:.3f}")
rec(quantity="observed_rho", value=round(rho_obs, 3), note=f"Spearman, n={n_audit} games")

rs, sig_star, status = rho_star_ordinal(abs(beta_std), N, seed=0)
log(f"   intrinsic rho* (beta={abs(beta_std):.3f}, N={N}): {rs:.3f} ({status})")
rho_req = fisher_inflate(rs, n_audit)
log(f"   required observed rho at n={n_audit} (Fisher, one-sided 95%): {rho_req:.3f}")
verdict_a = "PASS" if rho_obs >= rho_req else "FAIL"
log(f"   verdict: observed {rho_obs:.3f} vs required {rho_req:.3f} -> {verdict_a}")
rec(quantity="intrinsic_rho_star", value=round(rs, 3), note=f"beta={abs(beta_std):.3f}, N={N}, MC={MC}")
rec(quantity="required_observed_rho", value=round(rho_req, 3),
    note=f"Fisher-inflated for n={n_audit}, one-sided 95%")
rec(quantity="procedure_A_verdict", value=verdict_a, note="observed vs required")

# ------------------------------------------------- 3. Procedure B
log("\n3. PROCEDURE B — the model-minus-human regression (the audit)")
ax = (audit["Year"] - audit["Year"].mean()) / audit["Year"].std(ddof=1)
diff = audit["friendship_llm"] - audit["friendship_human"]
g_hat, g_se, g_t, g_p, g_ci = ols(diff, ax)
log(f"   gamma_hat = {g_hat:+.4f} points per SD of year "
    f"[{g_ci[0]:+.4f}, {g_ci[1]:+.4f}], p = {g_p:.3f}")
g_hat_std = g_hat / ann_sd
g_ci_std = (g_ci[0] / ann_sd, g_ci[1] / ann_sd)
log(f"   in outcome-SD units: gamma_hat = {g_hat_std:+.4f} [{g_ci_std[0]:+.4f}, {g_ci_std[1]:+.4f}]")
rec(quantity="gamma_hat_points_per_sd_year", value=round(g_hat, 4),
    note=f"CI [{g_ci[0]:.4f}, {g_ci[1]:.4f}], p={g_p:.3f}, n={n_audit}")
rec(quantity="gamma_hat_std", value=round(g_hat_std, 4),
    note=f"outcome-SD units, CI [{g_ci_std[0]:.4f}, {g_ci_std[1]:.4f}]")

# disagreement noise, in outcome-SD units (for realistic audit power)
sigma_h = float(diff.std(ddof=1) / ann_sd)
log(f"   SD of (LLM - human) disagreement: {diff.std(ddof=1):.3f} points = {sigma_h:.3f} outcome SD")
rec(quantity="audit_disagreement_sd", value=round(sigma_h, 3), note="in SD of the outcome")


def fp_rate(N, gamma, mc=MC, alpha=ALPHA, seed=2):
    """Under beta_true=0, standardized outcome = eps + gamma*X. Two-sided sig rate."""
    rng = np.random.default_rng(seed)
    tc = tdist.ppf(1 - alpha / 2, N - 2)
    hits, done = 0, 0
    step = max(1, int(2_000_000 // max(N, 1)))
    while done < mc:
        m = min(step, mc - done)
        X = rng.standard_normal((m, N))
        proxy = rng.standard_normal((m, N)) + gamma * X
        xc = X - X.mean(1, keepdims=True)
        yc = proxy - proxy.mean(1, keepdims=True)
        Sxx = (xc * xc).sum(1); Sxy = (xc * yc).sum(1); Syy = (yc * yc).sum(1)
        b = Sxy / Sxx
        se = np.sqrt(np.maximum(Syy - b * Sxy, 1e-12) / (N - 2) / Sxx)
        hits += int((np.abs(b / se) > tc).sum())
        done += m
    return hits / mc


def gamma_fatal(N, seed=2):
    lo, hi = 1e-4, 1.0
    for _ in range(20):
        mid = np.sqrt(lo * hi)
        if fp_rate(N, mid, seed=seed) >= FATAL:
            hi = mid
        else:
            lo = mid
    return float(np.sqrt(lo * hi))


def audit_power_noisy(n, gamma, sigma_h, mc=6000, alpha=ALPHA, seed=4):
    rng = np.random.default_rng(seed)
    tc = tdist.ppf(1 - alpha / 2, n - 2)
    X = rng.standard_normal((mc, n))
    d = gamma * X + sigma_h * rng.standard_normal((mc, n))
    xc = X - X.mean(1, keepdims=True)
    yc = d - d.mean(1, keepdims=True)
    Sxx = (xc * xc).sum(1); Sxy = (xc * yc).sum(1); Syy = (yc * yc).sum(1)
    b = Sxy / Sxx
    se = np.sqrt(np.maximum(Syy - b * Sxy, 1e-12) / (n - 2) / Sxx)
    return float((np.abs(b / se) > tc).mean())


def min_audit_n(gamma, sigma_h, target=POWER_TARGET):
    lo, hi = 5, 40_000
    if audit_power_noisy(hi, gamma, sigma_h) < target:
        return None
    while hi - lo > 2:
        mid = (lo + hi) // 2
        if audit_power_noisy(mid, gamma, sigma_h) >= target:
            hi = mid
        else:
            lo = mid
    return hi


gf = gamma_fatal(N)
log(f"   gamma_fatal at N={N}: {gf:.4f} outcome SD per SD of year "
    f"(analytic check t_crit/sqrt(N) = {tdist.ppf(1-ALPHA/2, N-2)/np.sqrt(N):.4f})")
rec(quantity="gamma_fatal", value=round(gf, 4), note=f"N={N}, FP=50%, MC={MC}")
verdict_b = "below fatal" if abs(g_hat_std) < gf else "AT OR ABOVE FATAL"
log(f"   |gamma_hat| = {abs(g_hat_std):.4f} vs gamma_fatal = {gf:.4f} -> {verdict_b}")
log(f"   ratio |gamma_hat| / gamma_fatal = {abs(g_hat_std)/gf:.2f}")
rec(quantity="gamma_ratio", value=round(abs(g_hat_std) / gf, 3), note="|gamma_hat| / gamma_fatal")

pw = audit_power_noisy(n_audit, gf, sigma_h)
log(f"   detection power of the n={n_audit} audit for gamma_fatal: {pw:.3f} "
    f"({'OK' if pw >= POWER_TARGET else 'FALSE SENSE OF SECURITY'})")
rec(quantity="audit_detection_power", value=round(pw, 3),
    note=f"n={n_audit}, gamma_fatal at N={N}, empirical disagreement SD")
n_min = min_audit_n(gf, sigma_h)
log(f"   minimum audit n to police gamma_fatal at N={N}: {n_min}")
rec(quantity="min_audit_n", value=n_min, note=f"power {POWER_TARGET} for gamma_fatal at N={N}")

# CI-based bound: what bias can the audit actually exclude?
excludable = abs(g_ci_std[0]) if abs(g_ci_std[0]) > abs(g_ci_std[1]) else abs(g_ci_std[1])
log(f"   the audit CI excludes |gamma| > {excludable:.3f} outcome SD "
    f"({excludable/gf:.1f}x gamma_fatal)")
rec(quantity="gamma_ci_bound", value=round(excludable, 4),
    note=f"largest |gamma| compatible with the audit CI; {excludable/gf:.1f}x gamma_fatal")

# ------------------------------------------------- 4. human-only trend
log(f"\n4. SANITY CHECK — trend on the human annotations alone (n={n_audit})")
bh, _, _, ph, cih = ols(audit["friendship_human"], audit["Year"] / 10.0)
bl, _, _, pl, cil = ols(audit["friendship_llm"], audit["Year"] / 10.0)
log(f"   human: {bh:+.3f} points/decade [{cih[0]:+.3f}, {cih[1]:+.3f}], p = {ph:.4f}")
log(f"   LLM  : {bl:+.3f} points/decade [{cil[0]:+.3f}, {cil[1]:+.3f}], p = {pl:.4f}")
rec(quantity="human_only_slope_per_decade", value=round(bh, 4),
    note=f"n={n_audit}, CI [{cih[0]:.3f}, {cih[1]:.3f}], p={ph:.4f}")
rec(quantity="llm_slope_per_decade_audit_subset", value=round(bl, 4),
    note=f"n={n_audit}, CI [{cil[0]:.3f}, {cil[1]:.3f}], p={pl:.4f}")

pd.DataFrame(rows).to_csv(os.path.join(OUT, "friendship_demo_results.csv"), index=False)
log(f"\nSaved -> {os.path.join(OUT, 'friendship_demo_results.csv')}")
