# 07_embeddings.py: Study 1, text embeddings (paper Section 3.1; Supplement S1, S2, S7.7; pre-registration docs/preregistration/prereg_embedding.md).
#   1. Corpus: every passage of every English book, the date of the book (author birth year + 35, else death year) and the primary
#      window (longest run of consecutive decades with at least 10 books each).
#   2. Score: direction = normalised (inward - outward) anchor embedding; passage score = cosine with the direction, standardised
#      over all passages; author score = mean of the author's passage scores. Pair D0 is "Main", P0 "Godless", M1-M9 "Nine pairs"
#      (per passage, the pair with the largest absolute cosine, sign kept).
#   3. H1: slope of the standardised author score on date in the primary window. H2: the same slope against 1,000 random directions
#      and 10,000 permutations of the dates. Robustness variants. Both models: OpenAI text-embedding-3-large and bge-m3.
#   4. Thirty well-known authors (illustration), files that are lists, and agreement with the GPT-4o annotations.
#
# Reads:   data/texts/fulltext/*.csv, data/embeddings/{openai,bge}/, results/derived/passages.csv
# Writes:  results/derived/{corpus_index.csv, corpus_books.csv, passage_scores_*.npy}, results/tables/ (see save())
import hashlib

import numpy as np
import pandas as pd
from scipy import sparse, stats

from common import DERIVED, EMBEDDINGS, FULLTEXT, TABLES, death_year, longest_run, passages

MODELS = {"openai": 3072, "bge": 1024}                      # embedding dimensions
SHARD, SEED, N_RANDOM, N_PERMUTATIONS = 10000, 20261019, 1000, 10000
DECADES = np.arange(1000, 2000, 10)


def save(df, name):
    df.to_csv(f"{TABLES}/{name}.csv", index=False)


# ------------------------------------------------------------------ 1. corpus
def read_fulltext(columns, chunksize):
    for source in FULLTEXT:
        for c in pd.read_csv(source, usecols=columns, chunksize=chunksize):
            yield source, c


columns = ["gutenberg_id", "title", "author", "lang", "birth_year", "chunk_id"]
P = pd.concat([c[c.lang == "en"] for _, c in read_fulltext(columns, 200000)], ignore_index=True)
assert not P.chunk_id.duplicated().any()
books = P.drop_duplicates("gutenberg_id")[["gutenberg_id", "title", "author", "birth_year"]].copy()
books["date"] = np.where(books.birth_year.notna(), books.birth_year + 35, books.author.map(death_year))
dubious = books.author.fillna("").str.contains("Dubious", case=False)
books.loc[dubious & books.birth_year.isna(), "date"] = np.nan   # a death year alone is not used for a dubious author
books["decade"] = books.date // 10 * 10
per_decade = books[books.date.notna()].groupby("decade").size().reindex(DECADES, fill_value=0)


def window(k):
    """Longest run of decades with at least k books: first and last year."""
    _, start, end = longest_run(per_decade.values, k)
    return int(DECADES[start]), int(DECADES[end] + 9)


lo, hi = window(10)
books["in_window"] = books.date.notna() & (books.decade >= lo) & (books.decade <= hi)
idx = P[["chunk_id", "gutenberg_id", "author"]].merge(books[["gutenberg_id", "date", "decade", "in_window"]], on="gutenberg_id", how="left")
idx.to_csv(f"{DERIVED}/corpus_index.csv", index=False)
books.drop(columns="title").to_csv(f"{DERIVED}/corpus_books.csv", index=False)
idx = pd.read_csv(f"{DERIVED}/corpus_index.csv")
print(f"corpus: {len(idx):,} passages, {len(books):,} books; primary window {lo}-{hi}: {books.in_window.sum():,} books, "
      f"{books[books.in_window].author.nunique():,} authors")


def ols(x, y, w=None):
    """Slope per century of the standardised author score y on date x, with its 95% interval."""
    y = ((y - np.average(y, weights=w)) / np.sqrt(np.average((y - np.average(y, weights=w)) ** 2, weights=w))
         if w is not None else (y - y.mean()) / y.std(ddof=1))
    X, W = np.c_[np.ones(len(x)), x / 100], np.ones(len(x)) if w is None else w
    inverse = np.linalg.inv(X.T @ (X * W[:, None]))
    beta = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (W * y))
    res = y - X @ beta
    se = np.sqrt((W * res ** 2).sum() / (len(x) - 2) * inverse[1, 1])
    t = stats.t.ppf(.975, len(x) - 2)
    return dict(n=len(x), slope=beta[1], lo=beta[1] - t * se, hi=beta[1] + t * se, p=2 * stats.t.sf(abs(beta[1] / se), len(x) - 2))


# ------------------------------------------------------------------ 2 and 3. scores and pre-registered tests, per model
def score(model):
    folder, dim = f"{EMBEDDINGS}/{model}", MODELS[model]
    anchors = list(pd.read_csv(f"{folder}/anchors.csv").id)
    D = np.load(f"{folder}/anchors_inward.npy") - np.load(f"{folder}/anchors_outward.npy")
    D = (D / np.linalg.norm(D, axis=1, keepdims=True)).astype(np.float32)          # one direction per pair
    codes, names = pd.factorize(idx.author.fillna("(none)"))
    rng = np.random.default_rng(SEED)
    pairs = rng.integers(0, len(idx), size=(N_RANDOM, 2))                          # two random passages per random direction
    wanted = {int(i): None for i in pairs.ravel()}
    # one pass over the embedding files: passage cosines with the anchor directions, author sums, embeddings of the random pairs
    n_shards = -(-len(idx) // SHARD)
    C, S, count = np.zeros((len(idx), len(anchors)), np.float32), np.zeros((len(names), dim)), np.zeros(len(names))
    for k in range(n_shards):
        E = np.load(f"{folder}/shard_{k:04d}.npy").astype(np.float32)
        sl = slice(k * SHARD, k * SHARD + len(E))
        assert len(E) == len(idx[sl]), f"shard {k}: wrong length"
        C[sl] = E @ D.T
        M = sparse.csr_matrix((np.ones(len(E)), (codes[sl], np.arange(len(E)))), shape=(len(names), len(E)))
        S += M @ E
        count += np.asarray(M.sum(axis=1)).ravel()
        for i in wanted:
            if sl.start <= i < sl.stop:
                wanted[i] = E[i - sl.start]
    R = np.array([wanted[int(i)] for i in pairs[:, 0]]) - np.array([wanted[int(i)] for i in pairs[:, 1]])
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    # passage and author scores
    Z = (C - C.mean(0)) / C.std(0)
    strongest = np.argmax(np.abs(C[:, 2:]), axis=1)
    nine = C[:, 2:][np.arange(len(C)), strongest]
    nine = (nine - nine.mean()) / nine.std()
    np.save(f"{DERIVED}/passage_scores_{model}.npy", np.c_[Z, nine].astype(np.float32))   # D0, P0, M1-M9, Mmax
    A = pd.DataFrame({"author": names, "n_passages": count.astype(int)})
    dates = idx.groupby(codes).agg(date=("date", "first"), in_window=("in_window", "first"))
    A["date"], A["in_window"] = dates.date.values, dates.in_window.values
    mean_embedding = S / count[:, None]                                            # mean of cosines = cosine of the mean embedding
    for j, a in enumerate(anchors):
        A[f"score_{a}"] = (mean_embedding @ D[j] - C[:, j].mean()) / C[:, j].std()
    A["score_Mmax"] = pd.Series(nine).groupby(codes).mean().values
    A.to_csv(f"{TABLES}/author_scores_{model}.csv", index=False)
    # H1 and H2
    W = A[A.in_window & A.date.notna()]
    x, y = W.date.values, W.score_D0.values
    h1 = ols(x, y)
    random_slopes = np.array([ols(x, mean_embedding[W.index.values] @ R[i])["slope"] for i in range(N_RANDOM)])
    q95 = np.quantile(np.abs(random_slopes), .95)
    standard, centred = (y - y.mean()) / y.std(ddof=1), x - x.mean()
    permutations = np.array([rng.permutation(len(x)) for _ in range(N_PERMUTATIONS)])
    permuted = (standard[permutations] * centred).sum(1) / (centred ** 2).sum() * 100
    p_perm = (np.sum(permuted >= h1["slope"]) + 1) / (N_PERMUTATIONS + 1)
    h2 = dict(observed_slope=h1["slope"], random_q95_abs=q95, random_share_abs_ge=np.mean(np.abs(random_slopes) >= h1["slope"]),
              random_share_signed_ge=np.mean(random_slopes >= h1["slope"]), perm_p=p_perm,
              h1_supported=bool(h1["slope"] > 0 and h1["lo"] > 0), h2_supported=bool(h1["slope"] > q95 and p_perm < .05))
    # robustness
    rows = []

    def add(check, d, column, weights=None, years="1740-1949", criterion=True):
        r = ols(d.date.values, d[column].values, None if weights is None else d[weights].values)
        rows.append(dict(model=model, check=check, window=years, decision_criterion=criterion,
                         passed=bool(r["slope"] > 0 and r["lo"] > 0), **r))

    add("P0", W, "score_P0")
    add("nine pairs (max |cos|)", W, "score_Mmax")
    add("weighted by n passages", W, "score_D0", weights="n_passages")
    add("authors with >= 50 passages", W[W.n_passages >= 50], "score_D0")
    for k in (5, 20):
        a, b = window(k)
        in_years = set(books[(books.decade >= a) & (books.decade <= b)].author)
        add(f"window min {k} books", A[A.author.isin(in_years) & A.date.notna()], "score_D0", years=f"{a}-{b}", criterion=False)
    print(f"{model}: H1 slope {h1['slope']:.3f} [{h1['lo']:.3f}, {h1['hi']:.3f}], n = {h1['n']}; permutation p = {p_perm:.4f}")
    null = pd.concat([pd.DataFrame({"model": model, "kind": "random direction", "slope": random_slopes}),
                      pd.DataFrame({"model": model, "kind": "permuted dates", "slope": permuted})])
    return (dict(model=model, hypothesis="H1", measure="D0", window="1740-1949", **h1), dict(model=model, **h2),
            pd.DataFrame(rows), null)


h1, h2, robustness, null = zip(*(score(m) for m in MODELS))
save(pd.DataFrame(h1), "h1")
# descriptive analysis announced in the pre-registration: mean author score per decade over the full time span
span = pd.concat([pd.read_csv(f"{TABLES}/author_scores_{m}.csv").assign(model=m) for m in MODELS])
span = span[span.date.notna()].assign(decade=lambda d: (d.date // 10 * 10).astype(int))
save(span.groupby(["model", "decade"]).score_D0.agg(authors="size", mean="mean", sd="std").reset_index(), "decade_means")
save(pd.DataFrame(h2), "h2")
save(pd.concat(robustness), "robustness")
save(pd.concat(null), "null_slopes")
save(pd.concat(null).groupby(["model", "kind"]).slope.agg(mean="mean", sd="std", max_abs=lambda s: s.abs().max()).reset_index(), "null_summary")

# ------------------------------------------------------------------ 4a. thirty well-known authors (15 expected inward, 15 outward)
# label: start of the author string in the catalogue (docs/study1_materials/authors_canonical30.md)
INWARD_FIRST = {"Montaigne, Michel de, 1533-1592": "Montaigne", "Descartes, Ren": "Descartes", "Rousseau, Jean-Jacques, 1712-1778": "Rousseau",
                "Kant, Immanuel, 1724-1804": "Kant", "Stirner, Max, 1806-1856": "Stirner", "Emerson, Ralph Waldo, 1803-1882": "Emerson",
                "Kierkegaard, S": "Kierkegaard", "Thoreau, Henry David, 1817-1862": "Thoreau",
                "Nietzsche, Friedrich Wilhelm, 1844-1900": "Nietzsche", "James, William, 1842-1910": "William James"}
OUTWARD_FIRST = {"Plato, 428? BCE-348? BCE": "Plato", "Aristotle, 385 BCE-323 BCE": "Aristotle",
                 "Cicero, Marcus Tullius, 107 BCE-44 BCE": "Cicero", "Lucretius Carus, Titus, 95? BCE-50? BCE": "Lucretius",
                 "Plotinus, 205?-270": "Plotinus", "Augustine, of Hippo, Saint, 354-430": "Augustine", "Calvin, Jean, 1509-1564": "Calvin",
                 "Thomas, Aquinas, Saint, 1225?-1274": "Aquinas", "Burke, Edmund, 1729-1797": "Burke", "Confucius, 552 BCE-480 BCE": "Confucius"}
INWARD_ADDED = {"Mill, John Stuart, 1806-1873": "J. S. Mill", "Schopenhauer, Arthur, 1788-1860": "Schopenhauer",
                "Tolstoy, Leo, graf, 1828-1910": "Tolstoy", "Bergson, Henri, 1859-1941": "Bergson", "Wilde, Oscar, 1854-1900": "Wilde"}
OUTWARD_ADDED = {"Maimonides, Moses, 1135-1204": "Maimonides", "Dante Alighieri, 1265-1321": "Dante", "Boethius, 480-525?": "Boethius",
                 "Hobbes, Thomas, 1588-1679": "Hobbes", "Bunyan, John, 1628-1688": "Bunyan"}
PAIRS = {"D0": 0, "P0": 1, "Mmax": 11}


def find(prefix):
    m = idx.author[idx.author.str.startswith(prefix, na=False)].drop_duplicates()
    m = m[~m.str.contains("Dubious")]
    assert len(m) == 1 or prefix.startswith("Plato"), (prefix, list(m))
    return m.iloc[0]


members = []
for names, group in ((INWARD_FIRST, "expected inward"), (OUTWARD_FIRST, "expected outward"),
                     (INWARD_ADDED, "expected inward"), (OUTWARD_ADDED, "expected outward")):
    for prefix, label in names.items():
        members.append((label, group, np.flatnonzero((idx.author == find(prefix)).values)))
rng = np.random.default_rng(20261022)
rows = []
for model in MODELS:
    scores = np.load(f"{DERIVED}/passage_scores_{model}.npy", mmap_mode="r")
    for label, group, where in members:
        S = np.asarray(scores[where][:, list(PAIRS.values())])
        boot = np.array([S[rng.integers(0, len(S), len(S))].mean(0) for _ in range(1000)])
        for k, pair in enumerate(PAIRS):
            rows.append(dict(model=model, metric=pair, author=label, group=group, n_passages=len(S), mean=S[:, k].mean(),
                             lo=np.quantile(boot[:, k], .025), hi=np.quantile(boot[:, k], .975)))
canonical = pd.DataFrame(rows)
save(canonical, "canonical_authors")
auc = []
for (model, pair), t in canonical.groupby(["model", "metric"]):
    i, o = t[t.group == "expected inward"]["mean"].to_numpy(), t[t.group == "expected outward"]["mean"].to_numpy()
    auc.append(dict(model=model, pair=pair, auc=round((i[:, None] > o[None, :]).mean(), 3), authors=len(t)))
save(pd.DataFrame(auc), "auc")
main_score = np.load(f"{DERIVED}/passage_scores_openai.npy")[:, 0]
totals = []                                                 # two authors discussed in S2.4, book by book
for who in ["Mill, John Stuart", "Wilde, Oscar"]:
    q = idx.assign(score=main_score)[idx.author.astype(str).str.contains(who)]
    totals.append(dict(author=who, passages=len(q), mean=q.score.mean()))
    save(q.groupby("gutenberg_id").score.agg(passages="size", mean="mean").round(2).reset_index(), f"books_{who.split(',')[0]}")
save(pd.DataFrame(totals), "books_totals")

# ------------------------------------------------------------------ 4b. files that are lists: Main without them
lists = books[books.title.astype(str).str.contains(r"^Index of the Project Gutenberg|Quotes and Images", case=False, regex=True)].gutenberg_id
full = idx.assign(score=main_score)
is_list = full.gutenberg_id.isin(lists)
a = full[~is_list].groupby("author").agg(score=("score", "mean"), date=("date", "first"), w=("in_window", "first"))
a = a[a.w.astype(bool) & a.date.notna()]
fit = stats.linregress(a.date / 100, (a.score - a.score.mean()) / a.score.std())
q = stats.t.ppf(.975, len(a) - 2) * fit.stderr
save(pd.DataFrame([dict(list_files=full[is_list].gutenberg_id.nunique(), passages=int(is_list.sum()),
                        passages_in_window=int((is_list & full.in_window.astype(bool)).sum()), slope_without=fit.slope,
                        ci_low=fit.slope - q, ci_high=fit.slope + q, authors=len(a))]), "list_files")

# ------------------------------------------------------------------ 4c. agreement with GPT-4o
G = passages().dropna(subset=["chunk_inwardness_score"])
digest = lambda s: hashlib.md5(" ".join(str(s).split()).encode()).hexdigest()
same_text = {}                                              # passages present in both corpora: identical text
for _, c in read_fulltext(["lang", "chunk_id", "chunk_text"], 100000):
    c = c[c.lang == "en"]
    same_text.update(zip(c.chunk_text.map(digest), c.chunk_id))
G["q12_chunk_id"] = G.chunk_text.map(digest).map(same_text)
M = G.dropna(subset=["q12_chunk_id"])[["q12_chunk_id", "wikidata_id", "chunk_inwardness_score"]].drop_duplicates("q12_chunk_id")
position = pd.Series(np.arange(len(idx)), index=idx.chunk_id)
Z = np.load(f"{DERIVED}/passage_scores_openai.npy")
ids = list(pd.read_csv(f"{EMBEDDINGS}/openai/anchors.csv").id) + ["Mmax"]
r = position[M.q12_chunk_id].values
rows = [dict(level="passage", embedding=name, gpt="GPT-4o passage score", n=len(M),
             rho=stats.spearmanr(Z[r, ids.index(name)], M.chunk_inwardness_score.values)[0]) for name in PAIRS]
# authors present in both corpora, linked through the shared passages (most frequent pairing)
link = M.merge(idx[["chunk_id", "author"]], left_on="q12_chunk_id", right_on="chunk_id")
link = link.groupby(["author", "wikidata_id"]).size().rename("k").reset_index()
link = link.sort_values("k", ascending=False).drop_duplicates("author").drop_duplicates("wikidata_id")
gpt = G.groupby("wikidata_id").agg(gpt_mean=("chunk_inwardness_score", "mean"), gpt_n=("chunk_inwardness_score", "size"),
                                   nameonly=("inwardness_score_nameonly", "first"), impact_year=("impact_year", "first"),
                                   name=("name_en", "first")).reset_index()
both = pd.read_csv(f"{TABLES}/author_scores_openai.csv").merge(link, on="author").merge(gpt, on="wikidata_id") \
    .drop_duplicates("wikidata_id")
save(both, "gpt_authors")


def bootstrap_rho(x, y, n=2000):
    rng = np.random.default_rng(0)
    b = [stats.spearmanr(x[j], y[j])[0] for j in (rng.integers(0, len(x), len(x)) for _ in range(n))]
    return np.percentile(b, [2.5, 97.5])


for name in PAIRS:
    for label, column in [("GPT-4o name-only score", "nameonly"), ("mean GPT-4o passage score", "gpt_mean")]:
        for subset, d in [("all shared authors", both), (">= 50 GPT passages", both[both.gpt_n >= 50])]:
            d = d.dropna(subset=[column])
            x, y = d[f"score_{name}"].values, d[column].values
            low, high = bootstrap_rho(x, y)
            rows.append(dict(level=f"author ({subset})", embedding=name, gpt=label, n=len(d), rho=stats.spearmanr(x, y)[0], lo=low, hi=high))
save(pd.DataFrame(rows), "gpt_agreement")
save(pd.DataFrame([dict(scored_passages=len(G), gpt_authors=G.wikidata_id.nunique(), also_embedded=len(M),
                        not_embedded=len(G) - len(M), shared_authors=len(both))]), "gpt_coverage")
print(pd.DataFrame(rows).round(3).to_string(index=False))
