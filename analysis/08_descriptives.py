# 08_descriptives.py: the descriptive numbers and tables of the Supplement.
#   Homonym cleaning (S3.4), matching to Project Gutenberg (S7.1), checks of the passage annotation (S7.3, S7.4), name-only
#   against passages (S7.5), schools (S9.3), composition of the samples (S1.1, S3.5, S4.3), key thinkers (S4.4).
#
# Reads:   data/names/, data/texts/, data/database/schools.csv, results/derived/ (00_prepare.py and 07_embeddings.py)
# Writes:  results/tables/numbers.csv (topic, quantity, value) and the tables saved below
import numpy as np
import pandas as pd
from scipy import stats

from common import DATA, DERIVED, MIN_PASSAGES, TABLES, authors, exclusions, passages, sample

numbers = []


def put(topic, quantity, value):
    numbers.append(dict(topic=topic, quantity=quantity, value=value))


def save(df, name):
    df.to_csv(f"{TABLES}/{name}.csv", index=False)


def spearman(x, y):
    m = x.notna() & y.notna()
    r = stats.spearmanr(x[m], y[m])
    return r.statistic, r.pvalue, int(m.sum())


PERIODS = ["before 1000", "1000–1499", "1500–1799", "1800–1899", "1900–1949", "1950 and after"]


def period(years):
    return pd.cut(years, [-np.inf, 999, 1499, 1799, 1899, 1949, np.inf], labels=PERIODS)


clean, raw = sample(), sample(raw=True)
scored = clean[clean.inwardness_score.notna()]
model = scored[(scored.impact_year >= 1000) & scored.macro_region.notna()]

# ------------------------------------------------------------------ S3.4: homonym cleaning
for label, d in [("raw", raw), ("clean", clean)]:
    put("cleaning", f"{label}: thinkers", len(d))
    put("cleaning", f"{label}: with inwardness score", int(d.inwardness_score.notna().sum()))
    put("cleaning", f"{label}: main model", int((d.inwardness_score.notna() & (d.impact_year >= 1000) & d.macro_region.notna()).sum()))
review = pd.read_csv(f"{TABLES}/verification_review.csv")
substituted = review[review.review.str.startswith("substitution")]
check = pd.read_csv(f"{DATA}/names/verification.csv")
controls = pd.read_csv(f"{DATA}/names/verification_controls.csv")
put("cleaning", "review decisions", review.review.value_counts().to_dict())
put("cleaning", "substitutions: namesake already in sample", int(substituted.namesake_in_sample.sum()))
put("cleaning", "substitutions: impact year after 1900", int((substituted.impact_year > 1900).sum()))
put("cleaning", "verification answers", check.justification_matches_person.value_counts().to_dict())
put("cleaning", "positive controls detected", f"{(controls.justification_matches_person == 'NO').sum()} / {len(controls)}")
put("cleaning", "excluded database entries / names", f"{len(exclusions())} / {len(raw) - len(clean)}")

# ------------------------------------------------------------------ S7.1: matching to Project Gutenberg
match = pd.read_csv(f"{DATA}/texts/gutenberg_matches.csv")
order = {"wikidata": 0, "wikipedia": 1, "name_year": 2}
route = match.assign(o=match.match_method.map(order)).sort_values("o").drop_duplicates("wikidata_id").match_method.value_counts()
for k, v in route.items():
    put("matching", f"thinkers matched by {k}", int(v))
put("matching", "matched thinkers / books", f"{match.wikidata_id.nunique()} / {match.gutenberg_id.nunique()}")
every = pd.read_csv(f"{DATA}/texts/passages.csv", low_memory=False)           # all passages, before the exclusions of S3.4
years = pd.to_numeric(every.impact_year, errors="coerce").groupby(every.wikidata_id).first()
save(period(years).value_counts(sort=False).rename_axis("period").reset_index(name="authors"), "coverage")
put("matching", "authors with texts / years", f"{years.size} / {int(years.min())} to {int(years.max())}")

# ------------------------------------------------------------------ S7.5: name-only scores against passages
p = passages()
put("agreement", "passages / scored / authors", f"{len(p)} / {p.chunk_inwardness_score.notna().sum()} / {p.wikidata_id.nunique()}")
names_author = p.flag_author_in_passage.astype(str) == "True"
put("agreement", "share of passages naming the author", round(names_author.mean(), 4))
everyone = authors(p)
for label, d in [("authors with >= 50 passages", everyone[everyone.n >= MIN_PASSAGES]), ("all authors", everyone),
                 ("passages naming the author removed, >= 50", authors(p[~names_author]).query("n >= 50"))]:
    r, pv, n = spearman(d.text, d.nameonly)
    put("agreement", f"rho name-only vs passage mean, {label}", f"{r:.3f} (n = {n}, p = {pv:.2g})")
# authors lost between the passages and the audit
per_author = p.groupby("wikidata_id").agg(scored=("chunk_inwardness_score", "count"), nameonly=("inwardness_score_nameonly", "first"))
put("matching", "authors with fewer than 50 scored passages", int((per_author.scored < MIN_PASSAGES).sum()))
put("matching", "authors with 50 scored passages but no name-only score", int(((per_author.scored >= MIN_PASSAGES) & per_author.nameonly.isna()).sum()))
d = everyone[everyone.n >= MIN_PASSAGES]
put("agreement", "SD text / name-only; range of passage means",
    f"{d.text.std():.3f} / {d.nameonly.std():.3f}; {d.text.min():.2f} to {d.text.max():.2f}")
rows = []
for title in ["Aristotle and Ancient Educational Ideals", "Lives of the Necromancers", "History of Dogma",
              "The Development of Metaphysics in Persia", "Nietzsche and Other Exponents", "Bloudy Tenent"]:
    q = p[p.book_name.astype(str).str.contains(title, regex=False)]
    rows.append(dict(author=q.name_en.iloc[0], text=title, passages=int(q.chunk_inwardness_score.count()),
                     passage_mean=round(q.chunk_inwardness_score.mean(), 2), nameonly=q.inwardness_score_nameonly.iloc[0]))
save(pd.DataFrame(rows), "divergent_texts")

# ------------------------------------------------------------------ S7.3, S7.4: passages per author, author names
main_score = clean.drop_duplicates("wikidata_id").set_index("wikidata_id").inwardness_score
pilot = pd.read_csv(f"{DATA}/texts/pilot_passages.csv")
pilot["nameonly"] = pilot.wikidata_id.map(main_score)
pilot = pilot.merge(pilot[["name_en", "nameonly"]].drop_duplicates("name_en")
                    .rename(columns={"name_en": "name_shuffled", "nameonly": "wrong_nameonly"}), on="name_shuffled", how="left")
number = lambda d, c: pd.to_numeric(d[c], errors="coerce")
put("passages", "pilot authors / with a name-only score", f"{pilot.wikidata_id.nunique()} / {int(pilot.nameonly.notna().sum())}")
rows = []
for a, b in [("inwardness_4o_shuffled", "inwardness_4o_noname"), ("inwardness_4o_shuffled", "wrong_nameonly"),
             ("inwardness_4o_name", "nameonly"), ("inwardness_4o_noname", "nameonly")]:
    r, pv, n = spearman(number(pilot, a), number(pilot, b))
    rows.append(dict(x=a, y=b, rho=round(r, 3), p=float(f"{pv:.2g}"), n=n))
save(pd.DataFrame(rows), "name_cue")
# ten books scored in full: 95th percentile of |mean of n random passages - book mean|, 500 shuffles
convergence = pd.read_csv(f"{DATA}/texts/book_convergence.csv")
rng = np.random.default_rng(42)
rows, curves = [], []
for (name, book), q in convergence.groupby(["name_en", "book_name"]):
    v = pd.to_numeric(q.inwardness_score, errors="coerce").dropna().to_numpy()
    shuffles = np.array([rng.permutation(v) for _ in range(500)])
    means = shuffles.cumsum(1) / np.arange(1, len(v) + 1)
    p95 = np.quantile(np.abs(means - v.mean()), .95, axis=0)
    row = dict(author=name, book=book, scored_passages=len(v), mean=round(v.mean(), 2),
               n_for_error_below_0_3=next((n for n in range(10, min(len(v), 200) + 1, 10) if p95[n - 1] < .3), None))
    for n in (50, 100, 150, 200):
        row[f"p95_error_n{n}"] = round(p95[n - 1], 2) if n <= len(v) else None
    rows.append(row)
    curves.append(pd.DataFrame({"author": name, "book": book, "passages": np.arange(1, len(v) + 1), "p95_error": p95}))
save(pd.DataFrame(rows), "convergence")
save(pd.concat(curves), "convergence_curves")

# ------------------------------------------------------------------ S9.3 schools, S4.4 justifications
schools = pd.read_csv(f"{DATA}/database/schools.csv").drop_duplicates("wikidata_id")
x = clean[["wikidata_id", "impact_year", "inwardness_score"]].merge(schools, on="wikidata_id", how="left")
rows = []
for c in schools.columns[2:]:
    q = x[(pd.to_numeric(x[c], errors="coerce") == 1) & x.inwardness_score.notna()]
    rows.append(dict(school=c, thinkers=len(q), mean=round(q.inwardness_score.mean(), 2), sd=round(q.inwardness_score.std(), 2),
                     after_1900=int((q.impact_year > 1900).sum())))
save(pd.DataFrame(rows).sort_values("mean"), "schools")
KEY = ["Laozi", "Confucius", "Plato", "Aristotle", "Zeno of Citium", "Augustine of Hippo", "René Descartes", "Immanuel Kant",
       "Johann Gottlieb Fichte", "Søren Kierkegaard", "Friedrich Nietzsche", "Jean-Paul Sartre", "Al-Ghazali", "Zhu Xi",
       "Ibn Khaldun", "Wang Yangming"]
k = clean[clean.name_en.isin(KEY)].set_index("name_en").loc[KEY, ["impact_year", "inwardness_score", "gpt_justification_inwardness"]]
k["gpt_justification_inwardness"] = k.gpt_justification_inwardness.str.replace(r"\s*SCORE\s*=.*$", "", regex=True).str.strip()
save(k.reset_index(), "justifications")

# ------------------------------------------------------------------ S1.1, S3.5, S4.3: composition
books = pd.read_csv(f"{DERIVED}/corpus_books.csv")
index = pd.read_csv(f"{DERIVED}/corpus_index.csv", usecols=["gutenberg_id", "chunk_id"])
books["passages"] = books.gutenberg_id.map(index.gutenberg_id.value_counts())
dated = books[books.date.notna()]
labels = ["before 1500", "1500–1699", "1700–1799", "1800–1899", "1900–1949", "1950 and after"]
g = dated.assign(period=pd.cut(dated.date, [-np.inf, 1499, 1699, 1799, 1899, 1949, np.inf], labels=labels)) \
    .groupby("period", observed=False).agg(books=("gutenberg_id", "size"), authors=("author", "nunique"), passages=("passages", "sum"))
g.loc["All dated"] = [len(dated), dated.author.nunique(), dated.passages.sum()]
save(g.reset_index(), "study1_periods")
put("embeddings", "books / passages / undated books", f"{len(books)} / {len(index)} / {int(books.date.isna().sum())}")
window = books[books.in_window.astype(bool)]
put("embeddings", "primary window books / authors / passages", f"{len(window)} / {window.author.nunique()} / {int(window.passages.sum())}")
g = scored.groupby(period(scored.impact_year), observed=False).inwardness_score.agg(thinkers="size", mean="mean", sd="std", median="median")
g.loc["All"] = [len(scored), scored.inwardness_score.mean(), scored.inwardness_score.std(), scored.inwardness_score.median()]
save(g.round(2).reset_index(names="period"), "study2_periods")
d = scored.inwardness_score.astype(int).value_counts().sort_index()
save(pd.DataFrame({"score": d.index, "thinkers": d.values, "share_pct": (100 * d.values / len(scored)).round(1)}), "score_distribution")
g = model.groupby("macro_region").inwardness_score.agg(thinkers="size", mean="mean").sort_values("thinkers", ascending=False)
g["share_pct"] = (100 * g.thinkers / len(model)).round(1)
save(g.round(2).reset_index(), "regions_model")
put("composition", "clean sample: share impact year > 1800 (scored)", round((scored.impact_year > 1800).mean(), 4))
put("composition", "main model: share after 1950", round((model.impact_year > 1950).mean(), 4))

save(pd.DataFrame(numbers), "numbers")
print(pd.DataFrame(numbers).to_string(index=False))
