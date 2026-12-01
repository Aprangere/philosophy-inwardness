# 01_familiarity.py: study population and external checks of the familiarity filter (Supplement S3.2, S3.3, S3.5).
#   Funnel from the database query to the main model; invented names; share passing the filter among thinkers with an entry in a
#   philosophy encyclopaedia; familiarity against language editions; random draw of retained thinkers;
#   pass rate and composition by macro-region.
#
# Reads:   data/database/*, results/derived/clean_sample.xlsx
# Writes:  results/tables/{funnel, invented_names, reference_entries, random_draw, filter_by_region,
#          composition_by_region, familiarity_numbers}.csv
import pandas as pd
from scipy.stats import spearmanr

from common import DATA, TABLES, sample

DB = f"{DATA}/database"
clean = sample()
humans = pd.read_csv(f"{DB}/cultura_query.csv", low_memory=False)
scored = pd.read_excel(f"{DB}/familiarity.xlsx")
# the familiarity pass also scored rows of invented names; the individuals of the query are the real ones
is_real = scored.wikidata_id.isin(humans.wikidata_id)
real, invented = scored[is_real].copy(), scored[~is_real]
retained = pd.read_csv(f"{DB}/retained_thinkers.csv", low_memory=False)
numbers = []


def put(quantity, value):
    numbers.append(dict(quantity=quantity, value=value))
    print(f"{quantity}: {value}")


# ------------------------------------------------------------------ funnel (S3.1) and invented names (S3.2)
main = clean[clean.inwardness_score.notna() & (clean.impact_year >= 1000) & clean.macro_region.notna()]
funnel = [("Cultura query", len(humans)), ("with region and impact year", len(real)),
          ("familiarity score >= 4", int((real.Score_Knowledge >= 4).sum())), ("deduplicated by name", retained.name_en.nunique()),
          ("clean sample", len(clean)), ("with inwardness score", int(clean.inwardness_score.notna().sum())), ("main model", len(main))]
pd.DataFrame(funnel, columns=["step", "thinkers"]).to_csv(f"{TABLES}/funnel.csv", index=False)
put("distinct real names scored for familiarity", real.name_en.nunique())
for s, n in real.Score_Knowledge.value_counts().sort_index().items():
    put(f"real individuals with familiarity {int(s)}", int(n))
put("invented-name rows", len(invented))
distinct = invented.drop_duplicates("name_en")
put("invented names (distinct)", len(distinct))
for s, n in distinct.Score_Knowledge.value_counts().sort_index().items():
    put(f"invented names with familiarity {int(s)}", int(n))

distinct[["name_en", "Score_Knowledge"]].sort_values(["Score_Knowledge", "name_en"]).to_csv(f"{TABLES}/invented_names.csv", index=False)

# ------------------------------------------------------------------ philosophy encyclopaedias (S3.3)
entries = pd.read_csv(f"{DB}/encyclopaedia_entries.csv")
works = entries.groupby("wikidata_id").reference_work.agg(lambda s: "; ".join(sorted(set(s)))).reset_index()
m = real[["wikidata_id", "name_en", "impact_year", "Score_Knowledge"]].merge(works, on="wikidata_id", how="left")
m["has_entry"], m["retained"] = m.reference_work.notna(), m.Score_Knowledge >= 4
has = m[m.has_entry]
groups = [("no entry in any of the five works", m[~m.has_entry]), ("entry in at least one work", has)]
groups += [(f"entry in {w}", m[m.reference_work.fillna("").str.contains(w)]) for w in ["SEP", "IEP", "Renaissance", "Medieval", "Islamic"]]
groups += [("entry in SEP or IEP", m[m.reference_work.fillna("").str.contains("SEP|IEP")]),
           ("with entry, impact year before 1700", has[has.impact_year < 1700]),
           ("with entry, impact year 1700 or later", has[has.impact_year >= 1700])]
pd.DataFrame([dict(group=g, n=len(d), n_retained=int(d.retained.sum()), pct_retained=round(100 * d.retained.mean(), 1))
              for g, d in groups]).to_csv(f"{TABLES}/reference_entries.csv", index=False)
missed = has[~has.retained]
put("people in the five works", entries.wikidata_id.nunique())
put("with an entry but not retained", len(missed))
put("of these, impact year before 1700 (%)", round(100 * (missed.impact_year < 1700).mean()))

# ------------------------------------------------------------------ language editions
pool = real[["wikidata_id", "Score_Knowledge"]].merge(pd.read_csv(f"{DB}/sitelinks.csv"), on="wikidata_id", how="left") \
    .fillna({"sitelinks": 0})
put("rho familiarity, sitelinks (all individuals)", round(spearmanr(pool.Score_Knowledge, pool.sitelinks)[0], 3))

# ------------------------------------------------------------------ random draw of retained thinkers (S3.3)
r = clean[["wikidata_id", "name_en", "impact_year", "Score_Knowledge"]].dropna(subset=["name_en"])
r = r[~r.name_en.astype(str).str.fullmatch(r"[A-Za-z0-9+/]{16,}={0,2}")]       # a few names are stored encoded
r.sample(40, random_state=7).sort_values("impact_year").to_csv(f"{TABLES}/random_draw.csv", index=False)


# ------------------------------------------------------------------ macro-regions (S3.5)
def region(x):
    if pd.isna(x):
        return "Unspecified"
    return str(x).split(";")[0].strip() + " (mixed)" if ";" in str(x) else x


real["macro_region"] = real.macro_region.apply(region)
g = real.dropna(subset=["Score_Knowledge"]).groupby("macro_region").agg(
    n_raw_query=("Score_Knowledge", "size"), mean_score_knowledge=("Score_Knowledge", "mean"),
    pct_score1_unknown=("Score_Knowledge", lambda s: 100 * (s == 1).mean()),
    pct_pass_filter=("Score_Knowledge", lambda s: 100 * (s >= 4).mean())).reset_index()
g = g[g.n_raw_query >= 30].sort_values("n_raw_query", ascending=False)
g.round({"mean_score_knowledge": 2, "pct_score1_unknown": 1, "pct_pass_filter": 1}) \
    .to_csv(f"{TABLES}/filter_by_region.csv", index=False)

before, after = real.macro_region.value_counts(), real[real.Score_Knowledge >= 4].macro_region.value_counts()
rows = []
for name in sorted(set(before.index) | set(after.index), key=lambda k: -before.get(k, 0)):
    a, b = int(before.get(name, 0)), int(after.get(name, 0))
    pa, pb = 100 * a / len(real), 100 * b / after.sum()
    rows.append(dict(macro_region=name, n_raw_query=a, pct_raw_query=round(pa, 1), n_knowledge_filtered=b,
                     pct_knowledge_filtered=round(pb, 1), pct_point_change=round(pb - pa, 1)))
pd.DataFrame(rows).sort_values("pct_raw_query", ascending=False).to_csv(f"{TABLES}/composition_by_region.csv", index=False)

pd.DataFrame(numbers, dtype=object).to_csv(f"{TABLES}/familiarity_numbers.csv", index=False)
