# 06_audit.py: the audit procedures of Dubourg and Thouzeau (2026) on our design (Supplement S8.6).
# Their two scripts (analysis/dubourg_thouzeau/) run unchanged. This script writes our data in their input format, so their column
# names are kept: Name = Wikidata id, Year = impact year, friendship_llm = name-only score, friendship_human = reference score,
# here the mean of the author's passages scored without the name (at least 50). Window: impact year >= 1000.
#
# Reads:   results/derived/{passages.csv, clean_sample.xlsx}
# Writes:  results/tables/{audit_procedures, audit_difference_estimator, audit_gamma}.csv
import os
import shutil
import subprocess
import sys

import pandas as pd
from scipy import stats

from common import DERIVED, MIN_PASSAGES, TABLES, authors, sample

MONTE_CARLO = "12000"
run = f"{DERIVED}/audit"
for folder in ("data", "scripts", "outputs"):
    os.makedirs(f"{run}/{folder}", exist_ok=True)

audit = authors().query("n >= @MIN_PASSAGES and year >= 1000")
corpus = sample()
corpus = corpus[corpus.inwardness_score.notna() & (corpus.impact_year >= 1000)]
corpus.rename(columns={"wikidata_id": "Name", "impact_year": "Year", "inwardness_score": "friendship_llm"})[
    ["Name", "Year", "friendship_llm"]].to_csv(f"{run}/data/friendship_corpus.csv", index=False)
audit.rename(columns={"wikidata_id": "Name", "year": "Year", "nameonly": "friendship_llm", "text": "friendship_human"})[
    ["Name", "Year", "friendship_llm", "friendship_human"]].to_csv(f"{run}/data/friendship_audit.csv", index=False)
print(f"corpus N = {len(corpus)}, audit n = {len(audit)}")

for script in ("01_friendship_demo.py", "02_friendship_ppi.py"):
    shutil.copy(f"analysis/dubourg_thouzeau/{script}", f"{run}/scripts/{script}")
    subprocess.run([sys.executable, f"{run}/scripts/{script}"], check=True,
                   env=dict(os.environ, MC=MONTE_CARLO, PYTHONIOENCODING="utf-8"))
# their output labels describe their own study (games rated by hand): renamed to ours, values untouched
LABELS = {"unique games, friendship_llm non-missing": "thinkers with a name-only score",
          "hand-coded by A. Javelle, blind to LLM scores": "authors with a text score",
          "0-6 points per decade": "score points per decade", "corpus minus audited games": "corpus minus audited authors",
          "n=346 games": f"n={len(audit)} authors", "human_only": "text_only", "human only": "text score only"}
for source, name in [("demo", "audit_procedures"), ("ppi", "audit_difference_estimator")]:
    with open(f"{run}/outputs/friendship_{source}_results.csv", encoding="utf-8") as f:
        text = f.read()
    for theirs, ours in LABELS.items():
        text = text.replace(theirs, ours)
    with open(f"{TABLES}/{name}.csv", "w", encoding="utf-8") as f:
        f.write(text)

# gamma (slope of name-only minus text on standardised year) also after rescaling the text score to the mean and SD of the
# name-only score, a step outside their protocol
year = (audit.year - audit.year.mean()) / audit.year.std()
rescaled = (audit.text - audit.text.mean()) / audit.text.std() * audit.nameonly.std() + audit.nameonly.mean()
rows = []
for label, reference in [("text score as is", audit.text), ("text score rescaled", rescaled)]:
    fit = stats.linregress(year, (audit.nameonly - reference) / corpus.inwardness_score.std())
    q = stats.t.ppf(.975, len(audit) - 2) * fit.stderr
    rows.append(dict(reference=label, gamma=fit.slope, ci_low=fit.slope - q, ci_high=fit.slope + q, p=fit.pvalue, n=len(audit)))
pd.DataFrame(rows).to_csv(f"{TABLES}/audit_gamma.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
