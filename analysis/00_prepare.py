# 00_prepare.py: builds the data used by every other script (Supplement S3.4).
#   1. Clean sample: entries for which the model described a namesake are removed, and scores attached to the wrong bearer of a
#      shared name are moved to the right one. The decisions taken by hand are in cleaning_decisions.py.
#   2. The cross-model sample, cleaned in the same way.
#   3. The validation passages, restricted to the clean sample and joined with each author's name-only score.
#
# Reads:   data/names/{annotations_raw.xlsx, verification.csv, cross_model_raw.csv}, data/database/retained_thinkers.csv,
#          data/texts/passages.csv
# Writes:  results/derived/{corrected_sample.xlsx, clean_sample.xlsx, cross_model.csv, passages.csv}
#          results/tables/{shared_names, verification_review, excluded_entries}.csv
import pandas as pd

from cleaning_decisions import RESOLUTION, REVIEW, SUBSTITUTED
from common import DATA, DERIVED, TABLES

SCORES = ["inwardness_score", "gpt_justification_inwardness", "ambiguity_score", "gpt_justification_ambiguity"]
raw = pd.read_excel(f"{DATA}/names/annotations_raw.xlsx")
database = pd.read_csv(f"{DATA}/database/retained_thinkers.csv")

# ------------------------------------------------------------------ steps 1 and 2: shared names and substitutions on unique names
shared = database.loc[database.name_en.duplicated(keep=False), "name_en"].unique()
assert set(shared) == set(RESOLUTION), "every shared name needs a decision"
log, moved_rows, drop_ids = [], [], set()
for name in shared:
    action, target, described = RESOLUTION[name]
    entries = database[database.name_en == name]
    assert (raw.name_en == name).sum() == 1, name
    scored = raw[raw.name_en == name].iloc[0]
    assert action == "drop" or target in set(entries.wikidata_id), f"{name}: {target} is not an entry"
    for e in entries.itertuples(index=False):
        if action == "drop":
            outcome = ("dropped: homonyms cannot be told apart" if "cannot be told apart" in described
                       else "dropped: GPT scored someone else")
        elif e.wikidata_id == target:
            outcome = "kept (score attached to this entry)"
        else:
            outcome = "dropped: homonym, never actually scored"
        log.append({"name_en": name, "wikidata_id": e.wikidata_id, "impact_year": e.impact_year, "occupations": e.occupations,
                    "was_kept_by_dedup": e.wikidata_id == scored.wikidata_id, "action": action, "outcome": outcome,
                    "gpt_scored_as": described, "passed_knowledge_filter_for_wrong_reason": e.wikidata_id != target,
                    "gpt_justification": scored.gpt_justification_inwardness})
    drop_ids.add(scored.wikidata_id)                  # the row kept by deduplication is replaced or dropped
    if action != "drop":
        row = database[database.wikidata_id == target].iloc[0].to_dict()
        row.update({c: scored[c] for c in SCORES})
        moved_rows.append(row)
for name, described in SUBSTITUTED.items():
    assert (raw.name_en == name).sum() == 1, name
    scored = raw[raw.name_en == name].iloc[0]
    drop_ids.add(scored.wikidata_id)
    log.append({"name_en": name, "wikidata_id": scored.wikidata_id, "impact_year": scored.impact_year,
                "occupations": scored.occupations, "was_kept_by_dedup": True, "action": "drop",
                "outcome": "dropped: GPT scored someone else (unique name, other period)", "gpt_scored_as": described,
                "passed_knowledge_filter_for_wrong_reason": True, "gpt_justification": scored.gpt_justification_inwardness})
log = pd.DataFrame(log)
corrected = pd.concat([raw[~raw.wikidata_id.isin(drop_ids)], pd.DataFrame(moved_rows)], ignore_index=True)[raw.columns]
assert corrected.wikidata_id.is_unique
corrected.to_excel(f"{DERIVED}/corrected_sample.xlsx", index=False)
log.to_csv(f"{TABLES}/shared_names.csv", index=False)
corrected = pd.read_excel(f"{DERIVED}/corrected_sample.xlsx")

# ------------------------------------------------------------------ step 3: review of the negative verification answers
check = pd.read_csv(f"{DATA}/names/verification.csv")
review = (check[check.justification_matches_person == "NO"]
          .merge(corrected[["wikidata_id", "name_en", "country", "occupations", "inwardness_score",
                            "gpt_justification_inwardness"]].drop(columns="name_en"), on="wikidata_id")
          .sort_values("name_en").reset_index(drop=True))
assert len(REVIEW) == len(review) == 179
LABEL = {"S": "substitution: drop", "M": "right person, metadata error: keep", "U": "uncertain", "N": "no score"}
review["review"] = [LABEL[REVIEW[i][0]] for i in range(len(review))]
review["person_scored_or_note"] = [REVIEW[i][1] for i in range(len(review))]


def namesake_in_sample(i, row):
    """Is the person actually described in the sample as another entry?"""
    if REVIEW[i][0] != "S":
        return None
    namesake = REVIEW[i][1].split(" (")[0]
    return bool(((corrected.name_en == namesake) & (corrected.wikidata_id != row.wikidata_id)).any())


review["namesake_in_sample"] = [namesake_in_sample(i, r) for i, r in review.iterrows()]
review = review[["name_en", "wikidata_id", "impact_year", "country", "occupations", "inwardness_score", "check_reason", "review",
                 "person_scored_or_note", "namesake_in_sample", "gpt_justification_inwardness"]]
review.to_csv(f"{TABLES}/verification_review.csv", index=False)
substituted = review[review.review.str.startswith("substitution")]

# ------------------------------------------------------------------ clean sample and excluded entries
by_name = log[log.outcome.str.startswith("dropped")][["wikidata_id", "name_en", "impact_year", "outcome"]]
by_name = by_name.rename(columns={"outcome": "reason"}).assign(step="homonym resolution")
by_review = substituted[["wikidata_id", "name_en", "impact_year"]].assign(
    reason="GPT scored someone else: " + substituted.person_scored_or_note, step="verification + manual review")
excluded = pd.concat([by_name, by_review], ignore_index=True)
excluded.to_csv(f"{TABLES}/excluded_entries.csv", index=False)
clean = corrected[~corrected.wikidata_id.isin(substituted.wikidata_id)].merge(
    check[["wikidata_id", "justification_matches_person"]].rename(columns={"justification_matches_person": "justification_check"}),
    on="wikidata_id", how="left")
assert clean.wikidata_id.is_unique
clean.to_excel(f"{DERIVED}/clean_sample.xlsx", index=False)
clean = pd.read_excel(f"{DERIVED}/clean_sample.xlsx")
print(f"name-only sample: {len(raw):,} annotated -> {len(corrected):,} after shared names -> {len(clean):,} clean; "
      f"{len(excluded)} database entries excluded")

# ------------------------------------------------------------------ cross-model sample (scored by name: same rules)
kept = log[log.outcome.str.startswith("kept")]
dropped_names = set(log.name_en) - set(kept.name_en)
moved = kept[~kept.was_kept_by_dedup].merge(corrected[["wikidata_id", "impact_year", "macro_region"]], on="wikidata_id",
                                            suffixes=("_log", "")).set_index("name_en")
cross = pd.read_csv(f"{DATA}/names/cross_model_raw.csv")
cross = cross[~cross.name_en.isin(dropped_names)].copy()
redated = cross.name_en.isin(moved.index)
for c in ["impact_year", "macro_region"]:
    cross.loc[redated, c] = cross.loc[redated, "name_en"].map(moved[c])
cross = cross[~cross.name_en.isin(set(substituted.name_en))]
cross.to_csv(f"{DERIVED}/cross_model.csv", index=False)
print(f"cross-model sample: {len(cross)} thinkers")

# ------------------------------------------------------------------ validation passages
p = pd.read_csv(f"{DATA}/texts/passages.csv", dtype=str, keep_default_na=False)
p = p[~p.wikidata_id.isin(excluded.wikidata_id) & (p.flag_nontext_title != "True")].copy()
names = clean.set_index("wikidata_id")
p["inwardness_score_nameonly"] = p.wikidata_id.map(names.inwardness_score)
p["ambiguity_score_nameonly"] = p.wikidata_id.map(names.ambiguity_score)
p.to_csv(f"{DERIVED}/passages.csv", index=False)
print(f"validation passages: {len(p):,} by {p.wikidata_id.nunique()} authors")
