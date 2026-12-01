# analysis/: from data/ to results/

| File | Content |
|---|---|
| `00_prepare.py` | Cleaning: homonyms and name substitutions, validation passages |
| `01_familiarity.py` | Study population and familiarity filter |
| `02_models.R` | Models of the name-only scores and their checks |
| `03_dating.R` | Dating the turn |
| `04_texts.R` | Name-only scores against full texts |
| `05_correction.py` | Correction of the trend with the texts |
| `06_audit.py` | Audit procedures of Dubourg and Thouzeau |
| `07_embeddings.py` | Study 1: text embeddings |
| `08_descriptives.py` | Compositions, passage checks, schools, key thinkers |
| `09_figures.R` | Figures of Study 2 |
| `10_figures.py` | Figures of Study 1 and assembly of the panels |
| `11_supplement_figures.py` | Flowcharts and summary figures |
| `cleaning_decisions.py` | The cleaning decisions taken by hand, used by `00_prepare.py` |
| `common.py`, `common.R` | Shared paths and functions |
| `dubourg_thouzeau/` | Published code of Dubourg and Thouzeau, run by `06_audit.py` |
