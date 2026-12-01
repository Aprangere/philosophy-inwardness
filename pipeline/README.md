# pipeline/: how the data were built

Condensed from the scripts run between April and October 2026, with the same prompts and model settings.

| File | Content | Produces |
|---|---|---|
| `01_query_cultura.sql` | Query of the Cultura database | `database/cultura_query.csv` |
| `02_prepare_database.R` | Occupation categories, GDP, 60 invented names | input of the familiarity scores |
| `03_annotate_names.py` | Model calls on names and occupations: familiarity filter, name-only scores, check of the justifications, schools, Claude Haiku and Mistral | `database/familiarity.xlsx`, `retained_thinkers.csv`, `schools.csv`, `names/` |
| `04_external_sources.py` | Wikipedia language editions, encyclopaedia entries, index of *Sources of the Self*, portraits | `database/sitelinks.csv`, `encyclopaedia_entries.csv`, `names/sources_of_self_tag.csv` |
| `05_gutenberg_passages.py` | Books of Project Gutenberg matched to thinkers and cut into passages | `texts/gutenberg_matches.csv` |
| `06_annotate_passages.py` | Scores of the passages and cleaning of the passage files | `texts/passages.csv`, `book_convergence.csv`, `pilot_passages.csv` |
| `07_fulltext_embeddings.py` | Full texts of the philosophy books and their embeddings (Study 1) | `texts/fulltext/`, `embeddings/` |
| `common.py` | Shared code: OpenAI Batch API, Gutenberg texts | |

`data/names/period_audit.csv` was written by hand.

## Running a step

```bash
py pipeline/03_annotate_names.py names-submit      # then names-retrieve once the batch has completed
```

A script run without a step lists its steps. Outputs go to `rebuild/`. The passage files are built in this order: `05 first`; `06 books`, `pilot` and `first`; `05 match` and `second`; `06 second` and `assemble`. The check of the justifications reads files written by `analysis/00_prepare.py`. Model calls read `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and `MISTRAL_API_KEY` from a file `.env`.

## Material that is not distributed

- Cultura database `cultura_03_2025.db` (`05`, step `match`): [doi 10.17605/OSF.IO/2EUXR](https://doi.org/10.17605/OSF.IO/2EUXR); paper: de Dampierre et al. (2026), [hal-05452762](https://hal.science/hal-05452762). The query of `01` ran on an earlier build.
- GDP per capita by region and decade, `gdp_weighted_pop_decade.csv` (`02`).
- Scan of *Sources of the Self*, and its index typed out from the OCR text (`04`).
