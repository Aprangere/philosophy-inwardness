# Data

## database/

| File | Content |
|---|---|
| `cultura_query.csv` | The 86,875 individuals returned by the query of the Cultura database, with impact year, occupations, country and macro-region |
| `familiarity.xlsx` | GPT-4o familiarity score (1–5) of the individuals with a region and an impact year, and of the invented names |
| `retained_thinkers.csv` | The 5,275 entries with a familiarity score of 4 or 5, with occupation categories |
| `sitelinks.csv` | Number of Wikipedia language editions per individual (Wikidata) |
| `encyclopaedia_entries.csv` | Individuals with an entry in one of five philosophy encyclopaedias (Wikidata properties) |
| `schools.csv` | Schools of thought of each thinker (GPT-4o, from the name) |

## names/

| File | Content |
|---|---|
| `annotations_raw.xlsx` | Name-only inwardness and ambiguity scores with their justifications, 5,226 thinkers, before the cleaning of homonyms |
| `verification.csv`, `verification_controls.csv` | Does each justification describe the person in the database? Answers on all thinkers and on 40 known errors |
| `cross_model_raw.csv` | The same prompt answered by GPT-4o, Claude Haiku 4.5 and Mistral Large on 300 thinkers |
| `period_audit.csv` | The 82 justifications flagged by the comparison of periods (read by hand; the 11 names dropped are listed in `analysis/cleaning_decisions.py`) |
| `sources_of_self_tag.csv` | Whether a thinker is named in the index of Taylor's *Sources of the Self* |

## texts/

| File | Content |
|---|---|
| `gutenberg_matches.csv` | Project Gutenberg books matched to thinkers |
| `passages.csv` | Up to 200 passages per author (400 authors), scored without the author's name |
| `book_convergence.csv` | Every passage of ten books, scored with the author's name in the prompt |
| `pilot_passages.csv` | 100 passages scored with no name, the author's name and another name |
| `fulltext/*.csv` | All passages of the English philosophy books of Project Gutenberg (Study 1) |

## embeddings/

`openai/` (text-embedding-3-large) and `bge/` (bge-m3): the passages of `texts/fulltext/` in the order of the files (English passages only), in blocks of 10,000 (`shard_*.npy`), the anchor sentences (`anchors.csv`) with their embeddings (`anchors_inward.npy`, `anchors_outward.npy`) and, for OpenAI, the number of tokens per block (`tokens.csv`).

## portraits/

| File | Content |
|---|---|
| `<name>.jpg` (34 files) | Portraits of Figures 3 and 5 |
| `portraits_credits.csv` | Artist, licence and source of each portrait |
| `portraits_index.csv` | Wikipedia page and image address of each download |
| `portraits_overrides.csv` | Portraits replaced by hand |
