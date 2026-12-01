# Quantifying the Inward Turn

Code and results for the paper by Prangere, Dubourg and Baumard. It asks whether the authority of moral and metaphysical claims moved "inward" (towards reflection, choice and the first person) over the history of philosophy.

- **Study 1** projects the text of English philosophy books on an inward-outward axis of text embeddings (1740–1949).
- **Study 2** scores 5,086 thinkers from their name alone with GPT-4o (1 = authority from without, 7 = from within) and checks these scores against 400 authors' own texts.

Pre-registrations: Study 1, [doi 10.17605/OSF.IO/F6ZHK](https://doi.org/10.17605/OSF.IO/F6ZHK); Study 2, [osf.io/j3puw](https://osf.io/j3puw).

Sources: the individuals and their metadata come from the Cultura database (de Dampierre et al., 2026, [hal-05452762](https://hal.science/hal-05452762); data: [doi 10.17605/OSF.IO/2EUXR](https://doi.org/10.17605/OSF.IO/2EUXR)); the texts come from [Project Gutenberg](https://www.gutenberg.org).

## Reproduce the results

1. **Get the data.** Download the data archive `data.zip` (about 6 GB, 7.5 GB unzipped) from **[Zenodo DOI to be added]** and unzip it in the repository root, so that it fills the folder `data/`.
2. **Install** Python 3.11 and R 4.5, then the packages:
   ```bash
   pip install -r requirements.txt
   Rscript install_packages.R
   ```
3. **Run:**
   ```bash
   python run_all.py
   ```

Tables are written to `results/tables/` and figures to `results/figures/`. No model or web service is called. A run takes under ten minutes on a laptop.

On Windows, `py` replaces `python`.

## What produces what

| Script (`analysis/`) | Content | Paper |
|---|---|---|
| `00_prepare.py` | Clean sample (homonyms) and validation passages | |
| `01_familiarity.py` | Study population and familiarity filter | |
| `02_models.R` | Models of the name-only scores and their checks | Section 3.2 |
| `03_dating.R` | Dating the turn | Table 3 |
| `04_texts.R` | Name-only scores against full texts | Section 3.2 |
| `05_correction.py` | Correction of the trend with the texts | Section 3.2 |
| `06_audit.py` | Audit procedures of Dubourg and Thouzeau | Section 3.2 |
| `07_embeddings.py` | Study 1 | Section 3.1 |
| `08_descriptives.py` | Compositions, passage checks, schools, key thinkers | |
| `09_figures.R` | Figures of Study 2 | Figures 6–8 |
| `10_figures.py` | Figures of Study 1, assembly of the panels | Figures 2–5, 7, 8 |
| `11_supplement_figures.py` | Flowcharts and summary figures | |

## Repository

```
run_all.py          runs everything in analysis/
analysis/           the scripts above, shared helpers, the hand-made cleaning decisions
data/               the downloaded data and portraits, described in data/README.md
results/            tables, figures and the clean name-only sample
pipeline/           how data/ was built: model calls, downloads and corpus construction
```

## Licence

[CC BY 4.0](LICENSE): reuse requires credit to Prangere, Dubourg and Baumard. The code in `analysis/dubourg_thouzeau/` is that of Dubourg and Thouzeau, copied unchanged; their terms apply.
