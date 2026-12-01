# results/tables/

## Sample and cleaning

| File | Content |
|---|---|
| `funnel.csv` | Thinkers left at each step, from the database query to the main model |
| `familiarity_numbers.csv` | Counts of the familiarity scores |
| `invented_names.csv` | Familiarity scores of the invented names |
| `reference_entries.csv` | Share passing the filter with and without an encyclopaedia entry |
| `random_draw.csv` | 40 thinkers drawn at random from the final sample |
| `filter_by_region.csv` | Familiarity scores and pass rate by macro-region |
| `composition_by_region.csv` | Regional composition before and after the filter |
| `shared_names.csv` | Decision on every entry that shares a name or was scored as someone else |
| `verification_review.csv` | Manual review of the justifications flagged as describing another person |
| `excluded_entries.csv` | Entries excluded from the clean sample, with the reason |
| `raw_vs_clean.csv` | Main results before and after the cleaning |
| `sensitivity.csv` | Year slope under stricter and looser exclusions |
| `score_distribution.csv` | Distribution of the name-only scores |
| `study2_periods.csv` | Thinkers and scores by period |
| `coverage.csv` | Authors with texts by period |
| `justifications.csv` | Scores and justifications of key thinkers |
| `numbers.csv` | Single counts used in the text and figures |

## Study 2: models

| File | Content |
|---|---|
| `main_model.csv` | Coefficients of the main model |
| `random_effects.csv` | The year slope under three random-effect structures |
| `checks.csv` | The year slope under each check |
| `with_controls.csv` | Corrected estimates with the model's controls |
| `occupation_prevalence.csv` | Frequency of each occupation category |
| `occupation_effects.csv` | Effect of each occupation on the score |
| `no_occupation.csv` | Year slope with and without occupations |
| `regional_slopes.csv` | Year slope in each macro-region |
| `regions_model.csv` | Thinkers and mean score by macro-region |
| `schools.csv` | Mean score by school of thought |
| `permutations.csv` | Year slopes with shuffled scores |
| `permutation_summary.csv` | Summary of the permutation test |
| `dating.csv` | Fit of the competing accounts of when the turn happened |
| `breakpoint.csv` | Estimated year of the change of slope |

## Study 2: texts and correction

| File | Content |
|---|---|
| `commentary_books.csv` | Books classed as commentaries |
| `commentary_agreement.csv` | Agreement between name-only and text scores, primary texts and commentaries |
| `divergent_texts.csv` | Texts that score far from their author's name-only score |
| `convergence.csv` | Error of a random subset of passages, for each of the ten books |
| `convergence_curves.csv` | The same error for every number of passages |
| `name_cue.csv` | Correlations between passage scores with and without a name |
| `cross_model_agreement.csv` | Agreement between the three models |
| `trend_slopes.csv` | Year slopes of name-only and text scores on the same authors |
| `slope_difference.csv` | Difference between these two slopes |
| `correction.csv` | Corrected slope under every method and window |
| `window_widths.csv` | Width of the corrected interval by window |
| `audit_representativeness.csv` | Authors with texts compared with the rest of the corpus |
| `audit_procedures.csv` | Output of the procedures of Dubourg and Thouzeau |
| `audit_difference_estimator.csv` | Their difference estimator and its components |
| `audit_gamma.csv` | Their test of a time trend in the model's error |

## Study 1: embeddings

| File | Content |
|---|---|
| `study1_periods.csv` | Books, authors and passages by period |
| `author_scores_openai.csv`, `author_scores_bge.csv` | Score of every author for every anchor pair |
| `h1.csv` | Test of the trend |
| `h2.csv` | Test against random directions and permuted dates |
| `null_slopes.csv` | Slopes of the random directions and permutations |
| `null_summary.csv` | Summary of these slopes |
| `robustness.csv` | Robustness checks |
| `variant_correlations.csv` | Correlations between variants of the score |
| `decade_means.csv` | Mean score by decade |
| `canonical_authors.csv` | Scores of the thirty well-known authors |
| `auc.csv` | How well the score separates the expected inward and outward authors |
| `books_Mill.csv`, `books_Wilde.csv` | Mean score of each book of Mill and of Wilde |
| `books_totals.csv` | Mean score of these two authors |
| `list_files.csv` | The trend without the Gutenberg files that only list works |
| `gpt_agreement.csv` | Correlations between embedding and GPT-4o scores |
| `gpt_authors.csv` | Both scores for the authors they share |
| `gpt_coverage.csv` | Passages and authors covered by both |
