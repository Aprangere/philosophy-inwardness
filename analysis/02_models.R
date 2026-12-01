# 02_models.R: every model of the name-only scores (paper Section 3.2; Supplement S5, S6.1 to S6.4, S6.6, S9.1, S9.2).
#   Main model and random-effects structures; permutation test; controls; familiarity; United Kingdom against Germany and
#   France; regional slopes; Sources of the Self; cross-model comparison; raw against clean sample; sensitivity to the
#   verification of the justifications.
#
# Reads:   results/derived/{clean_sample, corrected_sample, cross_model}, data/names/{annotations_raw.xlsx, cross_model_raw.csv,
#          verification.csv, sources_of_self_tag.csv}, results/tables/verification_review.csv
# Writes:  results/tables/{checks, raw_vs_clean, sensitivity, main_model, occupation_effects, occupation_prevalence,
#          random_effects, no_occupation, regional_slopes, permutations, permutation_summary, cross_model_agreement}.csv
source("analysis/common.R")
suppressPackageStartupMessages(library(segmented))
save_table <- function(x, name) { write_csv(x, file.path(TABLES, paste0(name, ".csv"))); invisible(x) }

fit <- function(rhs, d, occ) fit_lmer(paste("inwardness_score ~", rhs, "+", occ), d)
row <- function(check, estimate = NA, se = NA, p = NA, n = NA, note = "") tibble(check, estimate, se, p, n, note)
term <- function(m, t, check, note = "") { s <- coef(summary(m))[t, ]; row(check, s[["Estimate"]], s[["Std. Error"]], s[["Pr(>|t|)"]], nobs(m), note) }
tags <- read_csv("data/names/sources_of_self_tag.csv", show_col_types = FALSE)

# ── The same checks on the clean and on the raw sample ────────────────────────
checks_on <- function(raw) {
  S <- model_sample(raw); d <- S$d; occ <- S$occ
  main <- fit("yc + (1 | macro_region)", d, occ)
  slopes <- suppressWarnings(fit("yc + (1 + yc | macro_region)", d, occ))
  uncor <- suppressWarnings(fit("yc + (1 | macro_region) + (0 + yc | macro_region)", d, occ))
  checks <- list(term(main, "yc", "Year, main model (random intercepts)"),
                 term(slopes, "yc", "Year, correlated random slopes (pre-registered)", ifelse(isSingular(slopes), "singular", "")),
                 term(uncor, "yc", "Year, uncorrelated random slopes", ifelse(isSingular(uncor), "singular", "")))

  # occupation controls: religion coefficient under the prevalence rule, and with "intellectual" added back
  with_int <- fit("yc + intellectual + (1 | macro_region)", d, occ)
  checks <- c(checks, list(term(main, "religion", "Religion dummy, controls of the prevalence rule"),
                           term(with_int, "religion", "Religion dummy, \"intellectual\" added"),
                           term(with_int, "yc", "Year, \"intellectual\" added")))

  # familiarity score x year
  d$fam <- d$Score_Knowledge - mean(d$Score_Knowledge)
  k <- fit("yc * fam + (1 | macro_region)", d, occ)
  checks <- c(checks, list(term(k, "yc:fam", "Year x familiarity score",
                                paste0("score 4: ", sum(d$Score_Knowledge == 4), "; score 5: ", sum(d$Score_Knowledge == 5)))))

  # United Kingdom against Germany and France (OLS, no controls)
  all <- read_sample(raw) %>%
    filter(impact_year >= 1000, !is.na(inwardness_score), country %in% c("United Kingdom", "Germany", "France")) %>%
    mutate(uk = country == "United Kingdom", yc = impact_year / 100)
  for (g in list(list("United Kingdom", all$uk), list("Germany + France", !all$uk),
                 list("Germany", all$country == "Germany"), list("France", all$country == "France")))
    checks <- c(checks, list(term(lm(inwardness_score ~ yc, all[g[[2]], ]), "yc", paste("Year slope,", g[[1]]))))
  i <- lm(inwardness_score ~ yc * uk, all)
  checks <- c(checks, list(term(i, "yc:ukTRUE", "Year x United Kingdom (against Germany + France)")))

  # thinkers discussed in Sources of the Self (random intercept for macro-region, no occupation controls)
  s <- read_sample(raw) %>% filter(impact_year >= 1000, !is.na(macro_region)) %>% left_join(tags, by = "name_en") %>%
    mutate(tagged = replace_na(in_sources_of_self, 0), yc = (impact_year - round(median(impact_year))) / 100) %>%
    filter(!is.na(inwardness_score))
  for (g in list(list(s[s$tagged == 0, ], "yc", "Year slope, not discussed in Sources of the Self"),
                 list(s[s$tagged == 1, ], "yc", "Year slope, discussed in Sources of the Self"),
                 list(s, "yc * tagged", "Year x discussed in Sources of the Self"))) {
    m <- suppressWarnings(fit_lmer(paste("inwardness_score ~", g[[2]], "+ (1 | macro_region)"), g[[1]]))
    checks <- c(checks, list(term(m, if (g[[2]] == "yc") "yc" else "yc:tagged", g[[3]], ifelse(isSingular(m), "singular", ""))))
  }

  # cross-model sample
  x <- read.csv(if (raw) "data/names/cross_model_raw.csv" else file.path(DERIVED, "cross_model.csv"))
  long <- bind_rows(x %>% transmute(name_en, impact_year, model = "GPT-4o", score = inwardness_score),
                    x %>% transmute(name_en, impact_year, model = "Claude Haiku 4.5", score = haiku_inwardness_score),
                    x %>% transmute(name_en, impact_year, model = "Mistral Large", score = mistral_inwardness_score)) %>%
    filter(!is.na(score), !is.na(impact_year)) %>% mutate(yc = impact_year / 100)
  for (mm in unique(long$model))
    checks <- c(checks, list(term(lm(score ~ yc, long[long$model == mm, ]), "yc", paste("Cross-model year slope,", mm))))
  an <- anova(lm(score ~ yc + model, long), lm(score ~ yc * model, long))
  checks <- c(checks, list(row("Cross-model: year x model", an$F[2], NA, an$`Pr(>F)`[2], nrow(long),
                               paste0("F(", an$Df[2], ", ", an$Res.Df[2], ")"))))

  # freely estimated breakpoint (same controls, region as fixed effect)
  ols <- lm(as.formula(paste("inwardness_score ~ impact_year + macro_region +", occ)),
            read_sample(raw) %>% filter(!is.na(macro_region), !is.na(inwardness_score)))
  set.seed(1)
  sg <- segmented(ols, seg.Z = ~impact_year, psi = 1700)
  checks <- c(checks, list(row("Free breakpoint (year)", sg$psi[1, "Est."], sg$psi[1, "St.Err"], NA, nobs(sg))))
  list(S = S, main = main, slopes = slopes, uncor = uncor, checks = bind_rows(checks), cross = x)
}

C <- checks_on(raw = FALSE)
R <- checks_on(raw = TRUE)
save_table(C$checks, "checks")
save_table(R$checks %>% dplyr::select(check, raw = estimate, raw_p = p, raw_n = n) %>%
             left_join(C$checks %>% dplyr::select(check, clean = estimate, clean_p = p, clean_n = n), by = "check"), "raw_vs_clean")

# ── Main model: coefficients, occupation effects (Figure 6c), random-effects structures ──
d <- C$S$d; occ <- C$S$occ
co <- coef(summary(C$main)) %>% as.data.frame() %>% rownames_to_column("term") %>%
  transmute(term = gsub("`", "", term), estimate = Estimate, se = `Std. Error`,
            ci_low = Estimate - 1.96 * `Std. Error`, ci_high = Estimate + 1.96 * `Std. Error`, df = df, t = `t value`, p = `Pr(>|t|)`)
save_table(co, "main_model")
save_table(co %>% filter(term %in% attr(occ, "columns")) %>%
             transmute(term = str_to_title(str_replace_all(term, "\\.", " ")) %>% str_replace_all(" And ", " and "),
                       estimate, se, pval = p, ci_lo = ci_low, ci_hi = ci_high), "occupation_effects")
save_table(map2_dfr(list(C$main, C$slopes, C$uncor), c("Random intercepts (main)", "Correlated random slopes", "Uncorrelated random slopes"),
  function(m, label) {
    v <- as.data.frame(VarCorr(m)); s <- coef(summary(m))["yc", ]
    get <- function(a, b = NA) { z <- v$sdcor[v$var1 %in% a & (if (is.na(b)) is.na(v$var2) else v$var2 %in% b)]; if (length(z)) z[1] else NA }
    tibble(structure = label, b = s[["Estimate"]], se = s[["Std. Error"]], df = s[["df"]], p = s[["Pr(>|t|)"]],
           sd_intercept = get("(Intercept)"), sd_slope = get("yc"), corr = get("(Intercept)", "yc"),
           sd_residual = sigma(m), singular = isSingular(m), AIC = AIC(m), n = nobs(m))
  }), "random_effects")

all_thinkers <- read_sample() %>% filter(impact_year >= 1000, !is.na(macro_region))
prevalence <- sort(colMeans(all_thinkers[OCCUPATIONS], na.rm = TRUE), decreasing = TRUE)
save_table(tibble(category = names(prevalence), prevalence_pct = round(100 * prevalence, 1),
                  in_model = prevalence >= .05 & prevalence <= .80), "occupation_prevalence")

# ── Slope without occupation dummies, and the share of religious thinkers (S6.2) ──
d$year100 <- d$impact_year / 100
without <- map_dfr(c("year only" = "inwardness_score ~ year100 + (1|macro_region)",
                     "with occupations" = paste("inwardness_score ~ year100 +", occ, "+ (1|macro_region)")),
                   function(f) { m <- lmer(as.formula(f), d); ci <- confint(m, "year100", method = "Wald")
                     tibble(b = fixef(m)[["year100"]], se = coef(summary(m))["year100", "Std. Error"], ci_low = ci[1], ci_high = ci[2], n = nobs(m)) },
                   .id = "model")
save_table(without %>% mutate(sd_score = sd(d$inwardness_score), religion_share_before_1500 = mean(d$religion[d$impact_year < 1500]),
                              religion_share_after_1900 = mean(d$religion[d$impact_year > 1900])), "no_occupation")

# ── Regional slopes (S6.4): OLS with a year x macro-region interaction ────────
f <- function(rhs) as.formula(paste("inwardness_score ~", rhs, "+", occ))
interaction_test <- anova(lm(f("yc + macro_region"), d), lm(f("yc * macro_region"), d))
separate <- lm(f("macro_region + macro_region:yc"), d)
s <- summary(separate)$coefficients; rows <- grep(":yc$", rownames(s))
regions <- tibble(macro_region = sub("^macro_region(.*):yc$", "\\1", rownames(s)[rows]), b = s[rows, 1], se = s[rows, 2],
                  ci_low = b - qt(.975, separate$df.residual) * se, ci_high = b + qt(.975, separate$df.residual) * se) %>%
  left_join(count(d, macro_region, name = "n"), by = "macro_region") %>% arrange(desc(b))
d$west <- as.integer(d$macro_region == "Western Europe")
we <- summary(lm(f("yc * west + macro_region"), d))$coefficients["yc:west", ]
save_table(regions %>% mutate(F = interaction_test$F[2], F_df1 = interaction_test$Df[2], F_df2 = interaction_test$Res.Df[2],
                              F_p = interaction_test$`Pr(>F)`[2], we_minus_rest = we[[1]], we_minus_rest_se = we[[2]], we_minus_rest_p = we[[4]]),
           "regional_slopes")

# ── Permutation test (Figure 6b): scores shuffled across thinkers, 1,000 refits ──
perm_formula <- f("yc + (1 | macro_region)")
year_coef <- function(data) fixef(suppressWarnings(lmer(perm_formula, data, REML = FALSE)))[["yc"]]
observed <- year_coef(d)
set.seed(42)
beta <- replicate(1000, { p <- d; p$inwardness_score <- sample(p$inwardness_score); year_coef(p) })
save_table(tibble(beta = beta, observed = observed), "permutations")
save_table(tibble(permutations = length(beta), null_mean = mean(beta), null_sd = sd(beta), q025 = quantile(beta, .025),
                  q975 = quantile(beta, .975), reaching_observed = sum(abs(beta) >= abs(observed))), "permutation_summary")

# ── Cross-model agreement (S9.1) ──────────────────────────────────────────────
x <- C$cross
agreement <- pmap_dfr(list(c("Inwardness", "Inwardness", "Inwardness", "Ambiguity"),
                           c("GPT-4o vs Haiku", "GPT-4o vs Mistral", "Haiku vs Mistral", "GPT-4o vs Haiku"),
                           c("inwardness_score", "inwardness_score", "haiku_inwardness_score", "ambiguity_score"),
                           c("haiku_inwardness_score", "mistral_inwardness_score", "mistral_inwardness_score", "haiku_ambiguity_score")),
  function(dimension, pair, a, b) {
    v <- na.omit(data.frame(x = x[[a]], y = x[[b]]))
    tibble(dimension, pair, n = nrow(v), pearson_r = round(cor(v$x, v$y), 3), spearman_rho = round(cor(v$x, v$y, method = "spearman"), 3),
           pct_exact = round(100 * mean(v$x == v$y), 1), pct_within1 = round(100 * mean(abs(v$x - v$y) <= 1), 1))
  })
save_table(agreement, "cross_model_agreement")

# ── Sensitivity to the verification of the justifications (S6.3) ──────────────
check <- read_csv("data/names/verification.csv", show_col_types = FALSE) %>% dplyr::select(wikidata_id, justification_matches_person)
review <- read_csv(file.path(TABLES, "verification_review.csv"), show_col_types = FALSE)
substituted <- review$wikidata_id[startsWith(review$review, "substitution")]
uncertain <- review$wikidata_id[review$review == "uncertain"]
corrected <- readxl::read_excel(file.path(DERIVED, "corrected_sample.xlsx")) %>% left_join(check, by = "wikidata_id") %>%
  filter(impact_year >= 1000, !is.na(macro_region), !is.na(inwardness_score))
sensitivity <- function(v, label) {
  o <- occupation_terms(v)
  v <- v %>% mutate(yc = (impact_year - round(median(impact_year))) / 100)
  map_dfr(c(intercepts = "(1 | macro_region)", slopes = "(1 + yc | macro_region)"), function(random) {
    m <- fit(paste("yc +", random), v, o); s <- summary(m)$coefficients["yc", ]
    tibble(sample = label, n = nrow(v), b = s[[1]], se = s[[2]], p = s[[5]], singular = isSingular(m))
  }, .id = "random_effects")
}
save_table(bind_rows(
  sensitivity(corrected, "all (after the shared-name step)"),
  sensitivity(filter(corrected, !wikidata_id %in% substituted), "without reviewed substitutions"),
  sensitivity(filter(corrected, !wikidata_id %in% c(substituted, uncertain)), "without reviewed substitutions and uncertain"),
  sensitivity(filter(corrected, justification_matches_person != "NO" | is.na(justification_matches_person)), "without NO"),
  sensitivity(filter(corrected, justification_matches_person == "YES"), "without NO and UNSURE")), "sensitivity")

options(width = 200); print(as.data.frame(co)); print(as.data.frame(C$checks))
