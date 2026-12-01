# common.R: folders, data loaders and plot style shared by the R scripts. Run the scripts from the repository root.

suppressPackageStartupMessages({library(tidyverse); library(lme4); library(lmerTest)})

TABLES <- "results/tables"; FIGURES <- "results/figures"; DERIVED <- "results/derived"
for (d in c(TABLES, FIGURES, DERIVED)) dir.create(d, showWarnings = FALSE, recursive = TRUE)
MIN_PASSAGES <- 50                    # authors with a stable passage mean

OCCUPATIONS <- c("intellectual", "logic.and.mathematics", "physical.sciences", "life.sciences.and.medicine", "social.sciences",
                 "history.and.documentation", "language.and.textual.scholarship", "literature.and.poetry", "religion", "education",
                 "politics.and.law", "communication.and.media", "business.and.finance", "military", "music", "visual.arts",
                 "manual.labor", "exploration", "sports")

# ── Data (the derived files are written by 00_prepare.py) ─────────────────────
read_sample <- function(raw = FALSE)
  readxl::read_excel(if (raw) "data/names/annotations_raw.xlsx" else file.path(DERIVED, "clean_sample.xlsx"))

# occupation controls: dummies held by 5% to 80% of the thinkers, as a formula right-hand side
occupation_terms <- function(d) {
  occ <- intersect(OCCUPATIONS, names(d))
  prevalence <- sapply(occ, function(c) mean(d[[c]], na.rm = TRUE))
  occ <- occ[prevalence >= .05 & prevalence <= .80]
  structure(paste(paste0("`", occ, "`"), collapse = " + "), columns = occ)
}

# sample of the main model: impact year >= 1000, known macro-region, scored; year in centuries from the median
model_sample <- function(raw = FALSE) {
  d <- read_sample(raw) %>% filter(impact_year >= 1000, !is.na(macro_region))
  occ <- occupation_terms(d)
  list(d = d %>% mutate(yc = (impact_year - round(median(impact_year))) / 100) %>% filter(!is.na(inwardness_score)), occ = occ)
}

fit_lmer <- function(formula, data)
  lmer(as.formula(formula), data = data, REML = FALSE, control = lmerControl(optimizer = "bobyqa"))

# one value per validation author
read_passages <- function() read.csv(file.path(DERIVED, "passages.csv"), stringsAsFactors = FALSE) %>%
  mutate(across(c(chunk_inwardness_score, chunk_ambiguity_score, inwardness_score_nameonly, ambiguity_score_nameonly, impact_year),
                ~ suppressWarnings(as.numeric(.x))))

author_means <- function(passages) passages %>%
  group_by(wikidata_id) %>%
  summarise(name_en = first(name_en), impact_year = first(impact_year), macro_region = first(macro_region),
            nameonly = first(na.omit(inwardness_score_nameonly)), text = mean(chunk_inwardness_score, na.rm = TRUE),
            n = sum(!is.na(chunk_inwardness_score)), .groups = "drop") %>%
  filter(!is.na(nameonly), is.finite(text))

# ── Figures: one orange ramp for inwardness, blue for the comparison series ───
PAL_LOW <- "#f3cfc0"; PAL_HIGH <- "#9c3a1c"; PAL_MAIN <- "#cf5c3c"; PAL_OUT <- "#2d6a80"; PAL_GREY <- "#c9c9c9"

theme_paper <- function(base_size = 13, legend_position = "bottom") {
  theme_minimal(base_size = base_size) %+replace%
    theme(plot.title       = element_text(size = rel(1.23), face = "bold", hjust = 0),
          plot.subtitle    = element_text(size = rel(0.85), color = "grey35"),
          plot.caption     = element_text(size = rel(0.7), color = "grey45", hjust = 0),
          axis.title       = element_text(size = rel(1.08)),
          axis.text        = element_text(size = rel(0.85)),
          strip.text       = element_text(size = rel(0.9), face = "bold"),
          panel.grid.minor = element_blank(),
          panel.grid.major = element_line(color = "grey90", linewidth = 0.35),
          legend.position  = legend_position,
          legend.title     = element_text(size = rel(0.85)),
          legend.text      = element_text(size = rel(0.8)),
          legend.key       = element_blank(),
          complete         = TRUE)
}
