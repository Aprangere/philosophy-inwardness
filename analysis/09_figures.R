# 09_figures.R: the figures of the name-only study (paper Figures 6, 7 and 8; two figures of the Supplement).
# Figures 7 and 8 are written here panel by panel and assembled by 10_figures.py.
#
# Reads:   results/derived/, results/tables/ (02_models.R, 04_texts.R), data/database/schools.csv,
#          data/names/sources_of_self_tag.csv
# Writes:  results/figures/{fig6, fig7a, fig7b, fig7c, fig8a, fig8b, figS_text_trend, figS_commentaries}.png
source("analysis/common.R")
suppressPackageStartupMessages({library(ggrepel); library(patchwork)})
save_figure <- function(name, plot, width, height, dpi = 300) ggsave(file.path(FIGURES, paste0(name, ".png")), plot, width = width, height = height, dpi = dpi, bg = "white")
read_table <- function(name) read_csv(file.path(TABLES, paste0(name, ".csv")), show_col_types = FALSE)

thinkers <- read_sample() %>% distinct() %>%
  filter(Score_Knowledge >= 4, !is.na(impact_year), !is.na(inwardness_score), !is.na(ambiguity_score))

# ── Figure 6: (a) all thinkers, (b) permutation test, (c) occupation effects ──
landmarks <- c("Laozi", "Plato", "Augustine of Hippo", "Thomas Aquinas", "Ibn Khaldun", "René Descartes", "Immanuel Kant",
               "Georg Wilhelm Friedrich Hegel", "Friedrich Nietzsche", "Edmund Husserl", "Jean-Paul Sartre", "John Rawls")
named <- filter(thinkers, name_en %in% landmarks)
scatter <- ggplot(thinkers, aes(impact_year, inwardness_score)) +
  geom_point(aes(fill = inwardness_score), shape = 21, size = 1.8, color = "white", stroke = 0.25, alpha = 0.82,
             position = position_jitter(height = 0.15, width = 0, seed = 42)) +
  geom_smooth(method = "loess", formula = y ~ x, span = 0.35, se = TRUE, color = PAL_HIGH, fill = PAL_HIGH, linewidth = 1.4, alpha = 0.12) +
  geom_point(data = named, shape = 21, size = 4.2, fill = "white", color = "black", stroke = 0.9) +
  geom_label_repel(data = named, aes(label = name_en), size = 4.1, color = "black", fontface = "bold", fill = alpha("white", 0.88),
                   label.size = 0.2, label.r = unit(0.1, "lines"), box.padding = 0.5, point.padding = 0.4, min.segment.length = 0,
                   max.overlaps = Inf, segment.color = "grey40", segment.linewidth = 0.3, seed = 42) +
  scale_fill_gradient(low = PAL_LOW, high = PAL_HIGH, limits = c(1, 7), breaks = c(1, 4, 7), guide = "none") +
  scale_x_continuous(limits = c(-620, 2050), breaks = seq(-600, 2000, by = 200)) +
  scale_y_continuous(limits = c(1, 7), breaks = 1:7) +
  labs(x = "Impact Year", y = "Inwardness Score (1–7)") +
  theme_paper(base_size = 17) + theme(axis.text.x = element_text(angle = 45, hjust = 1))

permutations <- read_table("permutations")
observed <- permutations$observed[1]
histogram <- ggplot(permutations, aes(beta)) +
  geom_histogram(bins = 40, fill = PAL_OUT, alpha = 0.55, colour = "white") +
  geom_vline(xintercept = observed, colour = PAL_MAIN, linewidth = 1.6) +
  annotate("text", x = observed, y = Inf, label = sprintf("observed\nb = %.3f", observed), colour = PAL_MAIN, hjust = 1.08, vjust = 1.4, size = 5.6) +
  scale_x_continuous(limits = c(-0.05, 0.22)) +
  labs(x = "Year coefficient, scores shuffled across thinkers (1,000 permutations)", y = "Permutations") +
  theme_paper(base_size = 17)

occupations <- read_table("occupation_effects") %>%
  mutate(label = str_replace_all(term, " And ", " and "),
         label = paste0(str_to_upper(str_sub(label, 1, 1)), str_to_lower(str_sub(label, 2))),
         status = case_when(pval < .05 & estimate > 0 ~ "higher", pval < .05 ~ "lower", TRUE ~ "n.s."),
         label = fct_reorder(label, estimate))
effects <- ggplot(occupations, aes(estimate, label, colour = status)) +
  geom_vline(xintercept = 0, colour = "black", linewidth = 0.5) +
  geom_errorbar(aes(xmin = ci_lo, xmax = ci_hi), orientation = "y", width = 0, linewidth = 1.6) +
  geom_point(size = 3.6) +
  geom_text(aes(x = max(ci_hi) + 0.1, label = sprintf("%+.2f", estimate)), hjust = 0, size = 5, show.legend = FALSE) +
  scale_colour_manual(values = c(higher = PAL_MAIN, lower = PAL_OUT, "n.s." = "#b5b3ae"), guide = "none") +
  scale_x_continuous(expand = expansion(mult = c(0.03, 0.18))) +
  labs(x = "Difference in score, net of year and region (95% CI)", y = NULL) +
  theme_paper(base_size = 17)

save_figure("fig6", wrap_plots(A = scatter, B = histogram, C = effects, design = "AA\nBC", heights = c(1.15, 0.85)) +
              plot_annotation(tag_levels = "a") & theme(plot.tag = element_text(size = 28, face = "bold")), 16, 12)

# ── Figure 7a: name-only score against the mean of the author's passages ──────
passages <- read_passages()
agreement <- author_means(passages) %>% filter(n >= MIN_PASSAGES)
r <- cor.test(agreement$nameonly, agreement$text, method = "spearman", exact = FALSE)
set.seed(1)
save_figure("fig7a", ggplot(agreement, aes(nameonly, text)) +
  geom_jitter(width = 0.12, height = 0, colour = PAL_MAIN, alpha = 0.45, size = 1.8) +
  geom_smooth(method = "lm", colour = PAL_OUT, fill = PAL_OUT, alpha = 0.15, linewidth = 0.9) +
  annotate("text", x = 7, y = min(agreement$text), hjust = 1, vjust = 0, size = 5.6,
           label = sprintf("Spearman ρ = %.2f, n = %d authors", r$estimate, nrow(agreement))) +
  scale_x_continuous(breaks = 1:7) + labs(x = "Name-only score (zero-shot, 1-7)", y = "Mean passage score (no name)") +
  theme_minimal(base_size = 17) + theme(axis.text = element_text(size = 16)), 7, 5)

# ── Figure 7b: agreement between the three models ─────────────────────────────
cross <- read.csv(file.path(DERIVED, "cross_model.csv"))
models <- c("GPT-4o", "Claude Haiku 4.5", "Mistral Large")
columns <- c("inwardness_score", "haiku_inwardness_score", "mistral_inwardness_score")
correlations <- outer(columns, columns, Vectorize(function(a, b) cor(cross[[a]], cross[[b]], use = "pairwise.complete.obs")))
dimnames(correlations) <- list(models, models)
tiles <- as.data.frame(as.table(correlations)) %>% rename(row = Var1, col = Var2, r = Freq) %>%
  mutate(row = factor(row, levels = rev(models)), col = factor(col, levels = models))
save_figure("fig7b", ggplot(tiles, aes(col, row, fill = r)) +
  geom_tile(color = "#fcfcfb", linewidth = 2) +
  geom_text(aes(label = sprintf("%.2f", r), color = r > 0.85), fontface = "bold", size = 7.5) +
  scale_fill_gradient2(low = "#2166ac", mid = "#f7f7f7", high = "#b2182b", midpoint = 0, limits = c(-1, 1), name = "Pearson r") +
  scale_color_manual(values = c("TRUE" = "white", "FALSE" = "#0b0b0b"), guide = "none") +
  scale_x_discrete(labels = function(x) sub(" ", "\n", x)) + coord_fixed() + labs(x = NULL, y = NULL) +
  theme_minimal(base_size = 17) + theme(panel.grid = element_blank(), axis.text = element_text(color = "#0b0b0b", size = 16)), 7.5, 5.5)

# ── Figure 7c: thinkers discussed in Sources of the Self ──────────────────────
tags <- read_csv("data/names/sources_of_self_tag.csv", show_col_types = FALSE)
groups <- c("Not discussed" = "solid", "Discussed in Sources of the Self" = "22")
tagged <- read_sample() %>% filter(impact_year >= 1000, !is.na(macro_region), !is.na(inwardness_score)) %>%
  left_join(tags, by = "name_en") %>%
  mutate(group = factor(replace_na(in_sources_of_self, 0), levels = c(0, 1), labels = names(groups)))
set.seed(1)
save_figure("fig7c", ggplot(tagged, aes(impact_year, inwardness_score)) +
  geom_jitter(aes(color = inwardness_score), alpha = 0.35, size = 1.4, stroke = 0, width = 0, height = 0.18) +
  geom_smooth(aes(linetype = group), method = "loess", formula = y ~ x, span = 0.75, se = TRUE, linewidth = 1.2,
              color = PAL_HIGH, fill = PAL_LOW, alpha = 0.5) +
  scale_color_gradient(low = PAL_LOW, high = PAL_HIGH, guide = "none") +
  scale_linetype_manual(values = groups, name = "Group", guide = guide_legend(
    override.aes = list(color = PAL_HIGH, linewidth = 1.4), nrow = 2, byrow = TRUE,
    keywidth = unit(3, "lines"), keyheight = unit(1.4, "lines"))) +
  scale_x_continuous(expand = expansion(mult = c(0.02, 0.03))) + scale_y_continuous(limits = c(1, 7), breaks = 1:7) +
  labs(x = "Impact year", y = "Inwardness (1–7)") +
  theme_paper(base_size = 17) +
  theme(plot.margin = margin(8, 8, 8, 8), axis.text = element_text(size = 16),
        legend.title = element_text(size = rel(0.95), face = "bold"), legend.text = element_text(size = rel(1.15)),
        legend.spacing.y = unit(0.3, "lines"), legend.background = element_rect(fill = "white", color = "grey75", linewidth = 0.4),
        legend.margin = margin(6, 12, 6, 12)), 10.5, 6)

# ── Figure 8a: inwardness by philosophical school ─────────────────────────────
SCHOOLS <- c(analytic = "Analytic", continental = "Continental", jena_circle = "Jena / German Idealism",
             french_theory = "French Theory", frankfurt_school = "Frankfurt School", pragmatism = "Pragmatism",
             utilitarianism = "Utilitarianism", vienna_circle = "Vienna Circle", scholasticism = "Scholasticism",
             platonism = "Platonism", aristotelianism = "Aristotelianism", stoicism = "Stoicism", confucianism = "Confucianism",
             buddhism = "Buddhism", vedanta = "Vedanta / Hindu Philosophy", sufism = "Sufism / Islamic Philosophy")
schools <- read_csv("data/database/schools.csv", na = "NA", show_col_types = FALSE)
by_school <- thinkers %>% dplyr::select(wikidata_id, inwardness_score) %>%
  inner_join(schools %>% pivot_longer(any_of(names(SCHOOLS)), names_to = "school", values_to = "member") %>%
               filter(member == 1L) %>% dplyr::select(wikidata_id, school), by = "wikidata_id") %>%
  group_by(school) %>%
  summarise(mean = mean(inwardness_score), se = sd(inwardness_score) / sqrt(n()), n = n(), .groups = "drop") %>%
  mutate(label = fct_reorder(paste0(recode(school, !!!SCHOOLS), " (n = ", n, ")"), mean))
save_figure("fig8a", ggplot(by_school, aes(mean, label, fill = mean)) +
  geom_errorbar(aes(xmin = mean - 1.96 * se, xmax = mean + 1.96 * se), orientation = "y", width = 0.3, color = "grey55", linewidth = 0.7) +
  geom_point(size = 5, shape = 21, color = "grey25", stroke = 0.4) +
  scale_fill_gradient(low = PAL_LOW, high = PAL_HIGH, limits = c(2, 6), oob = scales::squish, guide = "none") +
  scale_x_continuous(limits = c(1, 7), breaks = 1:7) + labs(x = "Inwardness Score (1–7)", y = NULL) +
  theme_paper(base_size = 13) +
  theme(axis.text.y = element_text(size = 10), axis.text.x = element_text(size = 10), panel.grid.major.y = element_blank(),
        panel.grid.major.x = element_line(color = "grey90")), 11, 7)

# ── Figure 8b: twentieth century, analytic against continental ────────────────
TRADITIONS <- c(Analytic = PAL_OUT, Continental = PAL_MAIN, Both = "#4a4a4a", Other = PAL_GREY)
century20 <- thinkers %>% filter(impact_year >= 1900, impact_year <= 2000) %>%
  left_join(schools %>% dplyr::select(wikidata_id, analytic, continental), by = "wikidata_id") %>%
  mutate(tradition = factor(case_when(analytic == 1L & continental == 1L ~ "Both", analytic == 1L ~ "Analytic",
                                      continental == 1L ~ "Continental", TRUE ~ "Other"), levels = names(TRADITIONS)))
landmarks20 <- c("Edmund Husserl", "Martin Heidegger", "Jean-Paul Sartre", "Simone de Beauvoir", "Albert Camus",
                 "Maurice Merleau-Ponty", "Hannah Arendt", "Emmanuel Levinas", "Paul Ricoeur", "Michel Foucault", "Jacques Derrida",
                 "Jürgen Habermas", "Bertrand Russell", "Ludwig Wittgenstein", "Rudolf Carnap", "Karl Popper",
                 "Willard Van Orman Quine", "John Rawls", "Thomas Nagel", "Alvin Plantinga", "Jerry Fodor", "Saul Kripke",
                 "Hilary Putnam", "Derek Parfit")
named20 <- filter(century20, name_en %in% landmarks20)
jitter <- position_jitter(height = 0.35, width = 0, seed = 42)
save_figure("fig8b", ggplot(century20, aes(impact_year, inwardness_score, color = tradition)) +
  geom_point(data = filter(century20, tradition == "Other"), position = jitter, alpha = 0.25, size = 1.3) +
  geom_point(data = filter(century20, tradition != "Other") %>% arrange(tradition == "Both"), position = jitter, alpha = 0.75, size = 1.9) +
  geom_smooth(data = filter(century20, tradition %in% c("Analytic", "Continental")), aes(fill = tradition, group = tradition),
              method = "loess", formula = y ~ x, span = 0.55, se = TRUE, linewidth = 1.5, alpha = 0.12, show.legend = FALSE) +
  geom_point(data = named20, size = 3, show.legend = FALSE) +
  geom_label_repel(data = named20, aes(label = name_en), color = "black", size = 2.5, fill = alpha("white", 0.85), label.size = 0,
                   label.padding = unit(0.15, "lines"), box.padding = 0.4, point.padding = 0.3, min.segment.length = 0,
                   max.overlaps = Inf, seed = 42, show.legend = FALSE) +
  scale_color_manual(values = TRADITIONS, name = NULL, guide = guide_legend(override.aes = list(size = 3, alpha = 1, shape = 19))) +
  scale_fill_manual(values = TRADITIONS, guide = "none") +
  scale_x_continuous(limits = c(1900, 2000), breaks = seq(1900, 2000, by = 10)) + scale_y_continuous(limits = c(1, 7), breaks = 1:7) +
  labs(x = "Impact Year", y = "Inwardness Score (1–7)") +
  theme_paper(base_size = 13) + theme(axis.text.x = element_text(angle = 45, hjust = 1)), 14, 8)

# ── Supplement: both measures through time on the same authors ───────────────
z <- function(x) (x - mean(x)) / sd(x)
post <- filter(agreement, impact_year > 1000)
measures <- c("Name-only (zero-shot)", "Full text (mean of passages, no name)")
long <- post %>% mutate(!!measures[1] := z(nameonly), !!measures[2] := z(text)) %>%
  pivot_longer(all_of(measures), names_to = "measure", values_to = "score_z")
set.seed(1)
save_figure("figS_text_trend", ggplot(long, aes(impact_year, score_z, colour = measure, fill = measure)) +
  geom_point(alpha = 0.35, size = 1.4) + geom_smooth(method = "loess", formula = y ~ x, span = 0.9, se = TRUE, alpha = 0.15, linewidth = 1) +
  scale_colour_manual(values = setNames(c(PAL_MAIN, PAL_OUT), measures)) + scale_fill_manual(values = setNames(c(PAL_MAIN, PAL_OUT), measures)) +
  labs(x = "Impact year", y = "Inwardness (standardised)", colour = NULL, fill = NULL) +
  theme_minimal(base_size = 12) + theme(legend.position = "bottom"), 8, 5)

# ── Supplement: primary texts and commentaries ───────────────────────────────
commentaries <- read_table("commentary_books") %>% mutate(commentary = TRUE)
split <- passages %>% left_join(commentaries, by = c("name_en", "book_name")) %>% mutate(commentary = coalesce(commentary, FALSE))
panel <- function(keep, title, colour) {
  a <- split %>% filter(commentary == keep) %>% group_by(name_en) %>%
    summarise(n = n(), text = mean(chunk_inwardness_score, na.rm = TRUE), nameonly = first(na.omit(inwardness_score_nameonly)), .groups = "drop") %>%
    filter(n >= MIN_PASSAGES, !is.na(text), !is.na(nameonly))
  r <- cor.test(a$text, a$nameonly, method = "spearman", exact = FALSE)
  ggplot(a, aes(nameonly, text)) +
    geom_jitter(width = 0.12, height = 0.12, alpha = 0.55, size = 2, colour = colour) +
    geom_smooth(method = "lm", formula = y ~ x, se = TRUE, colour = "#333333", linewidth = 0.7) +
    annotate("text", x = 1.3, y = 6.8, label = sprintf("rho == %.2f", r$estimate), parse = TRUE, hjust = 0, size = 4.5) +
    annotate("text", x = 1.3, y = 6.3, label = sprintf("n = %d authors", nrow(a)), hjust = 0, size = 3.5, colour = "grey40") +
    scale_x_continuous(breaks = 1:7, limits = c(0.5, 7.5)) + scale_y_continuous(breaks = 1:7, limits = c(0.5, 7.5)) +
    labs(title = title, x = "Name-only score", y = "Mean passage score") + theme_bw(base_size = 12) + coord_fixed()
}
set.seed(1)
save_figure("figS_commentaries", panel(FALSE, "Primary texts", PAL_MAIN) | panel(TRUE, "Commentaries", PAL_OUT), 10, 5, dpi = 150)
