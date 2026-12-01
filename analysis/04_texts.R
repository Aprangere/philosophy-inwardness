# 04_texts.R: name-only scores against the authors' texts (paper Section 3.2; Supplement S7.5, S7.6).
#   Agreement, trend of both measures on the same authors, paired bootstrap of the difference between their slopes, and primary
#   texts against commentaries.
#
# Reads:   results/derived/passages.csv
# Writes:  results/tables/{trend_slopes, slope_difference, commentary_books, commentary_agreement}.csv
source("analysis/common.R")
save_table <- function(x, name) write_csv(x, file.path(TABLES, paste0(name, ".csv")))
passages <- read_passages()

# ── Trend after 1000 CE, authors with at least 50 scored passages ─────────────
post <- author_means(passages) %>% filter(n >= MIN_PASSAGES, impact_year > 1000) %>% mutate(century = impact_year / 100)
z <- function(x) (x - mean(x)) / sd(x)
slope <- function(formula, label) {
  m <- summary(lm(formula, post))$coefficients["century", ]
  data.frame(model = label, b = m[1], se = m[2], p = m[4], n = nrow(post), row.names = NULL)
}
save_table(bind_rows(
  slope(nameonly ~ century, "name-only (score points)"), slope(text ~ century, "passage mean (score points)"),
  slope(z(nameonly) ~ century, "name-only (SD units)"), slope(z(text) ~ century, "passage mean (SD units)"),
  slope(I(nameonly - text) ~ century, "difference name - passages"),
  slope(nameonly ~ century + macro_region, "name-only + region fixed effects"),
  slope(text ~ century + macro_region, "passage mean + region fixed effects")), "trend_slopes")

# paired bootstrap over authors: slope of the text measure minus slope of the name-only measure
set.seed(20261001)
b1 <- function(y, x) unname(coef(lm(y ~ x))[2])
difference <- function(a, standardise) {
  y <- if (standardise) list(scale(a$nameonly)[, 1], scale(a$text)[, 1]) else list(a$nameonly, a$text)
  sn <- b1(y[[1]], a$century); st <- b1(y[[2]], a$century)
  c(nameonly = sn, text = st, diff = st - sn)
}
B <- 5000
save_table(bind_rows(lapply(c(FALSE, TRUE), function(standardise) {
  estimate <- difference(post, standardise)
  boot <- replicate(B, difference(post[sample(nrow(post), replace = TRUE), ], standardise))
  ci <- quantile(boot["diff", ], c(.025, .975))
  p <- 2 * min(mean(boot["diff", ] <= 0), mean(boot["diff", ] >= 0))
  data.frame(scale = if (standardise) "SD units" else "score points", n_authors = nrow(post), slope_nameonly = estimate[["nameonly"]],
             slope_text = estimate[["text"]], diff_text_minus_nameonly = estimate[["diff"]], ci_low = ci[[1]], ci_high = ci[[2]],
             p_boot = max(p, 1 / B))
})), "slope_difference")

# ── Primary texts against commentaries (titles) ───────────────────────────────
meta_titles <- regex(paste(
  "history of", "lives of", "introduction to", "lectures on the history", "biographical", "commentary on",
  "and positivism",                              # Auguste Comte and Positivism (Mill)
  "ancient educational ideals",                  # Aristotle and Ancient Educational Ideals (Davidson)
  "early greek philosophy",                      # Burnet
  "egotism in german philosophy",                # Santayana
  "historical materialism",                      # Croce on Marx
  "nietzsche and other",                         # Paul Carus
  "^friedrich nietzsche$",                       # Brandes
  "jacob behmen: an appreciation",
  "english conferences of ernest renan",
  "mystics of the renaissance",                  # Steiner
  "anton tchekhov",                              # Shestov, literary essays
  "character and opinion in the united states",  # Santayana
  "appreciations and criticisms",                # Chesterton on Dickens
  "the life of jesus critically examined",       # Strauss
  "life of st. malachy",                         # Bernard of Clairvaux
  sep = "|"), ignore_case = TRUE)
passages <- passages %>%
  mutate(commentary = str_detect(book_name, meta_titles) &
           !str_detect(book_name, regex("early greek philosophy & other essays", ignore_case = TRUE)))   # Nietzsche's own lectures
books <- passages %>% filter(commentary) %>% distinct(name_en, book_name) %>% arrange(name_en)
save_table(books, "commentary_books")

by_author <- function(p) p %>% group_by(name_en) %>%
  summarise(n = n(), text = mean(chunk_inwardness_score, na.rm = TRUE), nameonly = first(na.omit(inwardness_score_nameonly)),
            .groups = "drop") %>%
  filter(n >= MIN_PASSAGES)
primary <- by_author(filter(passages, !commentary)); comment <- by_author(filter(passages, commentary))
both <- intersect(primary$name_en, comment$name_en)
agreement <- function(a, group) {
  a <- a %>% filter(!is.na(text), !is.na(nameonly))
  r <- cor.test(a$text, a$nameonly, method = "spearman", exact = FALSE)
  tibble(group, rho = unname(r$estimate), p = r$p.value, authors = nrow(a))
}
save_table(bind_rows(
  agreement(primary, "primary texts"), agreement(comment, "commentaries"),
  agreement(filter(primary, name_en %in% both), "primary texts, authors with both"),
  agreement(filter(comment, name_en %in% both), "commentaries, authors with both")) %>%
  mutate(commentary_books = nrow(books), commentary_authors = n_distinct(books$name_en),
         commentary_share_of_passages = mean(passages$commentary)), "commentary_agreement")
