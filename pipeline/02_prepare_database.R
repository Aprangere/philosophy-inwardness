# 02_prepare_database.R: occupation categories and invented names, before the familiarity scores.
#   Rscript pipeline/02_prepare_database.R occupations   1. list of the distinct occupations
#   py pipeline/03_annotate_names.py occupations-submit  2. GPT-4o assigns each occupation to categories (then occupations-retrieve)
#   Rscript pipeline/02_prepare_database.R database      3. one column per category, GDP, invented names
# Run from the repository root.
library(dplyr)
library(readr)
library(readxl)
library(tidyr)
library(writexl)

step <- commandArgs(trailingOnly = TRUE)[1]
dir.create("rebuild/database", recursive = TRUE, showWarnings = FALSE)
individuals <- read_csv("data/database/cultura_query.csv", show_col_types = FALSE)

# ------------------------------------------------------------------ 1. distinct occupations (semicolon-separated in the query)
if (identical(step, "occupations")) {
  occupations <- individuals |>
    filter(!is.na(occupations), occupations != "") |>
    separate_rows(occupations, sep = ";\\s*") |>
    mutate(occupation = trimws(occupations)) |>
    filter(occupation != "") |>
    distinct(occupation) |>
    arrange(occupation)
  write_xlsx(occupations, "rebuild/database/occupations.xlsx")
  cat("Distinct occupations:", nrow(occupations), "\n")
}

# ------------------------------------------------------------------ 3. category columns, GDP and invented names
if (identical(step, "database")) {
  categories <- read_excel("rebuild/database/occupation_categories.xlsx") |>
    mutate(occupation = tolower(trimws(occupation)), CATEGORY = tolower(trimws(CATEGORY)))
  categories <- categories[-25, ]                      # the row "writer", whose categories apply to nearly everyone
  categories <- separate_rows(categories, CATEGORY, sep = ",\\s*")

  individuals <- mutate(individuals, occupations = tolower(trimws(occupations)))
  dummies <- individuals |>
    separate_rows(occupations, sep = ";\\s*") |>
    mutate(occupations = trimws(occupations)) |>
    left_join(categories, by = c("occupations" = "occupation")) |>
    mutate(value = 1) |>
    pivot_wider(names_from = CATEGORY, values_from = value, values_fill = 0, values_fn = ~max(.x, na.rm = TRUE)) |>
    group_by(wikidata_id) |>
    summarise(across(where(is.numeric), \(x) max(x, na.rm = TRUE)), .groups = "drop")
  database <- individuals |>
    left_join(select(dummies, -impact_year), by = "wikidata_id") |>
    mutate(science = as.numeric(if_any(c(`logic and mathematics`, `physical sciences`, `life sciences and medicine`,
                                         `social sciences`), ~ .x == 1)),
           art = as.numeric(if_any(c(`visual arts`, music, `literature and poetry`), ~ .x == 1)),
           decade = floor(impact_year / 10) * 10)
  # GDP per capita by region and decade (from the Maddison project data; this file is not distributed)
  database <- left_join(database, read_csv("gdp_weighted_pop_decade.csv", show_col_types = FALSE), by = c("region", "decade"))

  # 60 invented names (59 distinct), to check that the familiarity prompt rejects unknown people
  set.seed(123)
  first_names <- c(
    "Anna","Lucas","Marie","Julien","Clara","Thomas","Elena","Victor","Sofia","Daniel",
    "Laura","Hugo","Nina","Paul","Emma","Leo","Alice","Arthur","Eva","Noah",
    "Yuki","Hiroshi","Mei","Li","Chen","Hana","Min","Jin","Sora","Wei",
    "Aarav","Priya","Rohan","Ananya","Arjun","Neha","Vikram","Isha",
    "Omar","Layla","Amir","Yasmin","Karim","Leila","Hassan","Nadia")
  last_names <- c(
    "Moreau","Dubois","Lefevre","Garcia","Rossi","Weber","Meyer","Schmidt","Kovacs","Novak",
    "Popescu","Silva","Costa","Fischer","Bernard","Petit","Fontaine","Lambert","Andre","Leroy",
    "Tanaka","Sato","Suzuki","Watanabe","Zhang","Wang","Li","Chen","Liu","Kim","Park","Lee",
    "Sharma","Patel","Singh","Khan","Gupta","Das","Reddy","Mehta",
    "Haddad","Nasser","Farah","Hassan","Ali","Khalil","Rahman","Hamdan")
  invented <- data.frame(name_en = paste(sample(first_names, 60, replace = TRUE), sample(last_names, 60, replace = TRUE)),
                         random = "yes")

  # keep the invented names and the individuals with both an impact year and a region
  bind_rows(database, invented) |>
    filter(!is.na(random) | (!is.na(impact_year) & !is.na(region))) |>
    write.csv("rebuild/database/database_with_invented_names.csv")
  cat("Saved rebuild/database/database_with_invented_names.csv\n")
}
