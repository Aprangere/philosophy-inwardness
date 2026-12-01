# 03_dating.R: when did the turn happen? (paper Table 3; Supplement S6.5)
# Piecewise-linear regressions with one breakpoint, fixed at each date proposed in the literature or estimated freely, against a
# straight line and smooth trends. All scored thinkers with a macro-region (all periods), region fixed effects and occupation
# dummies. A Davies test checks that there is a breakpoint to date; a refit weighted by the inverse density of each 25-year bin
# checks that the free date does not just follow where the thinkers are.
#
# Reads:   results/derived/clean_sample.xlsx
# Writes:  results/tables/dating.csv (Table 3), breakpoint.csv
source("analysis/common.R")
suppressPackageStartupMessages({library(segmented); library(splines)})
set.seed(1)

d <- read_sample() %>% filter(!is.na(macro_region), !is.na(inwardness_score)) %>%
  mutate(yc = (impact_year - 1500) / 100)                       # centuries from 1500, for the polynomial trends
occ <- occupation_terms(d)
f <- function(trend) as.formula(paste("inwardness_score ~", trend, "+ macro_region +", occ))

straight <- lm(f("impact_year"), d)
davies <- davies.test(straight, ~impact_year)
free <- segmented(straight, seg.Z = ~impact_year, psi = list(impact_year = 1700))
fixed <- function(year) lm(f("impact_year + post"), mutate(d, post = pmax(0, impact_year - year)))

accounts <- tribble(
  ~account, ~year,
  "Harper (second-century free will)", 200,
  "Cary (Augustine invents the inner self)", 400,
  "Siedentop / Berman (canon law)", 1150,
  "Sombart (mercantile diffusion)", 1204,
  "Weber (post-Reformation)", 1550,
  "Heidegger / Husserl (Cartesian turn)", 1641,
  "Hazard (crisis of European consciousness)", 1700,
  "Wahrman (rupture of the 1780s)", 1785,
  "Wulf (Jena Romantic circle)", 1798,
  "Trilling (sincerity to authenticity)", 1800)
trends <- list("Quadratic trend" = lm(f("yc + I(yc^2)"), d), "Cubic trend" = lm(f("yc + I(yc^2) + I(yc^3)"), d),
               "Natural spline (smooth, 3 df)" = lm(f("ns(impact_year, 3)"), d),
               "Natural spline (smooth, 5 df)" = lm(f("ns(impact_year, 5)"), d))
table3 <- bind_rows(
  accounts %>% mutate(AIC = map_dbl(year, ~ AIC(fixed(.x)))),
  tibble(account = "Free breakpoint", year = round(free$psi[1, "Est."]), AIC = AIC(free)),
  tibble(account = names(trends), AIC = map_dbl(trends, AIC)),
  tibble(account = "No breakpoint (straight line)", AIC = AIC(straight))) %>%
  mutate(delta_AIC_spline = AIC - AIC(trends[["Natural spline (smooth, 3 df)"]])) %>% arrange(AIC)
write_csv(table3, file.path(TABLES, "dating.csv"))

# inverse-density weights: every 25-year bin counts equally
w <- d %>% add_count(year_bin = floor(impact_year / 25) * 25, name = "bin_n") %>% mutate(weight = 1 / bin_n)
weighted <- segmented(lm(f("impact_year"), w, weights = weight), seg.Z = ~impact_year, psi = list(impact_year = 1700))
breakpoint <- function(m, label) { ci <- confint(m); tibble(fit = label, year = m$psi[1, "Est."], se = m$psi[1, "St.Err"], ci_low = ci[1, 2], ci_high = ci[1, 3]) }
out <- bind_rows(breakpoint(free, "free breakpoint"), breakpoint(weighted, "free breakpoint, inverse-density weights")) %>%
  mutate(n = nrow(d), davies_p = davies$p.value)
write_csv(out, file.path(TABLES, "breakpoint.csv"))
print(as.data.frame(table3)); print(as.data.frame(out))
