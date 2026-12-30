# Complete-record regression and random-effects meta-analysis replication in R
#
# Reproduces the complete-record linear mixed models and OLS check (Table 2),
# sequential country-stratified Cox proportional-hazards models and Schoenfeld
# proportional-hazards tests (Table 3), cohort-level Efron Cox models and
# macro-region adjusted linear models with DerSimonian-Laird random-effects
# pooling and modified Hartung-Knapp intervals.
#
# Required packages: stats, survival, lme4 (lmerTest optional for Satterthwaite df)
# Input files (generated locally by src/build_33country_dyadic_panel.py):
#   data_clean/dyadic_matched_baseline_t0_survival_33countries.csv
#   data_clean/dyadic_matched_piecewise_panel_33countries.csv

suppressPackageStartupMessages({
  library(survival)
  library(lme4)
})
if (requireNamespace("lmerTest", quietly = TRUE)) {
  suppressPackageStartupMessages(library(lmerTest))
}
dl_hartung_knapp <- function(est, se, log_scale = FALSE) {
  k <- length(est)
  w <- 1 / (se^2)
  fe <- sum(w * est) / sum(w)
  q_stat <- sum(w * (est - fe)^2)
  df <- k - 1
  tau2 <- max(0, (q_stat - df) / (sum(w) - sum(w^2) / sum(w)))
  w_re <- 1 / (se^2 + tau2)
  pooled <- sum(w_re * est) / sum(w_re)
  se_dl <- sqrt(1 / sum(w_re))
  q_re <- sum(w_re * (est - pooled)^2)
  hk_scale <- max(1, sqrt(q_re / df))
  se_hk <- se_dl * hk_scale
  t_crit <- qt(0.975, df = df)
  lo <- pooled - t_crit * se_hk
  hi <- pooled + t_crit * se_hk
  p_val <- 2 * pt(-abs(pooled / se_hk), df = df)
  i2 <- if (q_stat > 0) max(0, 100 * (q_stat - df) / q_stat) else 0
  q_p <- pchisq(q_stat, df = df, lower.tail = FALSE)
  if (log_scale) {
    list(estimate = exp(pooled), ci_low = exp(lo), ci_high = exp(hi),
         p_value = p_val, Q = q_stat, Q_df = df, Q_p = q_p, tau2 = tau2, I2 = i2,
         weights_pct = 100 * w_re / sum(w_re))
  } else {
    list(estimate = pooled, ci_low = lo, ci_high = hi,
         p_value = p_val, Q = q_stat, Q_df = df, Q_p = q_p, tau2 = tau2, I2 = i2,
         weights_pct = 100 * w_re / sum(w_re))
  }
}

options(scipen = 999)

prepare_baseline <- function(path_base, path_panel) {
  b <- read.csv(path_base, stringsAsFactors = FALSE)
  p <- read.csv(path_panel, stringsAsFactors = FALSE)
  t0 <- p[p$rel_wave == 0, c("person_uid", "ic4_z", "psych_cont_z", "vig_active")]
  names(t0) <- c("person_uid", "ic4_t0_panel", "psych_t0_panel", "vig_t0_panel")
  b <- merge(b, t0, by = "person_uid", all.x = TRUE, sort = FALSE)
  b$delta_ic4_z <- b$ic4_t0_panel - b$ic4_z_tm1
  b$educ_cat_cln <- factor(ifelse(is.na(b$educ_cat), 1L, as.integer(b$educ_cat)), levels = c(1, 2, 3))
  b$wealth_tertile_tm1_cln <- factor(ifelse(is.na(b$wealth_tertile_tm1), 2L, as.integer(b$wealth_tertile_tm1)), levels = c(1, 2, 3))
  b$rural_tm1_cln <- factor(ifelse(is.na(b$rural_tm1), 0L, as.integer(b$rural_tm1)), levels = c(0, 1))
  b$soc_active_tm1_cln <- factor(ifelse(is.na(b$soc_active_tm1), 0L, as.integer(b$soc_active_tm1)), levels = c(0, 1))
  b$vig_active_tm1_cln <- factor(ifelse(is.na(b$vig_active_tm1), 0L, as.integer(b$vig_active_tm1)), levels = c(0, 1))
  b$vig_active_t0_cln <- factor(ifelse(is.na(b$vig_t0_panel), 0L, as.integer(b$vig_t0_panel)), levels = c(0, 1))
  b$chronic_count_tm1_cln <- ifelse(is.na(b$chronic_count_tm1), 1, b$chronic_count_tm1)
  b$female_f <- factor(as.integer(b$female), levels = c(0, 1))
  b$exposed_f <- factor(as.integer(b$exposed_shock), levels = c(0, 1))
  b$region_macro <- ifelse(b$country_iso == "MEX", "Latin America", b$region)
  b
}

prepare_panel <- function(path_panel) {
  p <- read.csv(path_panel, stringsAsFactors = FALSE)
  p$educ_cat_cln <- factor(ifelse(is.na(p$educ_cat), 1L, as.integer(p$educ_cat)), levels = c(1, 2, 3))
  p$wealth_tertile_tm1_cln <- factor(ifelse(is.na(p$wealth_tertile_tm1), 2L, as.integer(p$wealth_tertile_tm1)), levels = c(1, 2, 3))
  p$rural_tm1_cln <- factor(ifelse(is.na(p$rural_tm1), 0L, as.integer(p$rural_tm1)), levels = c(0, 1))
  p$soc_active_tm1_cln <- factor(ifelse(is.na(p$soc_active_tm1), 0L, as.integer(p$soc_active_tm1)), levels = c(0, 1))
  p$vig_active_tm1_cln <- factor(ifelse(is.na(p$vig_active_tm1), 0L, as.integer(p$vig_active_tm1)), levels = c(0, 1))
  p$chronic_count_tm1_cln <- ifelse(is.na(p$chronic_count_tm1), 1, p$chronic_count_tm1)
  p$sp_age_tm1_cln <- ifelse(is.na(p$sp_age_tm1), p$age_tm1, p$sp_age_tm1)
  p$age_sq_tm1_c <- ((p$age_tm1 - 65) / 10)^2
  p$female_f <- factor(as.integer(p$female), levels = c(0, 1))
  p$exposed_f <- factor(as.integer(p$exposed_shock), levels = c(0, 1))
  p$post_f <- factor(as.integer(p$post_shock), levels = c(0, 1))
  p$exp_x_post <- factor(as.integer(p$exposed_shock * p$post_shock), levels = c(0, 1))
  p$exp_x_time_pre <- p$exposed_shock * p$time_pre
  p$exp_x_time_post <- p$exposed_shock * p$time_post
  countries <- sort(unique(p$country_iso))
  p$country_iso <- factor(p$country_iso, levels = c("BEL", setdiff(countries, "BEL")))
  p
}

extract_p <- function(cf, row_name) {
  if ("Pr(>|t|)" %in% colnames(cf)) {
    cf[row_name, "Pr(>|t|)"]
  } else {
    2 * pnorm(-abs(cf[row_name, "t value"]))
  }
}

run_all <- function() {
  base_path <- "data_clean/dyadic_matched_baseline_t0_survival_33countries.csv"
  panel_path <- "data_clean/dyadic_matched_piecewise_panel_33countries.csv"
  if (!file.exists(base_path) || !file.exists(panel_path)) {
    stop("Run python src/build_33country_dyadic_panel.py first to build data_clean/*.csv.")
  }
  b <- prepare_baseline(base_path, panel_path)
  p <- prepare_panel(panel_path)

  cat("=== 1. Country-stratified Cox models (Breslow ties, Models 1-3 + Schoenfeld PH tests) ===\n")
  endpoints <- c("cmpm_broad_bin_gt0", "cmpm_broad_bin_ge0", "cmpm_strict_bin_ge0", "cmm3_bin_ge0")
  m_rhs <- list(
    "Model 1" = "exposed_f + age_tm1 + female_f + strata(country_iso)",
    "Model 2" = "exposed_f + age_tm1 + female_f + educ_cat_cln + wealth_tertile_tm1_cln + rural_tm1_cln + strata(country_iso)",
    "Model 3" = paste0("exposed_f + age_tm1 + female_f + educ_cat_cln + wealth_tertile_tm1_cln + ",
                       "rural_tm1_cln + chronic_count_tm1_cln + ic4_z_tm1 + soc_active_tm1_cln + ",
                       "vig_active_tm1_cln + strata(country_iso)")
  )
  for (ep in endpoints) {
    for (mn in names(m_rhs)) {
      fml <- as.formula(paste0("Surv(", ep, "_years, ", ep, "_event) ~ ", m_rhs[[mn]]))
      fit <- coxph(fml, data = b, ties = "breslow")
      s <- summary(fit)
      if (mn == "Model 3") {
        zph <- cox.zph(fit)$table
        cat(sprintf("%-22s %s N=%5d Events=%4d HR=%.6f (%.6f-%.6f) P=%.4g | PH exposure P=%.4f, global P=%.4f\n",
                    ep, mn, fit$n, fit$nevent, s$conf.int[1, 1], s$conf.int[1, 3], s$conf.int[1, 4],
                    s$coefficients[1, 5], zph["exposed_f", "p"], zph["GLOBAL", "p"]))
      }
    }
  }

  cat("\n=== 2. Cohort-specific Cox (Efron ties) + DL/Hartung-Knapp pooling ===\n")
  cohorts <- c("CHARLS", "SHARE", "ELSA", "KLOSA", "MHAS", "HRS")
  c_est <- numeric(length(cohorts))
  c_se <- numeric(length(cohorts))
  for (i in seq_along(cohorts)) {
    sub <- b[b$cohort == cohorts[i] & !is.na(b$cmpm_broad_bin_ge0_event), ]
    fit <- coxph(Surv(cmpm_broad_bin_ge0_years, cmpm_broad_bin_ge0_event) ~
                   exposed_f + age_tm1 + female_f + educ_cat_cln + wealth_tertile_tm1_cln +
                   chronic_count_tm1_cln + ic4_z_tm1, data = sub, ties = "efron")
    c_est[i] <- coef(fit)[1]
    c_se[i] <- sqrt(vcov(fit)[1, 1])
  }
  pooled_cmpm <- dl_hartung_knapp(c_est, c_se, log_scale = TRUE)
  cat(sprintf("Pooled broad CMPM HR = %.4f (95%% HK CI %.4f-%.4f), I2 = %.1f%%, Q P = %.3f\n",
              pooled_cmpm$estimate, pooled_cmpm$ci_low, pooled_cmpm$ci_high, pooled_cmpm$I2, pooled_cmpm$Q_p))

  cat("\n=== 3. Macro-region adjusted OLS (Delta IC4) + DL/Hartung-Knapp pooling ===\n")
  regions <- c("East Asia", "Western Europe", "Eastern Europe", "Western Asia",
               "Northern Europe", "Southern Europe", "Latin America", "North America")
  r_est <- numeric(length(regions))
  r_se <- numeric(length(regions))
  for (i in seq_along(regions)) {
    sub <- b[b$region_macro == regions[i] & !is.na(b$delta_ic4_z), ]
    fit <- lm(delta_ic4_z ~ exposed_f + age_tm1 + female_f + educ_cat_cln +
                wealth_tertile_tm1_cln + chronic_count_tm1_cln, data = sub)
    r_est[i] <- coef(fit)["exposed_f1"]
    r_se[i] <- sqrt(vcov(fit)["exposed_f1", "exposed_f1"])
  }
  pooled_reg <- dl_hartung_knapp(r_est, r_se, log_scale = FALSE)
  cat(sprintf("Pooled regional Delta IC4 = %.4f SD (95%% HK CI %.4f to %.4f), I2 = %.1f%%, P = %.3f\n",
              pooled_reg$estimate, pooled_reg$ci_low, pooled_reg$ci_high, pooled_reg$I2, pooled_reg$p_value))

  cat("\n=== 4. Complete-record linear model for IC4 (Table 2 note check) ===\n")
  lm_ic4 <- lm(
    ic4_z ~ exp_x_post + exposed_f + post_f + time_pre + time_post + exp_x_time_pre + exp_x_time_post +
      age_tm1 + age_sq_tm1_c + female_f + sp_age_tm1_cln + educ_cat_cln + wealth_tertile_tm1_cln +
      rural_tm1_cln + ic4_z_tm1 + psych_cont_z_tm1 + phys_cont_z_tm1 + chronic_count_tm1_cln +
      soc_active_tm1_cln + vig_active_tm1_cln + country_iso,
    data = p
  )
  lm_ci <- confint(lm_ic4, "exp_x_post1")
  cat(sprintf("Complete-record lm(ic4_z): N_obs=%5d Step=%.5f (%.3f to %.3f)\n",
              nobs(lm_ic4), coef(lm_ic4)["exp_x_post1"], lm_ci[1], lm_ci[2]))

  cat("\n=== 5. Piecewise random-intercept Gaussian ML models (lme4::lmer, REML = FALSE) ===\n")
  for (y in c("ic4_z", "ic5_z", "psych_cont_z", "phys_cont_z", "vit_z", "cog_z")) {
    fml <- as.formula(paste0(
      y, " ~ exp_x_post + exposed_f + post_f + time_pre + time_post + exp_x_time_pre + exp_x_time_post + ",
      "age_tm1 + age_sq_tm1_c + female_f + sp_age_tm1_cln + educ_cat_cln + wealth_tertile_tm1_cln + ",
      "rural_tm1_cln + ic4_z_tm1 + psych_cont_z_tm1 + phys_cont_z_tm1 + chronic_count_tm1_cln + ",
      "soc_active_tm1_cln + vig_active_tm1_cln + country_iso + (1 | person_uid)"
    ))
    fit <- lmer(fml, data = p, REML = FALSE)
    cf <- summary(fit)$coefficients
    cat(sprintf("%-14s N_obs=%5d Step=%.6f (P=%.4g) Pre-slope P=%.4f Post-slope P=%.4f\n",
                y, nobs(fit), cf["exp_x_post1", "Estimate"], extract_p(cf, "exp_x_post1"),
                extract_p(cf, "exp_x_time_pre"), extract_p(cf, "exp_x_time_post")))
  }
}

if (sys.nframe() == 0) {
  run_all()
}
