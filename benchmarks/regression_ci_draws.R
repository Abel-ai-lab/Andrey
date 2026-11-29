# Runs the authors' code of the GCM and wGCM tests, unmodified, on the draws that
# `benchmarks/regression_ci_draws.py` wrote to a folder, and writes what each returns.
#
#   Rscript --vanilla benchmarks/regression_ci_draws.R <folder> <mode>
#
# The folder holds `cases.csv` (columns case and seed) and one `<case>.csv` per case (columns x, y,
# z1, ...). `set.seed(seed)` runs before each call; the packages' own `set.seed` calls stay. The
# modes:
#   gcm   GeneralisedCovarianceMeasure 0.2.0 `gcm.test` with xgboost       -> r_gcm.csv
#   wgcm  weightedGCM 0.1.2 `wgcm.est` and `wgcm.fix` (7 weights) with xgboost -> r_wgcm.csv
# Each row of the output holds the case, the p-values (`r_gcm`, or `r_est012` and `r_fix012`), and
# `secs`, the seconds of the calls.

args <- commandArgs(TRUE)
folder <- args[1]
mode <- args[2]
if (mode == "gcm") suppressPackageStartupMessages(library(GeneralisedCovarianceMeasure))
if (mode == "wgcm") suppressPackageStartupMessages(library(weightedGCM))
cases <- read.csv(file.path(folder, "cases.csv"))
out <- list()
for (k in seq_len(nrow(cases))) {
  d <- read.csv(file.path(folder, paste0(cases$case[k], ".csv")))
  x <- d$x
  y <- d$y
  Z <- as.matrix(d[, grepl("^z", names(d)), drop = FALSE])
  seed <- cases$seed[k]
  t0 <- proc.time()[[3]]
  if (mode == "gcm") {
    set.seed(seed)
    row <- data.frame(case = cases$case[k],
                      r_gcm = gcm.test(x, y, Z, regr.method = "xgboost")$p.value)
  } else {
    set.seed(seed)
    p_est <- wgcm.est(x, y, Z, regr.meth = "xgboost")
    set.seed(seed)
    p_fix <- wgcm.fix(x, y, Z, regr.meth = "xgboost", weight.num = 7)
    row <- data.frame(case = cases$case[k], r_est012 = p_est, r_fix012 = p_fix)
  }
  row$secs <- proc.time()[[3]] - t0
  out[[k]] <- row
}
write.csv(do.call(rbind, out), file.path(folder, paste0("r_", mode, ".csv")), row.names = FALSE)
