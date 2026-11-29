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
# Each row of the output holds the case, each p-value (`r_gcm`, or `r_est012` and `r_fix012`), and
# the seconds of the call that returned it (`r_gcm_secs`, `r_est012_secs`, `r_fix012_secs`). The
# versions of R, of the package, and of xgboost go to `r_<mode>_versions.csv`.

args <- commandArgs(TRUE)
folder <- args[1]
mode <- args[2]
if (mode == "gcm") suppressPackageStartupMessages(library(GeneralisedCovarianceMeasure))
if (mode == "wgcm") suppressPackageStartupMessages(library(weightedGCM))
packages <- c(if (mode == "gcm") "GeneralisedCovarianceMeasure" else "weightedGCM", "xgboost")
write.csv(data.frame(package = c("R", packages),
                     version = c(paste(R.version$major, R.version$minor, sep = "."),
                                 vapply(packages, function(p) as.character(packageVersion(p)), ""))),
          file.path(folder, paste0("r_", mode, "_versions.csv")), row.names = FALSE)
cases <- read.csv(file.path(folder, "cases.csv"))
out <- list()
for (k in seq_len(nrow(cases))) {
  d <- read.csv(file.path(folder, paste0(cases$case[k], ".csv")))
  x <- d$x
  y <- d$y
  Z <- as.matrix(d[, grepl("^z", names(d)), drop = FALSE])
  seed <- cases$seed[k]
  if (mode == "gcm") {
    set.seed(seed)
    t0 <- proc.time()[[3]]
    p_gcm <- gcm.test(x, y, Z, regr.method = "xgboost")$p.value
    row <- data.frame(case = cases$case[k], r_gcm = p_gcm, r_gcm_secs = proc.time()[[3]] - t0)
  } else {
    set.seed(seed)
    t0 <- proc.time()[[3]]
    p_est <- wgcm.est(x, y, Z, regr.meth = "xgboost")
    secs_est <- proc.time()[[3]] - t0
    set.seed(seed)
    t0 <- proc.time()[[3]]
    p_fix <- wgcm.fix(x, y, Z, regr.meth = "xgboost", weight.num = 7)
    row <- data.frame(case = cases$case[k], r_est012 = p_est, r_est012_secs = secs_est,
                      r_fix012 = p_fix, r_fix012_secs = proc.time()[[3]] - t0)
  }
  out[[k]] <- row
}
write.csv(do.call(rbind, out), file.path(folder, paste0("r_", mode, ".csv")), row.names = FALSE)
