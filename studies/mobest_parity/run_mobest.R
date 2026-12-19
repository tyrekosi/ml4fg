# Run mobest (Schmid & Schiffels 2023) on canonical site folds and dating grid.
# Usage (from repo root, after export_mobest.py):
#   Rscript studies/mobest_parity/run_mobest.R --default-kernel

ROOT <- normalizePath(".")
.libPaths(c(file.path(ROOT, ".Rlib"), .libPaths()))
suppressPackageStartupMessages({ library(mobest); library(dplyr) })
QUICK <- "--quick" %in% commandArgs(TRUE)
KMODE <- if ("--default-kernel" %in% commandArgs(TRUE)) "default" else "recipe"
OUT <- file.path(ROOT, "results/mobest")
D <- read.csv(file.path(OUT, "individuals.csv"))
G <- read.csv(file.path(OUT, "grid.csv"))
TB <- read.csv(file.path(OUT, "time_grid.csv"))$bp
PCS <- paste0("PC", 1:5)
LEVELS <- c(0.5, 0.8, 0.9)
CHUNK <- 60000

spat <- function(df) create_spatpos(id = seq_len(nrow(df)), x = df$x, y = df$y, z = df$z)

field <- function(tr, pc, k, P) {
  m <- s <- numeric(nrow(P))
  for (ii in split(seq_len(nrow(P)), ceiling(seq_len(nrow(P)) / CHUNK))) {
    r <- mobest:::interpolate(independent = spat(tr), dependent = tr[[pc]], pred_grid = spat(P[ii, ]),
                              d = c(k$ds, k$ds, k$dt)^2, g = k$g, auto = FALSE, on_residuals = TRUE)
    m[ii] <- r$mean; s[ii] <- sqrt(r$s2)
  }
  list(m = m, s = s)
}

loglik <- function(tr, te, K, P, ncol) {
  ll <- 0
  for (pc in PCS) {
    f <- field(tr, pc, K[[pc]], P)
    ll <- ll + matrix(dnorm(rep(te[[pc]], each = ncol), f$m, f$s, log = TRUE), ncol = ncol, byrow = TRUE)
  }
  ll
}

normalise <- function(ll) { p <- exp(ll - apply(ll, 1, max)); p / rowSums(p) }

score_date <- function(P, y) {
  t(sapply(seq_len(nrow(P)), function(i) {
    cdf <- cumsum(P[i, ]); q <- function(a) TB[which(cdf >= a)[1]]
    c(med = q(0.5), lo = q(0.05), hi = q(0.95),
      crps = sum((cdf - (TB >= y[i]))^2) * diff(TB)[1], pit = sum(P[i, TB <= y[i]]))
  }))
}

res <- list()
for (k in sort(unique(D$site_fold))) {
  tr <- D[D$site_fold != k, ]; te <- D[D$site_fold == k, ]
  if (QUICK) te <- te[seq_len(40), ]
  K <- setNames(lapply(PCS, function(p) list(ds = 800e3, dt = 800, g = 0.1)), PCS)
  Pd <- data.frame(x = rep(te$x, each = length(TB)), y = rep(te$y, each = length(TB)), z = rep(1950 - TB, nrow(te)))
  sd_ <- score_date(normalise(loglik(tr, te, K, Pd, length(TB))), te$date_bp)
  res[[length(res) + 1]] <- data.frame(split = "site_fold", fold = k, gid = te$gid, date_bp = te$date_bp, sd_)
}
res_df <- bind_rows(res)
tag <- paste0(if (KMODE == "default") "_default" else "", if (QUICK) "_quick" else "")
write.csv(res_df, file.path(OUT, paste0("mobest_per_sample", tag, ".csv")), row.names = FALSE)
