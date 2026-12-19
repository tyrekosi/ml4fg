# mobest's spatiotemporal field (Schmid & Schiffels 2023, package mobest v1.0.0) on the explorer's grid, one per
# held-out site fold (0-4) plus one fit on every dated genome (5), with mobest's default kernel as in
# studies/mobest_parity (800 km, 800 years, nugget 0.1). Writes results/web/mobest/fold{k}.bin: float32 mean then
# sd, in [lat, lon, time, PC] order, matching results/web/field_fold{k}.npz.
#
#   Rscript interface/mobest/fields.R        (after python interface/mobest/export_inputs.py)
ROOT <- normalizePath(".")
.libPaths(c(file.path(ROOT, ".Rlib"), file.path(dirname(ROOT), "ml4fg", ".Rlib"), .libPaths()))
suppressPackageStartupMessages({ library(mobest); library(parallel) })
OUT  <- file.path(ROOT, "results/web/mobest")
D    <- read.csv(file.path(OUT, "individuals.csv"))
G    <- read.csv(file.path(OUT, "grid.csv"))
TB   <- read.csv(file.path(OUT, "time.csv"))$bp
PCS  <- paste0("PC", 1:5)
K    <- list(ds = 800e3, dt = 800, g = 0.1)
cat("mobest", as.character(packageVersion("mobest")), "\n")

# prediction points in [lat, lon, time] order (time fastest)
P <- data.frame(x = rep(G$x, each = length(TB)), y = rep(G$y, each = length(TB)), z = rep(1950 - TB, nrow(G)))
spat <- function(df) create_spatpos(id = seq_len(nrow(df)), x = df$x, y = df$y, z = df$z)
chunks <- split(seq_len(nrow(P)), ceiling(seq_len(nrow(P)) / 15000))

fit_fold <- function(k) {
  tr <- if (k == 5) D else D[D$site_fold != k, ]
  M <- S <- matrix(0, nrow(P), length(PCS))
  for (j in seq_along(PCS)) for (ii in chunks) {
    r <- mobest:::interpolate(independent = spat(tr), dependent = tr[[PCS[j]]], pred_grid = spat(P[ii, ]),
                              d = c(K$ds, K$ds, K$dt)^2, g = K$g, auto = FALSE, on_residuals = TRUE)
    M[ii, j] <- r$mean; S[ii, j] <- sqrt(r$s2)
  }
  con <- file(file.path(OUT, sprintf("fold%d.bin", k)), "wb")
  writeBin(as.numeric(t(M)), con, size = 4); writeBin(as.numeric(t(S)), con, size = 4); close(con)
  sprintf("fold %d: %d training genomes", k, nrow(tr))
}
t0 <- Sys.time()
print(unlist(mclapply(0:5, fit_fold, mc.cores = 3)))
cat(sprintf("done in %.0f s\n", as.numeric(Sys.time() - t0, units = "secs")))
