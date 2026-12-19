# Step 2 of the qpAdm study: fit every model in a module with ADMIXTOOLS 2. Analysis only.
#
#   Rscript studies/qpadm/qpadm.R neolithic        (after studies/qpadm/extract.py neolithic)
#
# Reads data/qpadm/<module>.json (written by extract.py from config.py). For each target, every non-empty subset
# of the source pool is tried on the left; pool members not on the left join the fixed outgroups and the
# module's right-hand references. A model is accepted if p > p_accept and every weight lies in [0, 1].
# f2 statistics are computed once per module (groups only: maxmiss = 0) and cached in data/qpadm/<module>_f2.rds.
#
# Writes results/studies/qpadm/<module>_models.csv: one row per (target, model), with p, chi-square,
# feasibility, acceptance, whether it is the report's model, and each source's weight and standard error.
suppressMessages({library(admixtools); library(jsonlite); library(dplyr); library(readr); library(parallel)})

args   <- commandArgs(trailingOnly = TRUE)
module <- if (length(args)) args[1] else "neolithic"
spec   <- fromJSON(file.path("data/qpadm", paste0(module, ".json")))
out    <- "results/studies/qpadm"; dir.create(out, showWarnings = FALSE, recursive = TRUE)

pops <- unique(c(spec$outgroups, spec$right, spec$pool, spec$targets))
cache <- file.path("data/qpadm", paste0(module, "_f2.rds"))
if (file.exists(cache) && file.mtime(cache) > file.mtime(paste0(spec$prefix, ".geno"))) {
  f2 <- readRDS(cache)
} else {
  cat("computing f2 for", length(pops), "populations ...\n")
  t0 <- Sys.time()
  f2 <- f2_from_geno(spec$prefix, pops = pops, maxmiss = 0, adjust_pseudohaploid = TRUE,
                     auto_only = TRUE, verbose = FALSE)
  saveRDS(f2, cache)
  cat(sprintf("f2: %d SNP blocks in %.0f s\n", dim(f2)[3], as.numeric(Sys.time() - t0, units = "secs")))
}

subsets <- unlist(lapply(seq_along(spec$pool), function(k) combn(spec$pool, k, simplify = FALSE)), recursive = FALSE)
paper   <- paste(sort(spec$paper_model), collapse = "+")

fit_target <- function(target) {
  bind_rows(lapply(subsets, function(left) {
    right <- c(spec$outgroups, spec$right, setdiff(spec$pool, left))
    r <- tryCatch(qpadm(f2, left = left, right = right, target = target, verbose = FALSE),
                  error = function(e) NULL)
    if (is.null(r)) return(NULL)
    full <- r$popdrop %>% filter(!grepl("1", pat))            # the model with every listed source
    w <- setNames(r$weights$weight, r$weights$left); se <- setNames(r$weights$se, r$weights$left)
    row <- tibble(module = module, target = target, n_target = spec$n[[target]], n_sources = length(left),
                  model = paste(left, collapse = "+"), p = full$p, chisq = full$chisq, dof = full$dof,
                  feasible = all(w >= 0 & w <= 1))
    row$accepted <- row$p > spec$p_accept & row$feasible
    row$paper_model <- paste(sort(left), collapse = "+") == paper
    for (s in spec$pool) {                                     # absent sources: weight 0, no standard error
      row[[paste0("w_", s)]]  <- if (s %in% left) unname(w[s]) else 0
      row[[paste0("se_", s)]] <- if (s %in% left) unname(se[s]) else NA_real_
    }
    row
  }))
}

t0 <- Sys.time()
res <- bind_rows(mclapply(spec$targets, fit_target, mc.cores = max(1, detectCores() - 2)))
write_csv(res, file.path(out, paste0(module, "_models.csv")))
cat(sprintf("%d models for %d targets in %.0f s; %d accepted\n", nrow(res), length(spec$targets),
            as.numeric(Sys.time() - t0, units = "secs"), sum(res$accepted)))
