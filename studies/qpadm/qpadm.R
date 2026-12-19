# Step 2 of the qpAdm study: fit every model in a module with ADMIXTOOLS 2. Analysis only.
#
#   Rscript studies/qpadm/qpadm.R neolithic        (after studies/qpadm/extract.py neolithic)
#
# Reads data/qpadm/<module>.json (written by extract.py from config.py). For each target, every subset of the
# source pool with up to max_sources members is tried on the left; pool members not on the left join the fixed
# outgroups and the module's right-hand references. A model is accepted if p > p_accept and every weight lies
# in [0, 1]. f2 statistics use only SNPs covered in every population (maxmiss = 0): computed once per module for
# group targets, or once per target for single genomes (so one low-coverage genome does not thin the others).
# Cached in data/qpadm/.
#
# Writes results/studies/qpadm/<module>_models.csv: one row per (target, model), with p, chi-square, SNP blocks,
# feasibility, acceptance, whether it is the report's four-source model, and each source's weight and SE.
suppressMessages({library(admixtools); library(jsonlite); library(dplyr); library(readr); library(parallel)})

args   <- commandArgs(trailingOnly = TRUE)
module <- if (length(args)) args[1] else "neolithic"
spec   <- fromJSON(file.path("data/qpadm", paste0(module, ".json")))
for (k in c("outgroups", "right", "pool", "targets", "paper_model")) spec[[k]] <- as.character(unlist(spec[[k]]))
out    <- "results/studies/qpadm"; dir.create(out, showWarnings = FALSE, recursive = TRUE)
geno_t <- file.mtime(paste0(spec$prefix, ".geno"))
refs   <- unique(c(spec$outgroups, spec$right, spec$pool))

get_f2 <- function(pops, tag) {
  cache <- file.path("data/qpadm", paste0(module, "_f2_", tag, ".rds"))
  if (file.exists(cache) && file.mtime(cache) > geno_t) return(readRDS(cache))
  f2 <- f2_from_geno(spec$prefix, pops = pops, maxmiss = 0, adjust_pseudohaploid = TRUE,
                     auto_only = TRUE, verbose = FALSE)
  saveRDS(f2, cache); f2
}

subsets <- unlist(lapply(seq_len(min(spec$max_sources, length(spec$pool))),
                         function(k) combn(spec$pool, k, simplify = FALSE)), recursive = FALSE)
paper   <- if (!length(spec$paper_model)) "" else paste(sort(spec$paper_model), collapse = "+")

# Right-hand sets: the module's own, plus (leave_one_out_right) the same with each fixed population dropped
fixed    <- c(spec$outgroups, spec$right)
variants <- c(list(all = fixed),
              if (isTRUE(spec$leave_one_out_right)) setNames(lapply(fixed, function(x) setdiff(fixed, x)),
                                                              paste0("without_", fixed)))

fit_target <- function(target, f2) bind_rows(lapply(names(variants), function(v)
  fit_variant(target, f2, variants[[v]]) %>% mutate(right_set = v, .after = target)))

fit_variant <- function(target, f2, fixed) {
  bind_rows(lapply(subsets, function(left) {
    right <- c(fixed, setdiff(spec$pool, left))
    r <- tryCatch(qpadm(f2, left = left, right = right, target = target, verbose = FALSE),
                  error = function(e) NULL)
    if (is.null(r)) return(NULL)
    full <- r$popdrop %>% filter(!grepl("1", pat))            # the model with every listed source
    w <- setNames(r$weights$weight, r$weights$left); se <- setNames(r$weights$se, r$weights$left)
    row <- tibble(module = module, target = target, label = spec$labels[[target]], n_target = spec$n[[target]],
                  n_sources = length(left), model = paste(left, collapse = "+"), p = full$p,
                  chisq = full$chisq, dof = full$dof, blocks = dim(f2)[3], feasible = all(w >= 0 & w <= 1))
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
cores <- max(1, detectCores() - 2)
if (isTRUE(spec$per_target)) {
  res <- bind_rows(mclapply(spec$targets, function(t) fit_target(t, get_f2(c(refs, t), make.names(t))),
                            mc.cores = cores))
} else {
  f2  <- get_f2(unique(c(refs, spec$targets)), "groups")
  res <- bind_rows(mclapply(spec$targets, fit_target, f2 = f2, mc.cores = cores))
}
write_csv(res, file.path(out, paste0(module, "_models.csv")))
cat(sprintf("%s: %d models for %d targets in %.0f s; %d accepted\n", module, nrow(res), length(spec$targets),
            as.numeric(Sys.time() - t0, units = "secs"), sum(res$accepted)))
