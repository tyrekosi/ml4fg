"""Demo engine: the three questions GP-Bayes can answer that a date-predicting forest cannot.

The forest is the better point estimator (see the report). What the field gives you instead is a *likelihood*
over date, and the same field read in other directions:

  when_posterior   p(t | ancestry, place)   — a date posterior, multi-peaked when ancestry is ambiguous
  where_map        p(place | ancestry, t)   — the mobest-style origin search, on a map
  counterfactual   median date as a function of assumed place — "same genome, different place, different date"
  misfit           how badly this genome fits the field at a claimed place+time (χ² on 5 PCs)

All of it runs off one field fit on every dated individual. That is right for a demo and wrong for scoring:
nothing here is held out, so these numbers are illustrations, not evaluation. The honest numbers are in the
report (site-grouped CV) and in results/validation/.

Calibration note carried into the UI: our 90% intervals really cover ~78-82%, and 90% origin regions ~80%,
so intervals shown here are, if anything, too narrow.
"""
import numpy as np
import pandas as pd

from gpbayes import load_dataset as load, ROOT
from gpbayes import GP_FEATS, GRID, learn_kernel, summarize
from gpbayes.priors import flat_log_prior
from gpbayes.splits import attach_folds

try:
    from gpbayes.gpu import GPBayesGPU as _GP
except Exception:                                    # no Metal/torch: fall back to the CPU class
    from gpbayes import GPBayes as _GP

CACHE = ROOT / "results/demo"
MISFIT_REF = ROOT / "results/studies/outlier_migrants.csv"


class Demo:
    def __init__(self, step=1.0, verbose=True):
        self.d = attach_folds(load().query("set == 'direct'").reset_index(drop=True))
        if verbose:
            print(f"fitting field on all {len(self.d)} dated individuals ...", flush=True)
        self.gp = _GP(learn_kernel(self.d, verbose=False)).fit(self.d)
        la = np.arange(25, 72 + 1e-9, step); lo = np.arange(-20, 60 + 1e-9, step)
        self.glat, self.glon = (x.ravel() for x in np.meshgrid(la, lo, indexing="ij"))
        self.shape = (len(la), len(lo)); self.extent = (lo[0], lo[-1], la[0], la[-1])
        self.land = self._near_data(250.0)
        self._fc = None, None
        self._prior = None
        if verbose:
            print("caching the field over the map x time grid ...", flush=True)
        self.field()                                  # pay for it once at startup, not per request

    # ---------- the cached field ----------
    def field(self):
        """(mu, sd) for every grid cell x date, shape (cells, dates, PCs).

        The field does not depend on the genome being asked about, so computing it per request - 3,888 cells
        x 201 dates = 781k GP evaluations - was the whole reason the maps lagged. Cache it once and every
        view below becomes array arithmetic. float32 keeps it near 30 MB.
        """
        if self._fc[0] is None:
            n, G = len(self.glat), len(GRID)
            mu, sd = self.gp.predict_points(np.repeat(self.glat, G), np.repeat(self.glon, G),
                                            np.tile(GRID, n))
            self._fc = (mu.reshape(n, G, -1).astype(np.float32), sd.reshape(n, G, -1).astype(np.float32))
        return self._fc

    def spatial_prior_grid(self):
        """log p(t | place) for every cell, cached for the same reason."""
        if self._prior is None:
            self._prior = np.stack([self.gp.prior(a, b) for a, b in zip(self.glat, self.glon)])
        return self._prior

    def _post_grid(self, pcs, prior="flat"):
        """Posterior over date for every cell at once, from the cache."""
        mu, sd = self.field()
        y = np.asarray(pcs, np.float32)[:len(GP_FEATS)]
        ll = (-0.5 * ((y - mu) / sd) ** 2 - np.log(sd)).sum(-1)
        if prior == "spatial":
            ll = ll + self.spatial_prior_grid()
        ll -= ll.max(1, keepdims=True)
        P = np.exp(ll)
        return P / P.sum(1, keepdims=True)

    # ---------- geography ----------
    def _near_data(self, km):
        pts = np.radians(self.d[["lat", "lon"]].drop_duplicates().values)
        a, b = np.radians(self.glat)[:, None], np.radians(self.glon)[:, None]
        keep = np.zeros(len(self.glat), bool)
        for i in range(0, len(self.glat), 400):
            aa, bb = a[i:i + 400], b[i:i + 400]
            h = (np.sin((pts[None, :, 0] - aa) / 2) ** 2
                 + np.cos(aa) * np.cos(pts[None, :, 0]) * np.sin((pts[None, :, 1] - bb) / 2) ** 2)
            keep[i:i + 400] = (6371 * 2 * np.arcsin(np.sqrt(h))).min(1) < km
        return keep

    # ---------- the four views ----------
    def when_posterior(self, pcs, lat, lon, prior="flat"):
        """p(t | ancestry, place) over GRID. Returns dict with the curve and its summary."""
        mu, sd = self.gp.predict_points(np.full(len(GRID), lat), np.full(len(GRID), lon), GRID)
        ll = (-0.5 * ((np.asarray(pcs)[:len(GP_FEATS)] - mu) / sd) ** 2 - np.log(sd)).sum(-1)
        lp = flat_log_prior(GRID) if prior == "flat" else self.gp.prior(lat, lon)
        z = ll + lp; z -= z.max(); P = np.exp(z); P /= P.sum()
        s = summarize(P[None, :], np.array([np.nan]))
        return dict(grid=GRID, p=P, median=float(s["med"][0]), lo=float(s["lo"][0]), hi=float(s["hi"][0]),
                    peaks=self._peaks(P))

    def _peaks(self, P, min_share=0.05):
        """Local maxima holding >= min_share of the mass in their 500-year neighbourhood."""
        out = []
        for i in range(1, len(P) - 1):
            if P[i] >= P[i - 1] and P[i] > P[i + 1]:
                lo, hi = max(0, i - 5), min(len(P), i + 6)
                share = P[lo:hi].sum()
                if share >= min_share:
                    out.append(dict(bp=int(GRID[i]), share=float(share)))
        return sorted(out, key=lambda x: -x["share"])[:4]

    def where_map(self, pcs, t):
        """p(place | ancestry, t): normalised similarity over the map (mobest's question)."""
        mu, sd = self.field()
        j = int(np.abs(GRID - float(t)).argmin())          # the slider steps on GRID, so this is exact
        ll = (-0.5 * ((np.asarray(pcs, np.float32)[:len(GP_FEATS)] - mu[:, j]) / sd[:, j]) ** 2
              - np.log(sd[:, j])).sum(-1).astype(float)
        ll = np.where(self.land, ll, -np.inf)
        z = ll - np.nanmax(ll[self.land]); P = np.where(self.land, np.exp(z), 0.0); P /= P.sum()
        return dict(p=P, shape=self.shape, extent=self.extent, land=self.land,
                    hpd90=self._hpd_mask(P, 0.9), hpd50=self._hpd_mask(P, 0.5))

    @staticmethod
    def _hpd_mask(P, level):
        o = np.argsort(-P); c = np.cumsum(P[o]); k = int(np.searchsorted(c, level)) + 1
        m = np.zeros(len(P), bool); m[o[:k]] = True
        return m

    def counterfactual(self, pcs, prior="flat"):
        """Everything this genome would be told, as a function of where you claim it was found.

        Four layers over the same posterior grid:
          median      the date it would be given         (the original view)
          width       how wide its 90% interval would be (where the model is confident)
          gradient    how fast that date changes per 100 km - steep means a sharp ancestry cline, which is
                      where gene flow actually shows up, and also where a wrong findspot costs the most
          fit         the best log-likelihood available anywhere in time at that place - low everywhere
                      means the genome does not belong to this map at all
        """
        P = self._post_grid(pcs, prior)
        C = np.cumsum(P, 1)
        med = GRID[(C >= 0.5).argmax(1)].astype(float)
        width = (GRID[(C >= 0.95).argmax(1)] - GRID[(C >= 0.05).argmax(1)]).astype(float)

        mu, sd = self.field()
        y = np.asarray(pcs, np.float32)[:len(GP_FEATS)]
        fit = (-0.5 * ((y - mu) / sd) ** 2 - np.log(sd)).sum(-1).max(1).astype(float)

        grad = self._gradient(med)
        nan = lambda v: np.where(self.land, v, np.nan)
        return dict(median=nan(med), width=nan(width), gradient=nan(grad), fit=nan(fit),
                    shape=self.shape, extent=self.extent)

    def _gradient(self, med):
        """|d(median date)/d(distance)| per 100 km, by central difference on the lat/lon grid."""
        nla, nlo = self.shape
        M = np.where(self.land, med, np.nan).reshape(nla, nlo)
        la = np.radians(self.glat.reshape(nla, nlo)[:, 0])
        dlat_km = 111.32 * (self.glat.reshape(nla, nlo)[1, 0] - self.glat.reshape(nla, nlo)[0, 0])
        dlon_km = 111.32 * np.cos(la)[:, None] * (self.glon.reshape(nla, nlo)[0, 1]
                                                  - self.glon.reshape(nla, nlo)[0, 0])
        gy = np.full_like(M, np.nan); gx = np.full_like(M, np.nan)
        gy[1:-1, :] = (M[2:, :] - M[:-2, :]) / (2 * dlat_km)
        gx[:, 1:-1] = (M[:, 2:] - M[:, :-2]) / (2 * dlon_km)
        g = np.sqrt(np.nan_to_num(gy) ** 2 + np.nan_to_num(gx) ** 2) * 100.0
        g[np.isnan(M)] = np.nan
        return g.ravel()

    #: Same periods and the same ordered blue ramp as the report's PCA figure (figures/fig02_pca_periods.py), so the
    #: demo and the report cannot drift apart. Periods are ordered, so the ramp is sequential, not categorical.
    PERIODS = [("Mesolithic", 8000, 10001), ("Neolithic", 5000, 8000), ("Steppe transition", 4000, 5000),
               ("Bronze & Iron Age", 2000, 4000), ("Historical", 0, 2000)]
    PERIOD_COLOURS = ["#0d366b", "#1c5cab", "#3987e5", "#86b6ef", "#b9d3f5"]

    def pca_cloud(self, pcs=None, xi=1, yi=2):
        """The ancestry space itself: every training individual on two PCs, grouped by period.

        This is the panel that explains the rest of the page. A date comes out where it does because the
        genome lands among individuals of that age; seeing the subject sit inside (or between, or outside)
        the period clouds makes that visible instead of asking the reader to trust it.
        """
        xk, yk = f"PC{xi}", f"PC{yi}"
        d = self.d
        per = np.full(len(d), -1)
        for i, (_, lo, hi) in enumerate(self.PERIODS):
            per[(d.date.values >= lo) & (d.date.values < hi)] = i
        mod = load().query("set == 'modern'")
        out = dict(
            x=[round(float(v), 2) for v in d[xk]], y=[round(float(v), 2) for v in d[yk]],
            period=[int(v) for v in per], date=[int(v) for v in d.date],
            modern_x=[round(float(v), 2) for v in mod[xk]], modern_y=[round(float(v), 2) for v in mod[yk]],
            periods=[dict(name=n, lo=lo, hi=hi, colour=c)
                     for (n, lo, hi), c in zip(self.PERIODS, self.PERIOD_COLOURS)],
            axes=dict(x=xk, y=yk, n_pcs=len(GP_FEATS)))
        if pcs is not None:
            v = np.asarray(pcs, float)
            out["subject"] = dict(x=float(v[xi - 1]), y=float(v[yi - 1]))
            # which period's cloud is the subject actually nearest? (centroid distance on these two PCs)
            best, bd = None, None
            for i, (n, _, _) in enumerate(self.PERIODS):
                m = per == i
                if m.sum() < 10:
                    continue
                cx, cy = d[xk].values[m].mean(), d[yk].values[m].mean()
                dist = float(np.hypot(v[xi - 1] - cx, v[yi - 1] - cy))
                if bd is None or dist < bd:
                    best, bd = n, dist
            out["subject"]["nearest_period"] = best
        return out

    def neighbours(self, pcs, k=15, exclude_gid=None):
        """Who does this genome actually sit next to? Nearest individuals in PC space, ancient and modern.

        Deliberately a nearest-neighbour lookup and not a classifier: it is a "who is near me in this
        particular 5-PC space" answer, not an ancestry assignment, and the page says so. The modern/ancient
        balance is the fun part - a present-day genome usually sits among moderns, and an ancient one among
        ancients, so when it does not that is worth looking at.
        """
        feats = list(GP_FEATS)
        v = np.asarray(pcs, float)[:len(feats)]
        anc = self.d
        mod = load().query("set == 'modern'")

        da = np.linalg.norm(anc[feats].to_numpy(float) - v, axis=1)
        dm = np.linalg.norm(mod[feats].to_numpy(float) - v, axis=1)
        if exclude_gid is not None:                   # an AADR subject is its own nearest neighbour at 0.0
            da = np.where(anc.gid.values == exclude_gid, np.inf, da)
        # AADR marks some present-day samples for QC removal; those labels are not populations
        bad = mod.group.fillna("").str.contains("QCremove|Ignore|outlier|contam", case=False, regex=True)
        dm = np.where(bad.values, np.inf, dm)

        ia = np.argsort(da)[:k]
        im = np.argsort(dm)[:k]
        top_anc = [dict(label=str(anc.group.values[i]), detail=str(anc.locality.values[i])[:48],
                        date=int(anc.date.values[i]), d=float(da[i])) for i in ia]
        # moderns: collapse to populations, since 30 individuals of one population is not 30 facts
        mg = (pd.DataFrame(dict(group=mod.group.values, d=dm))[np.isfinite(dm)]
              .groupby("group")["d"].agg(["min", "size"]).sort_values("min").head(k))
        top_mod = [dict(label=str(g), detail=f"{int(r['size'])} sampled", d=float(r["min"]))
                   for g, r in mg.iterrows()]

        pool = np.concatenate([da, dm])
        is_mod = np.concatenate([np.zeros(len(da), bool), np.ones(len(dm), bool)])
        near = np.argsort(pool)[:k]
        n_mod = int(is_mod[near].sum())
        return dict(k=k, modern_share=n_mod / k, n_modern=n_mod, n_ancient=k - n_mod,
                    nearest_ancient=top_anc, nearest_modern=top_mod,
                    closest_is_modern=bool(is_mod[near[0]]))

    def in_scope(self, pcs):
        """Is this genome inside the ancestry space the model was built from?

        The PCA basis is 2,014 present-day *West Eurasians* and the field covers West Eurasia only. A genome
        with substantial ancestry from outside that panel does not sit badly inside the space - it sits
        outside it, and every number downstream (date, interval, misfit) is then meaningless rather than
        merely wrong. Without this check the page reports a misfit of several hundred on a scale whose
        reference points are 2.5 and 8.6, which invites exactly the wrong reading.

        Mahalanobis distance against the training PC cloud; the cutoff is the training maximum, so anything
        further out is further from the panel than any individual the model has ever seen.
        """
        Y = self.d[list(GP_FEATS)].to_numpy(float)
        mu, C = Y.mean(0), np.cov(Y.T)
        P = np.linalg.inv(C)
        dev = Y - mu
        train = np.sqrt(np.einsum("ij,jk,ik->i", dev, P, dev))
        v = np.asarray(pcs, float)[:len(GP_FEATS)] - mu
        d = float(np.sqrt(v @ P @ v))
        cut = float(train.max())
        return dict(distance=d, cutoff=cut, train_median=float(np.median(train)), ok=bool(d <= cut))

    def misfit(self, pcs, lat, lon, t):
        """chi-square(5) misfit of this genome against the field at a claimed place and date."""
        mu, sd = self.gp.predict_points(np.array([lat]), np.array([lon]), np.array([float(t)]))
        z = (np.asarray(pcs)[:len(GP_FEATS)] - mu[0]) / sd[0]
        chi = float((z ** 2).sum())
        ref = None
        if MISFIT_REF.exists():
            r = pd.read_csv(MISFIT_REF).set_index("group")
            ref = dict(outlier_median=float(r.loc["labelled outliers", "misfit_median"]),
                       normal_median=float(r.loc["other individuals", "misfit_median"]))
        return dict(chi2=chi, z=z.tolist(), reference=ref, scope=self.in_scope(pcs))

    # ---------- inputs ----------
    def projections(self, gid=None, path=None, lat=None, lon=None, densities=(None, 50_000, 20_000)):
        """Re-project one subject several ways and date each one.

        This is the demo's answer to "does the PCA method matter?". It does, a lot: see
        38_projection_methods.py, where the naive mean-imputation rule costs 393 y of MAE at full density
        and 1,000 y at our 20k-SNP floor. Here you watch it happen to a single person.
        """
        import numpy as np
        from gpbayes.project import METHODS, load_basis, project_aadr_rows

        B = load_basis()
        ref_sd = self.d[list(GP_FEATS)].to_numpy(float).std(0)
        rng = np.random.default_rng(0)
        rows_out = []
        for dens in densities:
            keep = None
            if dens is not None:
                keep = np.zeros(B["V"].shape[0], bool)
                keep[rng.choice(B["V"].shape[0], dens, replace=False)] = True
            for method in ("lsq", "impute"):   # lsq_norm needs a batch to estimate its scale, not one person
                if gid is not None:
                    r = int(self.d.set_index("gid").loc[gid, "row"])
                    pcs, nobs = project_aadr_rows([r], B, method=method, ref_sd=ref_sd, keep_snps=keep)
                    pcs, nobs = pcs[0], int(nobs[0])
                else:
                    from gpbayes.consumer import project_consumer
                    pcs, rep = project_consumer(path, B, method=method, ref_sd=ref_sd)
                    nobs = int(rep["projected_snps"])
                post = self.when_posterior([float(v) for v in pcs[:len(GP_FEATS)]], lat, lon)
                rows_out.append(dict(projection=method, label=METHODS[method],
                                     snps=dens or int(B["V"].shape[0]), observed=nobs,
                                     median=post["median"], lo=post["lo"], hi=post["hi"]))
        base = next(r for r in rows_out if r["projection"] == "lsq" and r["snps"] == B["V"].shape[0])
        for r in rows_out:
            r["shift"] = r["median"] - base["median"]
        return dict(rows=rows_out, reference=base["median"])

    def individual(self, gid):
        row = self.d[self.d.gid == gid]
        if not len(row):
            raise KeyError(gid)
        r = row.iloc[0]
        return dict(gid=gid, pcs=[float(r[f]) for f in GP_FEATS], lat=float(r.lat), lon=float(r.lon),
                    date=float(r.date), group=str(r.group), locality=str(r.locality))

    #: Shown when the picker is opened with an empty box - the individuals the report actually discusses,
    #: so someone who has read it can get to them without knowing an AADR id.
    NOTABLE = [("I22232.AG", "Punic Motya, Sicily - the multi-peaked case study"),
               ("I3151.AG", "Verteba Cave, Trypillia - the ancestry-only case study")]

    def search(self, text, limit=25):
        """Rank matches so the useful ones come first: an id you typed in full, then ids that start with
        what you typed, then group, then site. Dataframe order is meaningless to a reader."""
        t = text.strip().lower()
        d = self.d
        if not t:
            rows = [d[d.gid == g] for g, _ in self.NOTABLE]
            rows = [r for r in rows if len(r)]
            notes = dict(self.NOTABLE)
            return [dict(self._hit(r.iloc[0]), note=notes.get(r.iloc[0].gid, "")) for r in rows]

        gid, grp, loc = (d.gid.str.lower(), d.group.fillna("").str.lower(),
                         d.locality.fillna("").str.lower())
        tiers = [gid == t, gid.str.startswith(t), gid.str.contains(t, regex=False),
                 grp.str.contains(t, regex=False), loc.str.contains(t, regex=False)]
        seen, out = set(), []
        for m in tiers:
            for r in d[m & ~d.gid.isin(seen)].head(limit - len(out)).itertuples():
                seen.add(r.gid)
                out.append(self._hit(r))
            if len(out) >= limit:
                break
        return out[:limit]

    @staticmethod
    def _hit(r):
        return dict(gid=r.gid, group=str(r.group), locality=str(r.locality), date=float(r.date),
                    lat=float(r.lat), lon=float(r.lon))
