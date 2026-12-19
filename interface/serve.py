"""Local demo server for GP-Bayes. Nothing leaves this machine: stdlib http.server bound to 127.0.0.1,
genotype files are read from disk and never written anywhere.

    python interface/serve.py [--port 8765] [--no-browser]

What it is for (and not for): it shows what a *field* model gives you that a date-predicting forest does not
— a likelihood over dates that can be multi-peaked, the same field read as a map, and the counterfactual
"same genome, different place". It is fit on every dated individual with nothing held out, so it illustrates;
it does not evaluate. The honest held-out numbers are in the report.
"""
import argparse
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from interface.core import Demo
from gpbayes import GP_FEATS

HTML = Path(__file__).with_name("index.html")
D = None
LOCK = threading.Lock()


DEFAULTS = {}                       # filled by main() from local.json / CLI flags


def _j(o):
    """JSON with numpy arrays as plain lists, rounded to keep the payload small."""
    def enc(x):
        if isinstance(x, np.ndarray):
            return [None if (isinstance(v, float) and np.isnan(v)) else v
                    for v in np.round(x.astype(float), 4).tolist()]
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        if isinstance(x, (bool, np.bool_)):
            return bool(x)
        raise TypeError(type(x))
    return json.dumps(o, default=enc).encode()


def sample_from(q):
    """A demo subject: a named AADR individual, a consumer DNA file, or explicit PCs."""
    if q.get("gid"):
        return D.individual(q["gid"][0]), None
    if q.get("file"):
        from gpbayes.consumer import project_consumer
        path = Path(q["file"][0]).expanduser()
        if not path.exists():
            raise FileNotFoundError(str(path))
        pcs, rep = project_consumer(path)
        return dict(gid=path.name, pcs=[float(v) for v in pcs[:len(GP_FEATS)]], lat=None, lon=None,
                    date=None, group="(consumer DNA file)", locality=str(path)), rep
    if q.get("pcs"):
        return dict(gid="(manual)", pcs=[float(v) for v in q["pcs"][0].split(",")], lat=None, lon=None,
                    date=None, group="(entered by hand)", locality=""), None
    raise ValueError("give gid=, file= or pcs=")


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, ctype="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                return self._send(HTML.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/search":
                return self._send(_j(D.search(q.get("q", [""])[0])))
            if u.path == "/api/context":
                return self._send(_j(dict(extent=D.extent, shape=D.shape, land=D.land,
                                          n=len(D.d), grid=[int(D.d.date.min()), int(D.d.date.max())],
                                          sites=len(D.d[["lat", "lon"]].drop_duplicates()),
                                          **DEFAULTS)))
            with LOCK:                                   # one GPU user at a time
                if u.path == "/api/sample":
                    s, rep = sample_from(q)
                    return self._send(_j(dict(sample=s, report=rep)))
                if u.path == "/api/when":
                    s, rep = sample_from(q)
                    lat = float(q.get("lat", [s["lat"]])[0]); lon = float(q.get("lon", [s["lon"]])[0])
                    out = {p: D.when_posterior(s["pcs"], lat, lon, prior=p) for p in ("flat", "spatial")}
                    mis = D.misfit(s["pcs"], lat, lon, float(q.get("t", [out["flat"]["median"]])[0]))
                    return self._send(_j(dict(sample=s, report=rep, lat=lat, lon=lon,
                                              flat=out["flat"], spatial=out["spatial"], misfit=mis)))
                if u.path == "/api/where":
                    s, rep = sample_from(q)
                    t = float(q.get("t", [s["date"] if s["date"] is not None else 2000])[0])
                    return self._send(_j(dict(sample=s, t=t, **D.where_map(s["pcs"], t))))
                if u.path == "/api/neighbours":
                    s_, _ = sample_from(q)
                    return self._send(_j(dict(sample=s_, **D.neighbours(
                        s_["pcs"], exclude_gid=q["gid"][0] if q.get("gid") else None))))
                if u.path == "/api/pca":
                    pcs = None
                    if q.get("gid") or q.get("file") or q.get("pcs"):
                        pcs = sample_from(q)[0]["pcs"]
                    xi = int(q.get("x", ["1"])[0]); yi = int(q.get("y", ["2"])[0])
                    return self._send(_j(D.pca_cloud(pcs, xi, yi)))
                if u.path == "/api/projection":
                    # "does the PCA method matter?" - re-project this subject three ways at three densities
                    s_, rep = sample_from(q)
                    lat = float(q.get("lat", [s_["lat"] if s_["lat"] is not None else 51.5])[0])
                    lon = float(q.get("lon", [s_["lon"] if s_["lon"] is not None else -0.1])[0])
                    gid = q["gid"][0] if q.get("gid") else None
                    path = Path(q["file"][0]).expanduser() if q.get("file") else None
                    if gid is None and path is None:
                        raise ValueError("/api/projection needs gid= or file=")
                    return self._send(_j(dict(sample=s_, lat=lat, lon=lon,
                                              **D.projections(gid=gid, path=path, lat=lat, lon=lon))))
                if u.path == "/api/counterfactual":
                    s, rep = sample_from(q)
                    return self._send(_j(dict(sample=s, **D.counterfactual(
                        s["pcs"], prior=q.get("prior", ["flat"])[0]))))
        except Exception as e:                            # surface errors in the page, not just the console
            body = _j(dict(error=f"{type(e).__name__}: {e}"))
            self.send_response(400); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers()
            return self.wfile.write(body)
        self.send_error(404)


#: Optional, git-ignored, never committed: your own convenience defaults for this machine.
#: {"default_file": "/path/to/your_export.txt"}  or  {"default_gid": "I22232.AG"}
#: A real person's genotype path is personal data, so it lives here and not in index.html.
LOCAL = Path(__file__).with_name("local.json")


def local_defaults():
    if not LOCAL.exists():
        return {}
    try:
        cfg = json.loads(LOCAL.read_text())
    except Exception:
        return {}
    out = {}
    f = cfg.get("default_file")
    if f and Path(f).expanduser().exists():
        out["default_file"] = str(Path(f).expanduser())
    if cfg.get("default_gid"):
        out["default_gid"] = str(cfg["default_gid"])
    return out


def main():
    global D
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--file", help="prefill the consumer-DNA box with this path (overrides local.json)")
    ap.add_argument("--gid", help="prefill the individual box with this AADR id")
    a = ap.parse_args()
    global DEFAULTS
    DEFAULTS = local_defaults()
    if a.file:
        DEFAULTS["default_file"] = str(Path(a.file).expanduser())
    if a.gid:
        DEFAULTS["default_gid"] = a.gid
    D = Demo()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"GP-Bayes demo on {url}  (local only; Ctrl-C to stop)", flush=True)
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
