"""Mark V (= Mark IV with exactly two random fills for every donor and symmetry): transfer top Differometor-30k designs (float64 bank) to the new topology through the 8 symmetries
of the grid, with several random fills for parameters the donor lacks, successive-halving screening rounds
(coarse-to-fine phase step schedule), and refinement of the finalists until the budget ends.
Changes from Mark I: (1) float64 donor bank, (2) the readout beamsplitter (bhbs) is transferred from the donor,
(3) refinement continues each finalist with its optimizer state (m, v, H, t) instead of resetting it,
(4) start conversion to the unbounded space as in the Mark II experiments (u clipped to [1e-7, 1-1e-7]),
(5) Mark IV: phases follow the same learning-rate schedule as all other parameters (no separate phase program), also in the refinement,
(6) Mark V: fills are drawn exactly as with three fills (same random fills), but only the first two are kept for every donor and symmetry
    (256 equal trials), so the time of the dropped third fill goes to refinement.

Uses only the public Objective API: problem_spec, optimization_pairs, bounds, random_params_*,
warmup_* before start_logging, vmap_value_and_grad_aux afterwards. No simulator imports.
"""
import os
import time
import numpy as np
import re
import jax
import jax.numpy as jnp
from dfbench import OptimizationAlgorithm

BS = set("ABCD")
CELLS = [f"{r}{c}" for r in range(1, 4) for c in range(1, 4)]
BND_STR = ["01","02","03","10","14","20","24","30","34","41","42","43"]
BND_PAR = ["10","14","20","24","30","34","01","41","02","42","03","43"]


def _bnd_len(cid):
    r, c = cid[0], cid[1]
    if c == "0": return f"m{cid}_ml{r}1.length"
    if c == "4": return f"mr{r}3_m{cid}.length"
    if r == "0": return f"m{cid}_mt1{c}.length"
    return f"mb3{c}_m{cid}.length"


_COMP = {
    "L": lambda c: [f"boundary{c}.power"],
    "S": lambda c: [f"boundary{c}.db", f"boundary{c}.angle"],
    "H": lambda c: [f"boundary{c}bhbs.reflectivity", f"boundary{c}bhbs.tuning"],
    "D": lambda c: [],
}


def layout(ts):
    """Topology string -> parameter names in Objective order (size 3)."""
    inner, bnd = ts.split("-")
    names = []
    for cid, ch in zip(CELLS, inner):
        if ch in BS:
            names += [f"center{cid}.reflectivity", f"center{cid}.tuning", f"center{cid}sus.mass"]
        for m in ("ml", "mr", "mt", "mb"):
            names += [f"{m}{cid}.reflectivity", f"{m}{cid}.tuning"]
        names += [f"{m}{cid}sus.mass" for m in ("ml", "mr", "mt", "mb")]
    char = dict(zip(BND_STR, bnd))
    for cid in BND_PAR:
        names += [f"m{cid}.reflectivity", f"m{cid}.tuning", f"m{cid}sus.mass"]
        names += _COMP[char[cid]](cid)
        names += [_bnd_len(cid)]
    return names + ["tie:mr11_ml12", "tie:mr12_ml13", "tie:mt21_mb11", "tie:mt31_mb21"]


def pname(k):
    a = k[0]
    if isinstance(a, (list, tuple, np.ndarray)):
        return "tie:" + str(a[0])
    return f"{a}.{k[1]}"


def _valid_topology(v):
    """A size-3 topology string: 21 characters with a dash at index 9."""
    return (isinstance(v, str) and len(v) == 22 and v[9] == "-"
            and set(v[:9]) <= set("ABCDEFGH") and set(v[10:]) <= set("LSDH"))


def find_problem(obj):
    """Public API only: optimization_pairs + problem_spec."""
    from types import SimpleNamespace
    try:
        topo = obj.problem_spec["params"]["topology"]
    except Exception:
        return None
    if not _valid_topology(topo):
        return None
    return SimpleNamespace(optimization_pairs=obj.optimization_pairs,
                           topology_string=topo)



# ---------- symmetries of the 3x3 grid (positions 0..4) ----------
_SYM = [("id", lambda r, c: (r, c)), ("r90", lambda r, c: (c, 4 - r)), ("r180", lambda r, c: (4 - r, 4 - c)), ("r270", lambda r, c: (4 - c, r)),
        ("mh", lambda r, c: (r, 4 - c)), ("mv", lambda r, c: (4 - r, c)), ("d", lambda r, c: (c, r)), ("ad", lambda r, c: (4 - c, 4 - r))]
_SIDE = {"l": (0, -1), "r": (0, 1), "t": (-1, 0), "b": (1, 0)}
_SIDE_INV = {v: k for k, v in _SIDE.items()}


def _gap_tie(p, q):
    (r1, c1), (r2, c2) = sorted([p, q])
    if r1 == r2:
        return {1: "tie:mr11_ml12", 2: "tie:mr12_ml13"}[c1]
    return {1: "tie:mt21_mb11", 2: "tie:mt31_mb21"}[r1]


def _comp_map(cn, f):
    m = re.fullmatch(r"m([lrtb])(\d)(\d)", cn)
    if m:
        s, r, c = m.group(1), int(m.group(2)), int(m.group(3)); dr, dc = _SIDE[s]
        r2, c2 = f(r, c); rr, cc = f(r + dr, c + dc)
        return f"m{_SIDE_INV[(rr - r2, cc - c2)]}{r2}{c2}"
    m = re.fullmatch(r"m(\d)(\d)", cn)
    if m:
        r2, c2 = f(int(m.group(1)), int(m.group(2))); return f"m{r2}{c2}"
    return None


def _map_name(n, f, ix):
    """Donor parameter name -> target parameter name after symmetry f."""
    m = re.fullmatch(r"center(\d)(\d)(sus)?\.(.+)", n)
    if m:
        r2, c2 = f(int(m.group(1)), int(m.group(2))); return f"center{r2}{c2}{m.group(3) or ''}.{m.group(4)}"
    m = re.fullmatch(r"boundary(\d)(\d)([a-z]*)\.(.+)", n)                  # includes the readout beamsplitter (bhbs)
    if m:
        r2, c2 = f(int(m.group(1)), int(m.group(2))); return f"boundary{r2}{c2}{m.group(3)}.{m.group(4)}"
    m = re.fullmatch(r"(m[lrtb]?\d\d)(sus)?\.(reflectivity|tuning|mass)", n)
    if m:
        cm = _comp_map(m.group(1), f); return None if cm is None else f"{cm}{m.group(2) or ''}.{m.group(3)}"
    m = re.fullmatch(r"(m[lrtb]?\d\d)_(m[lrtb]?\d\d)\.length", n)
    if m:
        a, b_ = _comp_map(m.group(1), f), _comp_map(m.group(2), f)
        for cand in (f"{a}_{b_}.length", f"{b_}_{a}.length"):
            if cand in ix:
                return cand
        return None
    m = re.fullmatch(r"tie:m[lrtb](\d)(\d)_m[lrtb](\d)(\d)", n)
    if m:
        p, q = (int(m.group(1)), int(m.group(2))), (int(m.group(3)), int(m.group(4)))
        return _gap_tie(f(*p), f(*q))
    return None


@jax.jit
def _ft_step(g, m, v, H, t, lr, delta):
    """Full-matrix preconditioned step with Adam-grafted step size."""
    b1, b2 = 0.9, 0.999
    m2 = b1 * m + (1 - b1) * g; v2 = b2 * v + (1 - b2) * g ** 2
    H2 = b2 * H + (1 - b2) * jnp.einsum('bi,bj->bij', g, g)
    tc = jnp.maximum(t, 1)
    mh = m2 / (1 - b1 ** tc)[:, None]; vh = v2 / (1 - b2 ** tc)[:, None]; Hh = H2 / (1 - b2 ** tc)[:, None, None]
    I = jnp.eye(g.shape[1], dtype=g.dtype)
    ridge = jnp.maximum(delta * jnp.trace(Hh, axis1=1, axis2=2) / g.shape[1], 1e-12)
    w, V = jnp.linalg.eigh(Hh + ridge[:, None, None] * I); w = jnp.maximum(w, ridge[:, None])
    d_fm = jnp.einsum('bij,bj,bkj,bk->bi', V, w ** -0.5, V, mh)
    d_ad = mh / (jnp.sqrt(vh) + 1e-8)
    sc = jnp.linalg.norm(d_ad, axis=1, keepdims=True) / (jnp.linalg.norm(d_fm, axis=1, keepdims=True) + 1e-30)
    return -lr[:, None] * sc * d_fm, m2, v2, H2


class WarmMultistartAdam(OptimizationAlgorithm):

    algorithm_str = "warm_multistart_adam"
    VERSION = "markV"
    N_KEEP = 2                                                          # Mark V: fills kept per donor and symmetry

    def __init__(self) -> None:
        pass

    # ---------- helpers ----------
    def _rand(self, obj):
        if self.unbounded:
            try:
                return np.asarray(obj.random_params_unbounded()).ravel()
            except Exception:
                self.unbounded = False
        return np.asarray(obj.random_params_bounded()).ravel()

    def _to_space(self, W, lo, hi):
        if not self.unbounded:
            eps = 1e-6 * (hi - lo)
            return np.clip(W, lo + eps, hi - eps)
        t = np.clip((W - lo) / (hi - lo), 1e-7, 1 - 1e-7)          # same conversion as the Mark II experiments
        return np.log(t / (1 - t))

    def _time_left(self, obj):
        try:
            v = obj.time_left
            return 1e9 if v is None else float(v)
        except Exception:
            return 1e9

    def _eval(self, obj, P):
        """One vmap call on exactly self.batch points; updates the global best."""
        l, g, aux = obj.vmap_value_and_grad_aux(P)
        l = np.asarray(l, dtype=np.float64).ravel(); g = np.asarray(g, dtype=np.float64)
        f = np.asarray(aux["is_feasible"]).ravel().astype(bool)
        ok = f & np.isfinite(l)
        if ok.any():
            k = int(np.argmin(np.where(ok, l, np.inf)))
            if l[k] < self.best:
                self.best, self.best_x = float(l[k]), np.array(P[k], dtype=np.float64, copy=True)
        return l, g, f

    # ---------- candidates: top designs x 8 symmetries x fills (built before logging from public context only) ----------
    def _candidates(self, obj, n_designs, n_fill):
        prob = find_problem(obj)
        if prob is None:
            raise RuntimeError("NO_PROBLEM")
        TS = prob.topology_string
        names = [pname(k) for k in prob.optimization_pairs]; ix = {n: i for i, n in enumerate(names)}
        D = len(names)
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "l2d_bank_f64.npz")
        b = np.load(path, allow_pickle=False)
        topos, losses, offs, lens, flat = b["topos"], b["losses"], b["offs"], b["lens"], b["flat"]
        top = np.argsort(np.where(np.isfinite(losses), losses, np.inf))[:n_designs]
        lo, hi = np.asarray(obj.bounds)
        fills = np.asarray(obj.random_params_bounded(max(2, len(top) * len(_SYM) * n_fill))).reshape(-1, D)
        per_fill = [[] for _ in range(n_fill)]
        q = 0
        for i in top:
            nm = layout(str(topos[i])); vals = flat[offs[i]: offs[i] + lens[i]]
            for sname, f in _SYM:
                base = np.full(D, np.nan)
                for n, v in zip(nm, vals):
                    t = _map_name(n, f, ix)
                    if t is not None and t in ix:
                        base[ix[t]] = v
                miss = np.isnan(base)
                for k in range(n_fill):
                    w = base.copy(); w[miss] = fills[q % len(fills)][miss]; q += 1
                    per_fill[k].append((self._to_space(w[None], lo, hi)[0], f"{topos[i]}|{sname}|f{k + 1}"))
        cands = [c for lst in per_fill[:self.N_KEEP] for c in lst]   # Mark V: only the first two fills (all first fills, then all second fills)
        return cands, TS

    # ---------- main algorithm ----------
    def optimize(self, objective, init_params=None, random_seed=None, n_designs=16, n_fill=3,
                 r1=250, keep1=48, r2=500, keep2=8, r3=1500, r1_share=0.72, debug=False, **kw):
        obj = objective
        self.status, self.log = [], []
        self.best, self.best_x = np.inf, None
        self.unbounded = True
        try:
            self.prepare(obj, unbounded=True, random_seed=random_seed)
        except Exception as ex:
            self.unbounded = False
            self.status.append(f"PREPARE_FAIL:{type(ex).__name__}")
            try:
                self.prepare(obj, unbounded=False, random_seed=random_seed)
            except Exception:
                self.status.append("PREPARE_NONE")
        # warmup before logging (not counted)
        self.batch = 8
        for B in (8, 4, 2, 1):
            try:
                obj.warmup_vmap_value_and_grad_aux(batch_size=B)
                self.batch = B
                break
            except Exception:
                continue
        B = self.batch
        # candidates before logging: public context + random parameters only (allowed)
        try:
            cands, TS = self._candidates(obj, n_designs, n_fill)
            self.status.append(f"cands{len(cands)}")
        except Exception as ex:
            self.status.append(f"CANDS_FAIL:{type(ex).__name__}")
            cands = []
        obj.start_logging()
        t_begin = time.time()
        if not cands:
            cands = [(self._rand(obj), "random") for _ in range(8 * B)]
        D = len(cands[0][0])
        lo, hi = np.asarray(obj.bounds)
        names = None
        try:
            names = [pname(k) for k in obj.optimization_pairs]
        except Exception:
            pass
        isph = np.array([n.endswith(".tuning") or n.endswith(".angle") for n in names]) if names else np.zeros(D, bool)
        ST = [dict(P=np.array(z, dtype=np.float64), m=np.zeros(D), v=np.zeros(D), H=np.zeros((D, D)), t=0, best=np.inf, bestP=np.array(z, dtype=np.float64)) for z, _ in cands]
        labels = [lb for _, lb in cands]
        margin = min(20.0, 0.05 * max(self._time_left(obj), 1.0))      # stop slightly before the end
        self._t_step = None

        def out_of_time():
            return bool(getattr(obj, "budget_exceeded", False)) or self._time_left(obj) < margin

        def advance(idx, target):
            for c0 in range(0, len(idx), B):
                if out_of_time():
                    return
                blk = list(idx[c0:c0 + B]); nb = len(blk); blkB = blk + [blk[-1]] * (B - nb)
                P = np.stack([ST[j]["P"] for j in blkB]); m = np.stack([ST[j]["m"] for j in blkB]); v = np.stack([ST[j]["v"] for j in blkB])
                H = np.stack([ST[j]["H"] for j in blkB]); t = np.array([ST[j]["t"] for j in blkB])
                best = np.array([ST[j]["best"] for j in blkB]); bestP = np.stack([ST[j]["bestP"] for j in blkB])
                ts = time.time(); n0 = int(t[0])
                while t[0] < target and not out_of_time():
                    try:
                        l, g, f = self._eval(obj, P)
                    except Exception as ex:
                        self.status.append(f"EVAL_FAIL:{type(ex).__name__}"); break
                    imp = f & np.isfinite(l) & (l < best); best = np.where(imp, l, best); bestP[imp] = P[imp]
                    age = int(t[0])
                    lr = 0.1 if age < 700 else (0.03 if age < 1100 else 0.01)
                    ph = lr                                                     # Mark IV: phases use the same lr as the rest
                    g = np.where(np.isfinite(g), g, 0.0); g = g * np.minimum(1.0, 1.0 / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-30)); t = t + 1
                    u, m, v, H = _ft_step(jnp.asarray(g), jnp.asarray(m), jnp.asarray(v), jnp.asarray(H), jnp.asarray(t), jnp.asarray(np.full(B, lr)), 1e-8)
                    m, v, H = np.array(m), np.array(v), np.array(H); u = np.array(u); u[:, isph] *= ph / lr; P = P + u
                done = int(t[0]) - n0
                if done > 20 and self._t_step is None:
                    self._t_step = (time.time() - ts) / done
                for r, j in enumerate(blk):
                    ST[j].update(P=P[r].copy(), m=m[r].copy(), v=v[r].copy(), H=H[r].copy(), t=int(t[r]), best=float(best[r]), bestP=bestP[r].copy())

        # round 1: one block first to measure speed, then trim the list so round 1 fits in r1_share of the budget
        alive = list(range(len(ST)))
        advance(alive[:B], r1)
        if self._t_step is not None:
            left = self._time_left(obj)
            cost_rest = (keep1 * (r2 - r1) + keep2 * (r3 - r2)) / B * self._t_step
            n_fit = int((r1_share * left - cost_rest) / (r1 * self._t_step / B)) + B
            if n_fit < len(alive):
                alive = alive[:max(B, n_fit)]
                self.status.append(f"trim{len(alive)}")
        advance(alive[B:], r1)
        self.log.append(("r1", len(alive), round(time.time() - t_begin)))
        for target, keep in ((r2, keep1), (r3, keep2)):
            alive = sorted(alive, key=lambda j: ST[j]["best"])[:keep]
            advance(alive, target)
            self.log.append((f"r{target}", len(alive), round(time.time() - t_begin)))
        # refine the finalists until the end, continuing each one with its own optimizer state (CONT)
        fin = sorted(alive, key=lambda j: ST[j]["best"])[:B]; finB = fin + [fin[-1]] * (B - len(fin))
        P = np.stack([ST[j]["P"] for j in finB]); best = np.array([ST[j]["best"] for j in finB]); bestP = np.stack([ST[j]["bestP"] for j in finB])
        m = np.stack([ST[j]["m"] for j in finB]); v = np.stack([ST[j]["v"] for j in finB]); H = np.stack([ST[j]["H"] for j in finB]); t = np.array([ST[j]["t"] for j in finB])
        LRr = np.full(B, 0.01); PHr = LRr.copy(); stall = np.zeros(B, int)          # Mark IV: phases use the same lr as the rest
        while not out_of_time():
            try:
                l, g, f = self._eval(obj, P)
            except Exception as ex:
                self.status.append(f"DIG_FAIL:{type(ex).__name__}"); break
            imp = f & np.isfinite(l) & (l < best - 1e-5); best = np.where(imp, l, best); bestP[imp] = P[imp]
            stall = np.where(imp, 0, stall + 1)
            dec = stall >= 150
            if dec.any():
                LRr = np.where(dec, np.maximum(LRr / 3, 0.001), LRr); PHr = LRr.copy(); stall[dec] = 0
            g = np.where(np.isfinite(g), g, 0.0); g = g * np.minimum(1.0, 1.0 / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-30)); t = t + 1
            u, m, v, H = _ft_step(jnp.asarray(g), jnp.asarray(m), jnp.asarray(v), jnp.asarray(H), jnp.asarray(t), jnp.asarray(LRr), 1e-8)
            m, v, H = np.array(m), np.array(v), np.array(H); u = np.array(u); u[:, isph] *= (PHr / LRr)[:, None]; P = P + u
        self.labels_final = [labels[j] for j in fin]
        return self.best_x
