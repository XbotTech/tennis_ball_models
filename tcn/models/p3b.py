"""P3-B calibrated decoder. Intervals use inclusive frame indices at 30 fps.

The four numeric forests are part of the ONNX artifact. The feature order
matches the frozen training features (start/end, pair, final bounce).
"""

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks
from scipy.special import expit

THRESHOLDS = (0.6085171103477478, 0.669792890548706)
VOLLEY = 0.9490947425365448
CUT = -1.5

# Joint A_G calibration, ordered as (bounce, hit). Keep standalone P3-B intact.
JOINT_THRESHOLDS = (0.718, 0.732)
JOINT_VOLLEY = 0.84
JOINT_CUT = -1.175


class Forest:
    """Evaluate the exported numeric trees, without deserializing Python objects."""

    def __init__(self, data):
        self.bias, trees = data
        offsets = np.cumsum([0] + [len(t) for t in trees])
        self.roots = offsets[:-1]
        nodes = np.array([node for tree in trees for node in tree])
        self.feature = nodes[:, 0].astype(int)
        self.threshold = nodes[:, 1]
        self.children = (
            nodes[:, 2:4].astype(int) + np.repeat(self.roots, np.diff(offsets))[:, None]
        )
        self.leaf = nodes[:, 2] == 0
        self.value = nodes[:, 4]

    def decision_function(self, x):
        result = np.empty(len(x))
        for start in range(0, len(x), 2048):
            batch = x[start : start + 2048]
            row, node = np.indices((len(batch), len(self.roots)))
            node = self.roots[node]
            decision = np.full(len(batch), self.bias, dtype=float)
            for _ in range(32):
                terminal = self.leaf[node]
                if terminal.any():
                    np.add.at(decision, row[terminal], self.value[node[terminal]])
                    row, node = row[~terminal], node[~terminal]
                if not node.size:
                    break
                right = batch[row, self.feature[node]] > self.threshold[node]
                node = self.children[node, right.astype(int)]
            else:
                raise ValueError("Invalid P3-B tree depth")
            result[start : start + len(batch)] = decision
        return result


def logit(p):
    p = np.clip(p, 1.0e-5, 1.0 - 1.0e-5)
    return np.log(p / (1 - p))


def trajectories(points, size):
    """Never interpolate gaps for the network. Rectified points count as valid."""
    px = np.asarray(
        [p if p is not None else (np.nan, np.nan) for p in points], np.float32
    )
    valid = np.isfinite(px).all(1) & (px >= 0).all(1) & (px < size).all(1)
    x = np.zeros((len(points), 3), np.float32)
    x[valid, :2] = px[valid] / np.asarray(size, np.float32)
    x[valid, 2] = 1
    return x


def windows(session, x, starts):
    indices = np.minimum(np.asarray(starts)[:, None] + np.arange(256), len(x) - 1)
    scores = session.run(["scores"], {"xyv": x[indices]})[0]
    if scores.shape != (len(starts), 256, 6) or not np.isfinite(scores).all():
        raise ValueError("Invalid P3-B output")
    return scores


WEIGHT = np.minimum(np.arange(1, 257), np.arange(256, 0, -1)).astype(np.float32)[
    :, None
]


def predict(session, x, progress=None):
    """Continuous stride across the entire video, including its last full window."""
    last = max(0, len(x) - 256)
    starts = np.unique(np.r_[np.arange(0, last + 1, 16), last])
    out = np.zeros((len(x), 6), np.float32)
    norm = np.zeros((len(x), 1), np.float32)
    for i in range(0, len(starts), 32):
        batch = starts[i : i + 32]
        for t, s in zip(batch, windows(session, x, batch)):
            n = min(256, len(x) - t)
            out[t : t + n] += s[:n] * WEIGHT[:n]
            norm[t : t + n] += WEIGHT[:n]
        if progress:
            progress(i + len(batch), len(starts))
    return out / norm


def proposals(s, *, joint=False):
    q = s.copy()
    prior = maximum_filter1d(s[:, 5], 7)
    q[:, :2] = expit(logit(s[:, :2]) + 0.25 * logit(prior)[:, None].clip(-4, 2))
    masks = []
    for c, threshold in enumerate(JOINT_THRESHOLDS if joint else THRESHOLDS):
        values = q[:, c]
        peaks = find_peaks(np.r_[-np.inf, values, -np.inf], height=threshold)[0] - 1
        mask = np.zeros(len(s), bool)
        if c == 0:
            mask[peaks] = True
        else:
            for t in peaks[np.argsort(-values[peaks], kind="stable")]:
                if not mask[max(0, t - 2) : t + 3].any():
                    mask[t] = True
        masks.append(mask)
    return q, masks[0], masks[1]


def context(s, x, q, h, events):
    t = np.flatnonzero(events)
    H = h[t]
    N = len(t)
    u = s[:, 5]
    vis = x[:, 2]
    xy = x[:, :2]
    basic = np.column_stack(
        [
            H,
            q[t, :2],
            s[t, :2],
            H * s[t, 2],
            s[t, 3],
            u[t],
            q[t, :2].max(1),
            xy[t],
            vis[t],
        ]
    )
    feats = [basic]
    v = np.linalg.norm(np.diff(xy, axis=0), axis=-1) * vis[1:] * vis[:-1]
    v = np.r_[0, v]
    for sign in [-1, 1]:
        for a, b in [(1, 6), (6, 16), (16, 31), (31, 61), (61, 121)]:
            loc = (t[:, None] + sign * np.arange(a, b)).clip(0, len(u) - 1)
            z = u[loc]
            g = v[loc]
            feats.extend(
                [z.mean(1), z.min(1), z.max(1), vis[loc].mean(1), g.mean(1), g.max(1)]
            )
        for j in [1, 2, 3]:
            idx = np.arange(N) + sign * j
            ok = (idx >= 0) & (idx < N)
            idx = idx.clip(0, max(0, N - 1))
            lag = np.where(ok, sign * (t[idx] - t), 2000)
            feats.extend([np.minimum(lag, 181), basic[idx] * (lag <= 180)[:, None]])
    # Direction change, computed only from visible positions.
    for k in [2, 4, 8]:
        a = (t - k).clip(min=0)
        b = (t + k).clip(max=len(s) - 1)
        f = (vis[a] * vis[b] * vis[t])[:, None]
        l = (xy[t] - xy[a]) * f
        r = (xy[b] - xy[t]) * f
        feats.extend(
            [
                l,
                r,
                r - l,
                (r * l).sum(1)
                / (np.linalg.norm(l, axis=1) * np.linalg.norm(r, axis=1) + 1e-7),
            ]
        )
    X = np.column_stack(feats).astype("f")

    return t, H, X


def make(s, q, h, events):
    # e is the event list. No role features from frames that did not pass event detection.
    e = np.flatnonzero(events)
    n = len(s)
    H = h[e]
    u = s[:, 5]
    role = np.stack([np.where(H, s[e, 2], 0.0), s[e, 3]], 1)
    score = q[e, :2].max(1)
    basic = np.column_stack([H, q[e, :2], s[e, :2], role, u[e], score])
    feats = [basic]
    for sign in [-1, 1]:
        for a, b in [(1, 6), (6, 16), (16, 31), (31, 61), (61, 121)]:
            loc = e[:, None] + sign * np.arange(a, b)[None, :]
            v = u[loc.clip(0, n - 1)]
            feats.extend([v.mean(1), v.min(1), v.max(1)])
        for j in [1, 2, 3]:
            ind = np.arange(len(e)) + j * sign
            ok = (ind >= 0) & (ind < len(e))
            ind = ind.clip(0, max(0, len(e) - 1))
            gap = np.where(ok, sign * (e[ind] - e), 2000)
            feats.extend([np.minimum(gap, 181), basic[ind] * (gap <= 180)[:, None]])
    feat = np.column_stack(feats).astype("f")
    # Build ordered intervals after fusion, not limited to the 256-frame input.
    # Include singleton rallies. Cap only the count of intervening events.
    i = np.repeat(np.flatnonzero(H), 81)
    j = i + np.tile(np.arange(81), int(H.sum()))
    keep = j < len(e)
    i = i[keep]
    j = j[keep]
    a = e[i]
    b = e[j]
    width = b - a + 1

    def average(v, x, y):
        ps = np.r_[0.0, np.cumsum(v, dtype="d")]
        return (ps[y + 1] - ps[x]) / (y - x + 1)

    live = average(u, a, b)
    gap = np.r_[np.diff(e), 0]
    gap = np.where(np.arange(len(e)) == len(e) - 1, 0, gap)
    extras = np.column_stack(
        [
            width,
            j - i + 1,
            live,
            average((u < 0.5), a, b),
            average((u < 0.15), a, b),
            average(u * u, a, b),
            average(H, i, j),
            average(score, i, j),
            average(gap > 60, i, np.maximum(i, j - 1)),
            average(gap > 100, i, np.maximum(i, j - 1)),
        ]
    )
    extra = []
    for pr in [role[:, 0], role[:, 1], score, gap]:
        mx = np.zeros(len(i))
        tot = np.zeros(len(i))
        for step in range(0 if pr is gap else 1, min(81, len(e))):
            mask = j > i + step
            if not mask.any():
                break
            v = pr[i[mask] + step]
            mx[mask] = np.maximum(mx[mask], v)
            tot[mask] += v
        extra.extend([mx, tot])
    X = np.column_stack(
        [feat[i, :39], feat[j, :39], feat[j, 39:69], extras, *extra]
    ).astype("f")
    return dict(
        e=e,
        H=H,
        i=i,
        j=j,
        ab=np.stack([a, b], 1),
        feat=feat,
        X=X,
        role=role,
        score=score,
        live=live,
    )


def apply_models(d, models):
    f = d["feat"]
    X = d["X"]

    def predict(m, x):
        return m.decision_function(x) if len(x) else np.empty(0)

    # Suppress unusable start logits at bounce-only frames.
    d["node"] = np.column_stack([predict(m, f) for m in models[:2]]).clip(-8, 8)
    d["node"][~d["H"], 0] = -20
    d["pair"] = predict(models[2], X).clip(-10, 8)
    d.pop("X")
    d.pop("feat")
    i = d["i"]
    j = d["j"]
    d["orig"] = logit(d["role"]).clip(-8, 8)
    d["sum_node"] = d["node"][i, 0] + d["node"][j, 1]
    d["sum_orig"] = d["orig"][i, 0] + d["orig"][j, 1]
    d["prior"] = logit(d["score"]).clip(-5, 4)[i] + logit(d["score"]).clip(-5, 4)[j]
    d["inside"] = (d["live"] - 0.5) * np.sqrt(
        np.minimum(256, d["ab"][:, 1] - d["ab"][:, 0] + 1)
    )
    order = np.argsort(j, kind="stable")
    d["order"] = order
    d["prev"] = {
        gap: np.searchsorted(d["ab"][order, 1], d["ab"][order, 0] - gap, side="right")
        for gap in (5,)
    }
    return d


def prepare_one(s, x, models, q, h, events):
    d = apply_models(make(s, q, h, events), models)
    # A terminal-bounce comparison is a score for an endpoint, independent of its start.
    t, H, X = context(s, x, q, h, events)
    ix = np.flatnonzero(~H)
    rank = np.zeros(len(t))
    den = np.zeros(len(t))
    if len(ix) > 1:
        a = np.concatenate([ix[:-j] for j in (1, 2, 3)])
        b = np.concatenate([ix[j:] for j in (1, 2, 3)])
        flag = t[b] - t[a] <= 240
        a = a[flag]
        b = b[flag]
        if len(a):
            model = models[3]
            v = X[a] - X[b]
            val = 0.5 * (model.decision_function(v) - model.decision_function(-v))
            grid = np.rint(
                t[a, None] + (t[b] - t[a])[:, None] * np.linspace(0, 1, 15)
            ).astype(int)
            weight = (0.1 + 0.9 * s[grid, 5].min(1)) * np.exp(-(t[b] - t[a]) / 180.0)
            for idx, sign in [(a, 1), (b, -1)]:
                np.add.at(rank, idx, sign * weight * val.clip(-3, 3))
                np.add.at(den, idx, weight)
    d["rank"] = (rank / (0.35 + den))[d["j"]]

    return d


def select(d, min_start=0, *, joint=False):
    """Maximum-score disjoint intervals, with at least five frames between endpoints."""
    cut = JOINT_CUT if joint else CUT
    score = (
        d["sum_node"]
        + d["pair"]
        + 0.5 * d["sum_orig"]
        + 0.25 * d["inside"]
        + 0.25 * d["rank"]
    )
    score[d["ab"][:, 0] < min_start] = -np.inf
    order = d["order"]
    prev = d["prev"][5]
    best = np.zeros(len(order) + 1)
    for j, k in enumerate(order):
        best[j + 1] = max(best[j], best[prev[j]] + score[k] - cut)
    chosen = []
    j = len(order)
    while j:
        if best[j] > best[j - 1]:
            chosen.append(d["ab"][order[j - 1]].tolist())
            j = prev[j - 1]
        else:
            j -= 1
    return chosen[::-1]


def decode(s, x, models, masks=None, min_start=0, *, joint=False):
    q, bounce, hit = proposals(s, joint=joint) if masks is None else masks
    rallies = (
        select(prepare_one(s, x, models, q, hit, bounce | hit), min_start, joint=joint)
        if hit.any()
        else []
    )
    events = []
    for a, b in rallies:
        for t in np.flatnonzero((hit | bounce)[a : b + 1]) + a:
            i = int(t)
            common = dict(frame_index=i, p3_start=a, p3_end=b)
            if hit[t]:
                events.append(
                    dict(
                        common,
                        event="hit",
                        score=float(q[t, 1]),
                        volley_score=float(s[t, 4]),
                        is_volley=bool(s[t, 4] >= (JOINT_VOLLEY if joint else VOLLEY)),
                    )
                )
            if bounce[t]:
                events.append(dict(common, event="bounce", score=float(q[t, 0])))
    if joint:
        events = suppress_duplicate_events(events, rallies, radius=10)
    return q[:, :2], events


def suppress_duplicate_events(events, rallies, radius):
    """Keep endpoints and distinct shots, even at a short interval."""
    keep = set()
    for j in sorted(range(len(events)), key=lambda k: -events[k]["score"]):
        event = events[j]
        t = event["frame_index"]
        left, right = event["p3_start"], event["p3_end"]
        if t in (left, right):
            keep.add(j)
            continue

        def conflict(k):
            other = events[k]
            u = other["frame_index"]
            if other["p3_start"] != left or other["event"] != event["event"]:
                return False
            if abs(u - t) > radius:
                return False
            return not any(
                middle["event"] != event["event"]
                and min(u, t) < middle["frame_index"] < max(u, t)
                for middle in events[min(k, j):max(k, j) + 1]
            )

        nearby = range(max(0, j - 2 * radius), min(len(events), j + 2 * radius + 1))
        if not any(conflict(k) for k in nearby if k in keep):
            keep.add(j)
    out = [e for j, e in enumerate(events) if j in keep]
    assert set(map(tuple, rallies)) == {(e["p3_start"], e["p3_end"]) for e in out}
    return out
