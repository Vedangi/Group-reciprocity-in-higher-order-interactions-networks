#!/usr/bin/env python3
"""multi_beta.py -- projection-fixed exponential model over single-sender
"""
from __future__ import annotations

import math
import os
import sys
from collections import defaultdict

import numpy as np

# HERE = os.path.dirname(os.path.abspath(__file__))
# sys.path.insert(0, HERE)

# import multi_reciprocity as MR


# ------------------------------------------------------------------ statistic
def _w(team):
    return 2.0 / (len(team) - 1)


def _phi_team(team, cnt, stat):
    m = list(cnt.values())
    if stat == "pairs":
        return float(sum(a * b for i, a in enumerate(m) for b in m[i + 1:]))
    if stat == "r2M":
        # M-weighted support partial credit: M_T (q_T - 1)/(k_T - 1), with
        # q_T the number of distinct senders of team T and M_T its multiplicity
        # (Phi = |E| * R_part^M; equals the support R_part on duplicate-free states)
        return sum(m) * (len(m) - 1) / (len(team) - 1)
    return _w(team) * sum(min(a, b) for i, a in enumerate(m) for b in m[i + 1:])


def _dphi_change(tsc, team, s, delta, stat):
    """Apply m_{team,s} += delta (delta = +1/-1) to tsc and return dPhi."""
    d = tsc[team]
    c_old = d.get(s, 0)
    c_new = c_old + delta
    if stat == "pairs":
        others = sum(v for t, v in d.items() if t != s)
        dphi = float(delta * others)
    elif stat == "r2M":
        M, q = sum(d.values()), len(d)
        q_new = q + (1 if c_old == 0 else 0) - (1 if c_new == 0 else 0)
        dphi = ((M + delta) * (q_new - 1) - M * (q - 1)) / (len(team) - 1)
    else:
        if delta == +1:
            dphi = _w(team) * sum(1 for t, v in d.items()
                                  if t != s and v >= c_new)
        else:
            dphi = -_w(team) * sum(1 for t, v in d.items()
                                   if t != s and v >= c_old)
    if c_new <= 0:
        d.pop(s, None)
        if not d:
            del tsc[team]
    else:
        d[s] = c_new
    return dphi


def _mult_change(d, key, delta):
    """Apply m_key += delta to the multiplicity dict d and return
    log( (new m_key)! / (old m_key)! )."""
    c = d.get(key, 0)
    if delta == +1:
        d[key] = c + 1
        return math.log(c + 1.0)
    if c <= 1:
        d.pop(key, None)
    else:
        d[key] = c - 1
    return -math.log(float(c))


def _logW(mlt):
    """log W(H) = Sum_{s,e} log m_{s,e}!  (W = 1 / #labelled representations,
    up to a state-independent constant)."""
    return sum(math.lgamma(c + 1.0) for d in mlt.values() for c in d.values())


def _build_state(events, stat):
    evs = defaultdict(list)
    tsc = defaultdict(dict)
    mlt = defaultdict(dict)          # sender -> {frozenset(recipients): mult}
    for s, R in events:
        s = int(s)
        recs = set(int(x) for x in R)
        evs[s].append(recs)
        T = frozenset(recs | {s})
        tsc[T][s] = tsc[T].get(s, 0) + 1
        key = frozenset(recs)
        mlt[s][key] = mlt[s].get(key, 0) + 1
    Phi = sum(_phi_team(T, d, stat) for T, d in tsc.items())
    return evs, tsc, Phi, mlt


def _apply_switch(evs, tsc, s, i, j, a, b, stat, mlt=None):
    """Swap recipient a (event i) <-> b (event j) for sender s.
    Returns (dPhi, dLogW).  dLogW is log W(new)/W(old) with
    W(H) = Prod_{s,e} m_{s,e}!; it is 0.0 when mlt is None (labelled base
    measure).  Inverse: _apply_switch(..., b, a, stat, mlt)."""
    Ei, Ej = evs[s][i], evs[s][j]
    Ti_old = frozenset(Ei | {s}); Tj_old = frozenset(Ej | {s})
    dlw = 0.0
    if mlt is not None:
        d = mlt[s]
        dlw += _mult_change(d, frozenset(Ei), -1)
        dlw += _mult_change(d, frozenset(Ej), -1)
    Ei.discard(a); Ei.add(b)
    Ej.discard(b); Ej.add(a)
    Ti_new = frozenset(Ei | {s}); Tj_new = frozenset(Ej | {s})
    if mlt is not None:
        d = mlt[s]
        dlw += _mult_change(d, frozenset(Ei), +1)
        dlw += _mult_change(d, frozenset(Ej), +1)
    dphi = (_dphi_change(tsc, Ti_old, s, -1, stat)
            + _dphi_change(tsc, Ti_new, s, +1, stat)
            + _dphi_change(tsc, Tj_old, s, -1, stat)
            + _dphi_change(tsc, Tj_new, s, +1, stat))
    return dphi, dlw


# ------------------------------------------------------------------- sampler
def tilt_sample(events, theta, n_steps=None, sweep_multiplier=20, seed=0,
                stat="r2", return_stats=False, base="labelled"):
    """Metropolis sample from P_theta(H) ~ exp(theta * Phi(H)).  Returns
    (events, Phi[, stats]).

    base="labelled"   : uniform (at theta=0) over EVENT-LABELLED regroupings,
                        i.e. over fillings of each sender's fixed-size event
                        slots.  An unlabelled multi-hypergraph H then carries
                        weight proportional to its number of labelled
                        representations, 1/Prod_{s,e} m_{s,e}!, so states with
                        repeated hyperedges are DOWN-weighted.
    base="unlabelled" : uniform over distinct multi-hypergraphs.  Obtained by
                        targeting exp(theta*Phi) * Prod m! on the labelled
                        space, i.e. the extra Metropolis factor
                        Prod m_new! / Prod m_old!  (the same factorial
                        reweighting DiNgHy uses for its edge-unordered space).
    """
    if stat not in ("r2", "pairs", "r2M"):
        raise ValueError("stat must be 'r2', 'pairs' or 'r2M'")
    if base not in ("labelled", "unlabelled"):
        raise ValueError("base must be 'labelled' or 'unlabelled'")
    rng = np.random.default_rng(seed)
    evs, tsc, Phi, mlt = _build_state(events, stat)
    if base == "labelled":
        mlt = None
    swap = [s for s, e in evs.items() if len(e) >= 2]
    tokens = sum(len(x) for e in evs.values() for x in e)
    if n_steps is None:
        n_steps = sweep_multiplier * tokens
    n_acc = n_prop = n_id = 0
    if swap:
        for _ in range(n_steps):
            s = swap[rng.integers(len(swap))]
            lst = evs[s]
            m = len(lst)
            i = int(rng.integers(m)); j = int(rng.integers(m))
            if i == j:
                continue
            A = list(lst[i] - lst[j]); B = list(lst[j] - lst[i])
            if not A or not B:
                continue
            if len(A) == 1 and len(B) == 1:      # exchanges the two events: no-op
                n_id += 1
                continue
            a = A[rng.integers(len(A))]; b = B[rng.integers(len(B))]
            n_prop += 1
            dPhi, dLogW = _apply_switch(evs, tsc, s, i, j, a, b, stat, mlt)
            arg = theta * dPhi + dLogW
            if arg >= 0 or rng.random() < math.exp(arg):
                Phi += dPhi
                n_acc += 1
            else:
                _apply_switch(evs, tsc, s, i, j, b, a, stat, mlt)
    out = [(s, sorted(e)) for s, lst in evs.items() for e in lst]
    stats = {"n_steps": n_steps, "n_proposed": n_prop, "n_accepted": n_acc,
             "n_identity": n_id, "base": base,
             "accept_rate": n_acc / n_prop if n_prop else float("nan"),
             "move_rate": n_acc / n_steps if n_steps else float("nan")}
    return (out, Phi, stats) if return_stats else (out, Phi)


def proj_sig(events):
    w = defaultdict(int)
    for s, R in events:
        for r in R:
            w[(int(s), int(r))] += 1
    return tuple(sorted(w.items()))
