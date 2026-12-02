#!/usr/bin/env python3
r"""support_reciprocity.py -- the support (deduplicated) team-contribution
measures

Notation: for team T let p_T = number of DISTINCT members that appear as the
sender of some event on T ("contributors"), k_T = |T|, and M_T = total number
of event INSTANCES on T (duplicates counted).  On the support hypergraph H*
(duplicates removed) the paper defines, summing over teams:

    R_any (H*) = (1/|E*|) Sum_T  p_T 1[p_T >= 2]
    R_part(H*) = (1/|E*|) Sum_T  p_T (p_T - 1) / (k_T - 1)
    R_all (H*) = (1/|E*|) Sum_T  p_T 1[p_T = k_T]

with |E*| = Sum_T p_T.  Equivalently, summing over DISTINCT hyperedges: each
of the p_T distinct (sender, T) edges contributes f(p_T) with
f in { 1[p>=2],  (p-1)/(k-1),  1[p=k] }.
"""
from __future__ import annotations

from collections import Counter, defaultdict

F = {
    "R_any":  lambda p, k: 1.0 if p >= 2 else 0.0,
    "R_part": lambda p, k: (p - 1) / (k - 1) if k > 1 else 0.0,
    "R_all":  lambda p, k: 1.0 if p == k else 0.0,
}
ALIAS = {"R_any": "s1", "R_part": "r2", "R_all": "r1"}


def team_stats(events, min_k=2):
    """{team: (M_T, p_T, k_T)} over teams with k >= min_k."""
    m = defaultdict(Counter)
    for s, R in events:
        m[frozenset({s}) | frozenset(R)][s] += 1
    return {T: (sum(c.values()), len(c), len(T))
            for T, c in m.items() if len(T) >= min_k}


def support_measures_team(events, min_k=2, weighting="M"):
    """Team-summation form.  weighting="M": event-weighted extension
    (identical to per-event summation).  weighting="p": the paper's
    support-hypergraph formula (= multi_reciprocity's *_support)."""
    if weighting not in ("M", "p"):
        raise ValueError("weighting must be 'M' or 'p'")
    st = team_stats(events, min_k)
    den = sum((M if weighting == "M" else p) for M, p, _ in st.values())
    out = {}
    for key, f in F.items():
        num = sum((M if weighting == "M" else p) * f(p, k)
                  for M, p, k in st.values())
        out[key] = num / den if den else 0.0
        out[ALIAS[key] + "_support_" + weighting] = out[key]
    out["denominator"] = den
    out["weighting"] = weighting
    return out


def support_measures_events(events, min_k=2):
    """Per-event-instance summation: each event contributes f(p_T) for its
    team.  Provably equal to support_measures_team(..., weighting="M")."""
    st = team_stats(events, min_k)
    team_of = {}
    for s, R in events:
        T = frozenset({s}) | frozenset(R)
        if T in st:
            team_of.setdefault(T, st[T])
    num = defaultdict(float)
    den = 0
    for s, R in events:
        T = frozenset({s}) | frozenset(R)
        if T not in st:
            continue
        _M, p, k = st[T]
        den += 1
        for key, f in F.items():
            num[key] += f(p, k)
    return {key: (num[key] / den if den else 0.0) for key in F} | {
        "denominator": den}


def support_measures_dedup_edges(events, min_k=2):
    """Per-DISTINCT-hyperedge summation (each distinct (s, T) contributes
    f(p_T)).  Provably equal to weighting="p"."""
    st = team_stats(events, min_k)
    seen = set()
    num = defaultdict(float)
    den = 0
    for s, R in events:
        T = frozenset({s}) | frozenset(R)
        if T not in st or (s, T) in seen:
            continue
        seen.add((s, T))
        _M, p, k = st[T]
        den += 1
        for key, f in F.items():
            num[key] += f(p, k)
    return {key: (num[key] / den if den else 0.0) for key in F} | {
        "denominator": den}
