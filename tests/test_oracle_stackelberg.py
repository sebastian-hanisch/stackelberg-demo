"""Orakel (anderer Rechenweg): Stackelberg-Wert UND das gemeldete Ergebnis (Führerkosten, Gesamtsumme) gegen eine Vollaufzählung aus der Definition, auch mit ganzzahligen Parametern
(viele Gleichstände). Bei Gleichstand im Ziel darf das Ergebnis nicht von der Zustandsnummer abhängen: optimistisch zählt die kleinere, pessimistisch die größere andere Größe
(eigennützig: Gesamtsumme; Gemeinwohl: Führerkosten). Auf dem alten Code (erster Index bei Gleichstand) schlägt der Test fehl."""

import itertools

import numpy as np
import pytest

import sk_gates as G
import sk_stackelberg as S

EPS = 1e-9


def _cost(inst, s, i):
    load = sum(inst.w[j] for j in range(inst.n) if s[j] == s[i])
    return inst.a[s[i]] + inst.b[s[i]] * load


def _brute(inst, leaders, objective, selection):
    """(Zielwert, Ergebnis (Führerkosten, Gesamtsumme) nach der Gleichstandsregel) direkt aus der Definition."""
    n, m = inst.n, inst.m
    followers = [i for i in range(n) if i not in leaders]
    sign = 1.0 if selection == "optimistic" else -1.0
    per_commit = []
    for sl in itertools.product(range(m), repeat=len(leaders)):
        outs = []
        for sf in itertools.product(range(m), repeat=len(followers)):
            s = [0] * n
            for p, i in enumerate(leaders):
                s[i] = sl[p]
            for p, i in enumerate(followers):
                s[i] = sf[p]
            if all(_cost(inst, s, i) <= min(_cost(inst, s[:i] + [h] + s[i + 1:], i) for h in range(m)) + EPS for i in followers):
                lc, so = sum(_cost(inst, s, i) for i in leaders), sum(_cost(inst, s, i) for i in range(n))
                outs.append((lc if (objective == "own" and leaders) else so, lc if objective == "social" else so, lc, so))
        if not outs:
            continue
        v = min(o[0] for o in outs) if selection == "optimistic" else max(o[0] for o in outs)
        tied = [o for o in outs if abs(o[0] - v) <= EPS]
        per_commit.append(min(tied, key=lambda o: sign * o[1]))
    best = min(o[0] for o in per_commit)
    pick = min((o for o in per_commit if o[0] <= best + EPS), key=lambda o: sign * o[1])
    return pick[0], pick[2], pick[3]


def test_ties_do_not_depend_on_state_order_and_outcome_matches_the_enumeration():
    rng = np.random.default_rng(77)
    checked = 0
    for k in range(40):
        n, m = int(rng.integers(2, 6)), int(rng.integers(2, 4))
        inst = G.generate(n, m, "mixed" if k % 3 else "uniform", int(rng.integers(1, 10 ** 6)))
        if k % 2:
            inst = G.Instance(rng.integers(0, 6, m).astype(float), rng.integers(1, 4, m).astype(float), inst.w, 0)
        st = S.States(inst)
        leaders = S.leaders_by_rule(inst, int(rng.integers(0, n + 1)), ["largest", "smallest", "index"][k % 3])
        for objective in ("own", "social"):
            for selection in ("optimistic", "pessimistic"):
                goal, lc, so = _brute(inst, leaders, objective, selection)
                res = S.solve(st, leaders, objective, selection)
                assert res["goal"] == pytest.approx(goal, abs=1e-9)
                assert res["leader_cost"] == pytest.approx(lc, abs=1e-9) and res["social"] == pytest.approx(so, abs=1e-9)
                checked += 1
    assert checked == 160
