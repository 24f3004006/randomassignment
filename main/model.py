"""MERIDIAN LOGISTICS assignment model, instance FG-02B8DFABB2.
Solver: SciPy MILP using the HiGHS mixed-integer optimizer.
Jobs J1..J18; packing lines M1..M6.
"""
import json
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

INSTANCE = "FG-02B8DFABB2"
JOBS = [f"J{i}" for i in range(1, 19)]
LINES = [f"M{i}" for i in range(1, 7)]
COST = np.array([
 [12,8,2,9,11,12], [8,12,8,3,9,13], [12,13,9,11,1,8],
 [8,7,10,3,8,11], [11,9,13,9,3,7], [10,9,2,8,8,9],
 [2,13,7,10,10,9], [13,1,9,8,7,7], [10,8,8,2,9,7],
 [2,8,9,12,7,12], [11,8,11,8,3,8], [13,13,11,10,13,1],
 [12,12,1,13,11,12], [10,1,12,9,13,13], [8,1,10,12,8,13],
 [9,1,11,11,9,7], [12,1,8,9,11,2], [3,7,13,11,12,11]
], dtype=float)
# Section G waives Section F: J14 is eligible for M2 as listed in Section B.
ELIGIBLE = {
 1:[1,3,4,5], 2:[3,4,5,6], 3:[4,5], 4:[2,3,4,5],
 5:[1,4,5,6], 6:[1,3,5], 7:[1,2,6], 8:[2,4,5,6],
 9:[1,3,4,5], 10:[1,2], 11:[2,4,5], 12:[1,6],
 13:[2,3,4,5], 14:[2,3,5,6], 15:[1,2,3,6], 16:[2,3,5,6],
 17:[1,2,6], 18:[1,2]
}
CONFLICTS = [(17,2),(10,2),(10,12),(12,5),(6,8)]
# (higher-priority job, lower-priority job); line numbers are M1=1,...,M6=6.
PRECEDENCE = [(7,12),(9,11),(14,13),(6,11)]
N = len(JOBS) * len(LINES)
def ix(j, m): return (j-1)*6 + (m-1)
rows, lower, upper = [], [], []
def add(coeff, lo=-np.inf, hi=np.inf):
    rows.append(coeff); lower.append(lo); upper.append(hi)
# Every job is assigned exactly once.
for j in range(1, 19):
    a=np.zeros(N)
    for m in range(1, 7): a[ix(j,m)] = 1
    add(a, 1, 1)
# Each line has at most four jobs.
for m in range(1, 7):
    a=np.zeros(N)
    for j in range(1, 19): a[ix(j,m)] = 1
    add(a, hi=4)
# Section E2: M1 has exactly three jobs.
a=np.zeros(N)
for j in range(1, 19): a[ix(j,1)] = 1
add(a, 3, 3)
# Eligibility: forbidden job-line variables are fixed to zero.
for j in range(1, 19):
    for m in range(1, 7):
        if m not in ELIGIBLE[j]:
            a=np.zeros(N); a[ix(j,m)] = 1; add(a, 0, 0)
# Separation constraints: conflicting jobs cannot share a line.
for j,k in CONFLICTS:
    for m in range(1, 7):
        a=np.zeros(N); a[ix(j,m)] = 1; a[ix(k,m)] = 1
        add(a, hi=1)
# Tier precedence: line(higher) + 1 <= line(lower).
for j,k in PRECEDENCE:
    a=np.zeros(N)
    for m in range(1, 7):
        a[ix(j,m)] += m
        a[ix(k,m)] -= m
    add(a, hi=-1)
A=np.asarray(rows)
result=milp(COST.ravel(), integrality=np.ones(N),
            bounds=Bounds(np.zeros(N), np.ones(N)),
            constraints=LinearConstraint(A, np.asarray(lower), np.asarray(upper)),
            options={"disp": False})
if not result.success:
    raise RuntimeError(f"HiGHS failed: {result.message}")
chosen=result.x.reshape((18,6)).argmax(axis=1)
assignment={JOBS[i]:LINES[int(chosen[i])] for i in range(18)}
objective=int(round(sum(COST[i, chosen[i]] for i in range(18))))
assert objective <= 34
assert sum(v == "M1" for v in assignment.values()) == 3
print(json.dumps({"instance": INSTANCE, "assignment": assignment,
                  "objective": objective, "solver": "HiGHS"}, indent=2))
