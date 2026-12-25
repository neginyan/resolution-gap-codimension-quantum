"""Family 5: wide-mixture families (the moments in wide_mixtures/moments.json are stored values, computed at sigma = 0.05 on a 2D grid):
ratios R2 = E|G2|^2 / h(J) and RV = E(V-1)^2 / h(J), h(J) = J (1 + ln(1/J)).   usage: python3 fam5_wide_mixtures.py IN.json OUT.json"""
import os, sys, json
from math import log
d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "wide_mixtures", "moments.json")))
rows = []
for r in d["rows"]:
    J = r["J"]; h = J * (1 + log(1 / J))
    rows.append({"family": r.get("family"), "P_variance": r.get("P_variance"), "J": J, "mu2": r["G2sq"], "XV": r["XV"],
                 "R2": r["G2sq"] / h, "RV": r["XV"] / h})
b = max(rows, key=lambda x: x["R2"])
out = {"rows": rows, "max_R2": b, "max_RV": max(rows, key=lambda x: x["RV"])}
print("wide-mixture families: %d states, max R2 %.4f (family %s, J %.3f), max RV %.4f" % (len(rows), b["R2"], b["family"], b["J"], out["max_RV"]["RV"]))
json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else os.devnull, "w"), indent=1)
