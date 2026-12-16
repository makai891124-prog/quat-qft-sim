"""Run at repository root with project dependencies, Python >=3.10."""
from pathlib import Path
from math import comb
import json
import sys
root=Path(sys.argv[1] if len(sys.argv)>1 else ".").resolve()
sys.path.insert(0,str(root))
from exp_froberg import hilbert_experiment
d=hilbert_experiment()
assert d==json.loads((root/"results/froberg.json").read_text(encoding="utf8"))["hilbert"]
def ambient(n):
    return comb(n+3,3) if n>=0 else 0
for sample in d["cases"]:
    ds=sample["degrees"]
    # Convolve by multiplying the numerator as a subset sum.
    observed=sample["exact_Q_hilbert"]
    for degree,h in enumerate(observed):
        value=sum((-1)**mask.bit_count()*ambient(degree-sum(x for i,x in enumerate(ds) if mask>>i&1)) for mask in range(1<<len(ds)))
        assert h==max(value,0)
    print(ds,observed)
assert d["repeated_quadric_hilbert"]==[ambient(j)-ambient(j-2) for j in range(6)]
print("repeated",d["repeated_quadric_hilbert"])
