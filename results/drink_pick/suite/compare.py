import glob, xml.etree.ElementTree as ET
def load(paths):
    out = {}
    for p in paths:
        try:
            root = ET.parse(p).getroot()
        except Exception as e:
            print("unreadable", p, e); continue
        for tc in root.iter("testcase"):
            k = f"{tc.get('classname')}::{tc.get('name')}"
            st = "pass"
            for child in tc:
                if child.tag in ("failure", "error"): st = child.tag
                elif child.tag == "skipped": st = "skip"
            if out.get(k) in ("failure", "error") and st == "pass":
                continue  # (a teardown error recorded on top of a pass)
            out[k] = st if out.get(k) is None or st != "pass" else out[k]
    return out
b = load(glob.glob("/tmp/suite2/before_[0134].xml") + glob.glob("/tmp/suite2/before_c2/*.xml"))
a = load(glob.glob("/tmp/suite2/after_[0134].xml") + glob.glob("/tmp/suite2/after_c2/*.xml"))
from collections import Counter
print("before", sum(1 for v in b.values()), Counter(b.values()))
print("after ", sum(1 for v in a.values()), Counter(a.values()))
worse = sorted(k for k in b if b[k] == "pass" and a.get(k) not in ("pass", None))
gone = sorted(k for k in b if b[k] == "pass" and k not in a)
better = sorted(k for k in a if a[k] == "pass" and b.get(k) in ("failure", "error"))
new = sorted(k for k in a if k not in b)
print("passed before, not after:", worse)
print("passed before, missing after:", gone[:20], len(gone))
print("better:", better)
print("new tests:", [(k, a[k]) for k in new])
