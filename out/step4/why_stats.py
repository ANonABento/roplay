"""Why grip candidates fail (tried*.log notes), grouped."""
import collections
import re
import sys

c = collections.Counter()
for f in sys.argv[1:]:
    for line in open(f):
        if not line.startswith("     "):
            continue
        s = line.strip()
        s = re.sub(r"^[rl]:[^:]*: ", "", s)
        s = re.sub(r"-?\d+(\.\d+)? ?(mm|deg|m)\b", "N \\2", s)
        s = re.sub(r"waypoint \d", "waypoint K", s)
        c[s[:100]] += 1
for k, v in c.most_common(40):
    print(f"{v:4d} {k}")
