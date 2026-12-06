import glob
import xml.etree.ElementTree as ET

f = sorted(glob.glob("data/twin/g2/**/g2.urdf", recursive=True))
print(f)
t = ET.parse(f[-1]).getroot()
for j in t.findall("joint"):
    n = j.get("name")
    if j.get("type") != "fixed" or "arm_r" in n or "body" in n:
        if "arm_l" in n or "gripper_l" in n:
            continue
        print(n, j.get("type"), j.find("parent").get("link"), "->", j.find("child").get("link"),
              "mimic" if j.find("mimic") is not None else "")
