"""A0 check: table height + the item between the arms, from one head depth frame of a twin_snapshot folder
(robot facts only: profile mounts + FK). Compare with the folder's truth.yaml.  usage: scene_check.py <snapshot dir>"""
import json,sys,numpy as np
from pathlib import Path
from roplay.embodiment import load_profile
from roplay.perception.camera import CameraGeometry, depth_points, project
from roplay.perception.lidar import base_link_height
from roplay.robot.interface import CameraFrame
from roplay.sim.g2_model import load_model
S=Path(sys.argv[1]); P=load_profile("agibot_g2_omnipicker"); m=load_model().compile()
meta=json.load(open(S/"views_meta.json")); J=meta["joints"]
geo=CameraGeometry(P,m); c=P.cameras["head_depth"]
D=np.load(S/"head_depth.npy")
f=CameraFrame("head_depth",0,D,tuple(c.intrinsics),depth_scale_m=0.001,joints=J)
T=geo.pose("head_depth",J); pts=depth_points(f,T,stride=2,max_range=2.5)
hb=base_link_height(m,P)
# table: dominant horizontal plane above 0.4 m from floor
zf=pts[:,2]+hb; cand=pts[(zf>0.4)&(zf<1.2)]
h=np.histogram(cand[:,2]+hb,bins=np.arange(0.4,1.2,0.005)); zt=h[1][h[0].argmax()]+0.0025
tab=cand[np.abs(cand[:,2]+hb-zt)<0.01]
print(f"base_link {hb*100:.1f} cm above floor; table top {np.median(tab[:,2]+hb)*100:.1f} cm above floor ({len(tab)} pts); table x {tab[:,0].min():.2f}..{tab[:,0].max():.2f} m, y {tab[:,1].min():.2f}..{tab[:,1].max():.2f}")
ttop=np.median(tab[:,2])
# can: points 2-15 cm above table, |y|<0.15 (between the arms), x within table
above=pts[(pts[:,2]>ttop+0.015)&(pts[:,2]<ttop+0.16)&(np.abs(pts[:,1])<0.12)&(pts[:,0]>0.3)&(pts[:,0]<1.8)]
if len(above):
  ctr=np.median(above[:,:2],axis=0); near=above[np.linalg.norm(above[:,:2]-ctr,axis=1)<0.06]
  print(f"can: {len(near)} pts, centre x={np.median(near[:,0]):.3f} y={np.median(near[:,1]):.3f} m (base_link), top {(near[:,2].max()-ttop)*100:.1f} cm above table, distance from base_link {np.hypot(*np.median(near[:,:2],0)):.3f} m")
# near table edge along the robot's centre line
strip=tab[np.abs(tab[:,1]-np.median(near[:,1]))<0.05]
xs=np.sort(strip[:,0]); print(f"table near edge (at can's y): x={np.percentile(xs,1):.3f} m; can front face x={np.percentile(near[:,0],5):.3f}; can width seen y {np.percentile(near[:,1],2):.3f}..{np.percentile(near[:,1],98):.3f}")
print(f"=> can front face is {(np.percentile(near[:,0],5)-np.percentile(xs,1))*100:.1f} cm from the table edge; centre ~{(np.percentile(near[:,0],5)+0.033-np.percentile(xs,1))*100:.1f} cm")
