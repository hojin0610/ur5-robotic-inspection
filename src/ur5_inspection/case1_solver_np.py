# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `case1_solver_np.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
#   * author/affiliation line removed from the module docstring; Korean comments and demo print
#     strings translated to English; demo output folder moved from /tmp to outputs/
# --------------------------------------------------------------------------------------------------
"""
case1_solver.py — Shadow-Aware IK Solver (UR5 + DistantLight)  v3 (numpy)
UR5 kinematics and capsule proxies (2026-07)

Run:  python src/ur5_inspection/case1_solver_np.py     (numpy only, no TensorFlow)

════════════════════════════════════════════════════════════════
Main changes v2 -> v3
  [1,5] hand-written DH + theta_offset -> 'exact FK' from the USD joint definitions
        (all joints about local Z, localPos0/localRot0); checked live to 0.05 mm.
        q = physical joint angles as they are (no conversion, no sign change).
  [6]   camera (EE) position fixed + camera aimed at the target (view axis = wrist_3 +Z);
        the remaining 1 DOF and the branch are used for shadow avoidance.
  [2,3] multiple random restarts to explore local minima / branches.
  [no TF] autodiff -> numpy finite-difference Adam.
════════════════════════════════════════════════════════════════
"""
import os, csv, numpy as np

# ── exact UR5 kinematics (USD joint definitions; all joints about Z, localPos0/localRot0[w,x,y,z]) ──
_LP = [(0,0,0.089159),(0,0,0),(-0.425,0,0),(-0.39225,0,0.10915),(0,-0.09465,0),(0,0.0823,0)]
_LR = [(-4.371139e-8,0,0,1),(0.70710677,0.70710677,0,0),(1,0,0,0),
       (1,0,0,0),(0.70710677,0.70710677,0,0),(0.70710677,-0.70710677,-6.181724e-8,0)]
_CAMOFF = (0,0,0.05)
_QMIN = np.radians(np.array([-360,-360,-180,-360,-360,-360],float))
_QMAX = np.radians(np.array([ 360, 360, 180, 360, 360, 360],float))

def _qR(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def _H(R=None,t=(0,0,0)):
    M=np.eye(4)
    if R is not None: M[:3,:3]=R
    M[:3,3]=t; return M
_CONST=[_H(_qR(_LR[i]),_LP[i]) for i in range(6)]
_CAMT=_H(t=_CAMOFF)
def _Rz(th):
    c,s=np.cos(th),np.sin(th)
    return np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]])

def fk(q):
    """q[6] physical joint angles -> (points[7], cam_pos[3], view_dir[3])"""
    T=np.eye(4); pts=[T[:3,3].copy()]
    for i in range(6):
        T=T@_CONST[i]@_Rz(q[i]); pts.append(T[:3,3].copy())
    cam=(T@_CAMT)[:3,3]
    view=T[:3,2]/np.linalg.norm(T[:3,2])   # wrist_3 +Z = camera view axis
    return pts,cam,view

# ── segment-segment distance (Eberly) ──
def _seg(p0a,p1a,p0b,p1b,eps=1e-12):
    d1,d2,r=p1a-p0a,p1b-p0b,p0a-p0b
    a=d1@d1;e=d2@d2;f=d2@r;c=d1@r;b=d1@d2
    den=a*e-b*b; sden=den if abs(den)>eps else eps
    s=np.clip((b*f-c*e)/sden,0,1) if abs(den)>eps else 0.0
    se,sa=max(e,eps),max(a,eps); t=(b*s+f)/se
    if t<0: s=np.clip(-c/sa,0,1); t=0.0
    elif t>1: s=np.clip((b-c)/sa,0,1); t=1.0
    return np.linalg.norm((p0a+s*d1)-(p0b+t*d2))

_RAD=dict(base=0.075,upper=0.070,fore=0.060,w1=0.055,w2=0.055)
_SKIP={("base","upper"),("upper","fore"),("fore","w1"),("w1","w2"),("base","w1")}
def _caps(pts):
    return [("base",np.array([0,0,0.]),np.array([0,0,0.10]),_RAD["base"]),
            ("upper",pts[2],pts[3],_RAD["upper"]),
            ("fore", pts[3],pts[4],_RAD["fore"]),
            ("w1",   pts[4],pts[5],_RAD["w1"]),
            ("w2",   pts[5],pts[6],_RAD["w2"])]

def shadow_loss(pts,target,light_dir,margin=0.01,far=5.0):
    ld=np.asarray(light_dir,float); ld=ld/(np.linalg.norm(ld)+1e-12)
    r0=np.asarray(target,float)-far*ld; r1=np.asarray(target,float)
    tot=0.0
    for _,p0,p1,r in _caps(pts):
        d=_seg(r0,r1,p0,p1); tot+=max(0.0,r+margin-d)**2
    return tot
def collision_loss(pts,margin=0.005):
    caps=_caps(pts); tot=0.0
    for i in range(len(caps)):
        for j in range(i+1,len(caps)):
            na,nb=caps[i][0],caps[j][0]
            if (na,nb) in _SKIP or (nb,na) in _SKIP: continue
            d=_seg(caps[i][1],caps[i][2],caps[j][1],caps[j][2])
            tot+=max(0.0,caps[i][3]+caps[j][3]+margin-d)**2
    return tot
def limit_loss(q,frac=0.98):
    mid=0.5*(_QMIN+_QMAX);half=0.5*(_QMAX-_QMIN)
    lo=mid-frac*half;hi=mid+frac*half
    return float(np.sum(np.maximum(lo-q,0)+np.maximum(q-hi,0)))

class ShadowAwareIKSolver:
    def __init__(self,target_pos,cam_pos,light_dir,w_campos=5e5,w_aim=5e4,
                 w_shadow=1e4,w_collision=1e5,w_limit=1e3,
                 shadow_margin=0.01,collision_margin=0.005,far_dist=5.0):
        self.target=np.array(target_pos,float); self.cam=np.array(cam_pos,float)
        self.light=np.array(light_dir,float)
        v=self.target-self.cam; self.aim=v/(np.linalg.norm(v)+1e-12)
        self.w=dict(campos=w_campos,aim=w_aim,shadow=w_shadow,collision=w_collision,limit=w_limit)
        self.sm=shadow_margin;self.cm=collision_margin;self.far=far_dist
        self.q_star=None;self.rec=None
    def losses(self,q):
        pts,cam,view=fk(q)
        Lc=float(np.sum((cam-self.cam)**2)); La=float(np.sum((view-self.aim)**2))
        Ls=shadow_loss(pts,self.target,self.light,self.sm,self.far)
        Lco=collision_loss(pts,self.cm); Ll=limit_loss(q)
        return Lc,La,Ls,Lco,Ll
    def total(self,q):
        Lc,La,Ls,Lco,Ll=self.losses(q); w=self.w
        return w["campos"]*Lc+w["aim"]*La+w["shadow"]*Ls+w["collision"]*Lco+w["limit"]*Ll
    def _grad(self,q,eps=1e-6):
        g=np.zeros(6); f0=self.total(q)
        for k in range(6):
            dq=np.zeros(6);dq[k]=eps; g[k]=(self.total(q+dq)-self.total(q-dq))/(2*eps)
        return g,f0
    def _adam(self,q0,steps,lr):
        q=q0.copy();m=np.zeros(6);v=np.zeros(6);b1,b2,e=0.9,0.999,1e-8
        for t in range(1,steps+1):
            g,_=self._grad(q); m=b1*m+(1-b1)*g; v=b2*v+(1-b2)*g*g
            mh=m/(1-b1**t); vh=v/(1-b2**t); q=q-lr*mh/(np.sqrt(vh)+e)
        return q
    def solve(self,n_restarts=8,n_steps=800,lr=5e-3,campos_tol=5e-3,aim_tol=3e-2,seed=0,verbose=True):
        rng=np.random.default_rng(seed)
        seeds=[np.radians([-13.89,-120.39,-103.14,33.07,-176.83,39.42])]
        for _ in range(n_restarts-1): seeds.append(rng.uniform(-np.pi,np.pi,6))
        best=None
        for ri,q0 in enumerate(seeds):
            q=self._adam(np.asarray(q0,float),n_steps,lr)
            Lc,La,Ls,Lco,Ll=self.losses(q)
            ce,ae=np.sqrt(Lc),np.sqrt(La); feas=(ce<campos_tol and ae<aim_tol)
            rec=dict(restart=ri,campos_err=ce,aim_err=ae,shadow=Ls,collision=Lco,q=q.copy(),feasible=feas)
            if verbose: print(f"  restart{ri}: campos={ce*1000:6.1f}mm aim={ae:6.3f} shadow={Ls:.3e} coll={Lco:.2e} {'OK' if feas else 'x'}")
            key=(0 if feas else 1, Ls if feas else Lc)
            if best is None or key<best[0]: best=(key,rec)
        self.q_star=best[1]["q"].copy(); self.rec=best[1]; return self.q_star
    def report(self):
        q=self.q_star; pts,cam,view=fk(q); r=self.rec
        print("\n"+"="*54+"\n  Shadow-Aware IK v3 result\n"+"="*54)
        nm=["shoulder_pan","shoulder_lift","elbow","wrist_1","wrist_2","wrist_3"]
        for i,(n,qi) in enumerate(zip(nm,q)): print(f"  q[{i+1}] {n:14s}={np.degrees(qi):+8.2f}°")
        print(f"  camera {np.round(cam,4).tolist()} (target {self.cam.tolist()}) error {r['campos_err']*1000:.2f}mm")
        print(f"  aim error {r['aim_err']:.4f}  L_shadow {r['shadow']:.3e}  feasible {r['feasible']}")
    def q_star_dict(self):
        nm=["shoulder_pan_joint","shoulder_lift_joint","elbow_joint","wrist_1_joint","wrist_2_joint","wrist_3_joint"]
        return {n:float(v) for n,v in zip(nm,self.q_star)}

def az_el_to_dir(az,el):
    az,el=np.radians(az),np.radians(el)
    return np.array([np.cos(el)*np.sin(az),np.cos(el)*np.cos(az),-np.sin(el)])

if __name__=="__main__":
    TARGET=[-0.5,0.10,-0.02]; CAM=[-0.5,0.10,0.28]
    CONDS={"above":(0,90),"front":(0,45),"left_45":(270,45),"low_left":(270,20),"right_45":(90,45)}
    OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..","outputs","case1_solver_demo")
    for cond,(az,el) in CONDS.items():
        print(f"\n{'='*56}\n light {cond} (az{az},el{el})\n{'='*56}")
        ld=az_el_to_dir(az,el)
        sa=ShadowAwareIKSolver(TARGET,CAM,ld,w_shadow=1e4); sa.solve(); sa.report()
        si=ShadowAwareIKSolver(TARGET,CAM,ld,w_shadow=0.0); si.solve(verbose=False)
        d=os.path.join(OUT,cond); os.makedirs(d,exist_ok=True)
        for tag,sol in [("aware",sa),("ignored",si)]:
            with open(os.path.join(d,f"shadow_{tag}_q_star.csv"),"w",newline="") as f:
                w=csv.writer(f); w.writerow(["joint","rad","deg"])
                for jn,jv in sol.q_star_dict().items(): w.writerow([jn,f"{jv:.6f}",f"{np.degrees(jv):.4f}"])
        print(f"  [saved] {d}")
