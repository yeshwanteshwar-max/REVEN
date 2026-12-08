import cv2
import numpy as np

class RoadGeometry:
    def __init__(self, min_width_ratio=.08, max_width_ratio=.98, history=3):
        self.min_width_ratio, self.max_width_ratio = min_width_ratio, max_width_ratio
        self.history=max(1,history); self.previous=None
    def estimate(self, road_mask):
        mask=(np.asarray(road_mask)>0).astype(np.uint8)
        if mask.ndim!=2: return self._empty()
        h,w=mask.shape
        if h<2 or w<2: return self._empty()
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        n,lab,stats,_=cv2.connectedComponentsWithStats(mask,8)
        candidates=[]
        for i in range(1,n):
            x,y,cw,ch,area=stats[i]
            if y+ch>=.65*h and area>=.003*h*w: candidates.append((area,i))
        if not candidates: return self._empty()
        clean=lab==max(candidates)[1]; ys=np.linspace(int(.48*h),h-2,max(6,int(h*.05))).astype(int); left=[]; right=[]
        for y in ys:
            xs=np.flatnonzero(clean[y])
            if len(xs)<3: continue
            lx,rx=int(xs.min()),int(xs.max()); width=rx-lx
            if self.min_width_ratio*w<=width<=self.max_width_ratio*w: left.append((lx,int(y))); right.append((rx,int(y)))
        if len(left)<4: return self._empty()
        def fit(points):
            xs=np.array([p[0] for p in points],float); yy=np.array([p[1] for p in points],float)/h
            coef=np.polyfit(yy,xs,2); return coef,float(np.median(np.abs(xs-np.polyval(coef,yy))))
        lc,le=fit(left); rc,re=fit(right)
        # Do not extrapolate the quadratic beyond rows where both road edges
        # were observed. Near-frame road pixels can legitimately run off-screen.
        sample=np.linspace(left[0][1],left[-1][1],12)
        lp=np.array([(int(np.polyval(lc,y/h)),int(y)) for y in sample]); rp=np.array([(int(np.polyval(rc,y/h)),int(y)) for y in sample]); widths=rp[:,0]-lp[:,0]
        plausible=(widths>0)&(widths<=self.max_width_ratio*w)
        if np.count_nonzero(plausible)<4: return self._empty()
        lp,rp=lp[plausible],rp[plausible]
        center=(lp+rp)//2; conf=float(np.clip((len(left)/len(ys))*np.exp(-(le+re)/max(1,.03*w)),0,1))
        result={"valid":True,"status":"detected","confidence":conf,"left":lp.tolist(),"right":rp.tolist(),"center":center.tolist(),"width_px":float(np.median(widths)),"curvature_px":float(abs(np.polyfit(center[:,1],center[:,0],2)[0]))}
        self.previous=result; return result
    @staticmethod
    def _empty(): return {"valid":False,"status":"uncertain","confidence":0.,"left":[],"right":[],"center":[],"width_px":None,"curvature_px":None}
