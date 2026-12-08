import cv2
import numpy as np

def extract_objects(masks, confidence_map=None, min_area=80):
    objects=[]
    for cls,mask in masks.items():
        if cls in ("road", "sidewalk", "road_boundary", "other"): continue
        n,labels,stats,centroids=cv2.connectedComponentsWithStats((np.asarray(mask)>0).astype(np.uint8),8)
        for i in range(1,n):
            x,y,w,h,area=map(int,stats[i])
            if area<min_area: continue
            item={"class":cls,"bbox":[x,y,x+w,y+h],"area_px":area,"centroid":[float(v) for v in centroids[i]],"confidence":None}
            if confidence_map is not None: item["confidence"]=float(np.mean(np.asarray(confidence_map)[labels==i]))
            objects.append(item)
    return objects
