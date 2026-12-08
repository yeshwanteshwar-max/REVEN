import cv2
import numpy as np
COLORS={"road":(40,100,210),"sidewalk":(180,120,40),"road_boundary":(255,255,255),"obstacle":(0,0,255),"person":(0,0,255),"rider":(255,0,255),"car":(0,220,255),"truck":(255,100,0),"bus":(0,150,255),"vehicle":(0,220,255),"motorcycle":(255,255,0),"bicycle":(100,255,100),"other":(160,160,160)}

def render(frame,result,show_segmentation=True,show_boundaries=True):
    annotated=frame.copy(); seg=result["segmentation"]
    if show_segmentation:
        overlay=np.zeros_like(frame)
        for name,mask in seg["masks"].items(): overlay[mask]=COLORS.get(name,COLORS["other"])
        annotated=cv2.addWeighted(frame,.62,overlay,.38,0)
    g=result["geometry"]
    if show_boundaries and g["valid"]:
        for key,color in (("left",(0,255,0)),("right",(0,255,0)),("center",(255,255,0))): cv2.polylines(annotated,[np.asarray(g[key],np.int32).reshape(-1,1,2)],False,color,3 if key!="center" else 2)
    for obj in result["objects"]:
        x1,y1,x2,y2=obj["bbox"]; color=COLORS.get(obj["class"],(255,255,255)); cv2.rectangle(annotated,(x1,y1),(x2,y2),color,2); cv2.putText(annotated,obj["class"],(x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
    cv2.putText(annotated,f"ROAD {g['status'].upper()} conf {g['confidence']:.2f} | {result['latency_ms']:.1f} ms",(12,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2,cv2.LINE_AA)
    return annotated

def dashboard(frame,result,source="video",device="cpu",fps=0,show_segmentation=True,show_boundaries=True):
    annotated=render(frame,result,show_segmentation,show_boundaries)
    boundary=render(frame,result,False,show_boundaries)
    sem=np.zeros_like(frame)
    for name,mask in result["segmentation"]["masks"].items(): sem[mask]=COLORS.get(name,COLORS["other"])
    for obj in result["objects"]:
        x1,y1,x2,y2=obj["bbox"]; color=COLORS.get(obj["class"],(255,255,255)); cv2.rectangle(sem,(x1,y1),(x2,y2),color,2)
        cv2.putText(sem,obj["class"],(x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
    h,w=frame.shape[:2]; size=(w//2,h//2)
    panels=[(frame,"ORIGINAL"),(annotated,"ROAD SEGMENTATION"),(boundary,"BOUNDARIES + CENTERLINE"),(sem,"SEMANTIC REGIONS + OBJECTS")]
    tiles=[]
    for panel,label in panels:
        tile=cv2.resize(panel,size); cv2.rectangle(tile,(0,0),(size[0],22),(20,20,20),-1); cv2.putText(tile,label,(6,16),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA); tiles.append(tile)
    panels=np.vstack((np.hstack(tiles[:2]),np.hstack(tiles[2:])))
    line1=f"RAVEN RUNNING | INPUT {source} | MODEL SEGFORMER-B0 | DEVICE {device.upper()}"
    line2=f"ROAD {result['geometry']['status'].upper()} | CONF {result['confidence']:.2f} | OBJECTS {len(result['objects'])} | FPS {fps:.2f} | LAT {result['latency_ms']:.1f} ms"
    header=np.full((48,panels.shape[1],3),20,np.uint8)
    for i,line in enumerate((line1,line2)):
        font=cv2.FONT_HERSHEY_SIMPLEX; scale=.5
        text_width=cv2.getTextSize(line,font,scale,1)[0][0]
        scale*=min(1.0,(panels.shape[1]-16)/max(1,text_width))
        cv2.putText(header,line,(8,20+i*23),font,scale,(255,255,255),1,cv2.LINE_AA)
    return np.vstack((header,panels))

def save_snapshot(image,directory="output/snapshots"):
    from pathlib import Path
    from datetime import datetime
    path=Path(directory); path.mkdir(parents=True,exist_ok=True); dest=path/("raven_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".jpg"); cv2.imwrite(str(dest),image); return dest
