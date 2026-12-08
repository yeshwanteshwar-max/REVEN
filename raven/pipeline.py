import time
import numpy as np
from .geometry import RoadGeometry
from .object_extraction import extract_objects
from .visualization import render

class RavenPipeline:
    def __init__(self,segmenter,geometry=None): self.segmenter=segmenter; self.geometry=geometry or RoadGeometry()
    def process(self,frame):
        start=time.perf_counter(); seg=self.segmenter.infer(frame); road=seg["masks"].get("road",np.zeros(frame.shape[:2],bool)).astype(np.uint8)*255
        geom=self.geometry.estimate(road); objs=extract_objects(seg["masks"],seg["confidence_map"]); latency=(time.perf_counter()-start)*1000
        road_pixels=seg["masks"].get("road",np.zeros(frame.shape[:2],bool))
        confidence=float(np.mean(seg["confidence_map"][road_pixels])) if np.any(road_pixels) else 0.
        result={"road_mask":road,"segmentation":seg,"geometry":geom,"objects":objs,"confidence":confidence,"latency_ms":latency}; result["annotated"]=render(frame,result); return result
