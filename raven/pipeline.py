import time
import numpy as np
from .geometry import RoadGeometry
from .object_extraction import extract_objects
from .visualization import render

class RavenPipeline:
    def __init__(self,segmenter,geometry=None): self.segmenter=segmenter; self.geometry=geometry or RoadGeometry()
    def process(self,frame,segmentation=None,segmentation_latency_ms=None):
        start=time.perf_counter()
        if segmentation is None:
            model_start=time.perf_counter(); seg=self.segmenter.infer(frame); model_latency=(time.perf_counter()-model_start)*1000
        else:
            seg=segmentation; model_latency=float(segmentation_latency_ms or 0.0)
        road=seg["masks"].get("road",np.zeros(frame.shape[:2],bool)).astype(np.uint8)*255
        geom=self.geometry.estimate(road); objs=extract_objects(seg["masks"],seg["confidence_map"]); latency=model_latency+(time.perf_counter()-start)*1000
        road_pixels=seg["masks"].get("road",np.zeros(frame.shape[:2],bool))
        confidence=float(np.mean(seg["confidence_map"][road_pixels])) if np.any(road_pixels) else 0.
        result={"road_mask":road,"segmentation":seg,"geometry":geom,"objects":objs,"confidence":confidence,"latency_ms":latency}; result["annotated"]=render(frame,result); return result
