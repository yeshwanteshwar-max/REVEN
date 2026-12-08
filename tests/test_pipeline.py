import numpy as np
from raven.pipeline import RavenPipeline

class FakeSegmenter:
    def infer(self,frame):
        h,w=frame.shape[:2]; road=np.zeros((h,w),bool); road[h//2:,w//4:3*w//4]=1
        labels=np.zeros((h,w),np.uint8); conf=np.ones((h,w),np.float32)
        return {"labels":labels,"confidence_map":conf,"masks":{"road":road,"person":np.zeros_like(road)},"id2label":{0:"road"}}

def test_pipeline_interface():
    result=RavenPipeline(FakeSegmenter()).process(np.zeros((120,160,3),np.uint8))
    assert {"annotated","road_mask","segmentation","geometry","objects","confidence","latency_ms"}<=result.keys()
    assert result["annotated"].shape==(120,160,3)
    assert result["confidence"]==1.0
