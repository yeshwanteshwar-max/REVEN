import numpy as np
from raven.geometry import RoadGeometry

def test_centerline_calculation():
    mask=np.zeros((100,160),np.uint8); mask[45:,35:125]=255
    result=RoadGeometry().estimate(mask)
    assert result["valid"] and 85<result["width_px"]<95
    assert all(75<=p[0]<=85 for p in result["center"])

def test_invalid_mask_rejected():
    assert not RoadGeometry().estimate(np.zeros((80,120),np.uint8))["valid"]

def test_road_opening_to_image_edges_does_not_force_bottom_extrapolation():
    mask=np.zeros((120,180),np.uint8)
    for y in range(55,120):
        half=int(18+(y-55)*1.25)
        center=90
        mask[y,max(0,center-half):min(180,center+half)]=255
    result=RoadGeometry().estimate(mask)
    assert result["valid"]
    assert result["center"][-1][1] < mask.shape[0]-2
