import numpy as np

def evaluate_mask(prediction,ground_truth):
    p=np.asarray(prediction)>0; g=np.asarray(ground_truth)>0
    if p.shape!=g.shape: raise ValueError("prediction and ground truth shapes must match")
    tp=int(np.count_nonzero(p&g)); fp=int(np.count_nonzero(p&~g)); fn=int(np.count_nonzero(~p&g))
    return {"iou":tp/max(1,tp+fp+fn),"pixel_accuracy":float(np.mean(p==g)),"precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn)}
