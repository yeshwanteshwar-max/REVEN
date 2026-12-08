"""RAVEN video application. Press Q/ESC to exit, P pause, S screenshot, M/B toggles."""
import argparse
import logging
import time
from pathlib import Path
import cv2
from raven.capture import VideoCapture
from raven.segmentation import SegFormerSegmenter, MODEL_ID
from raven.pipeline import RavenPipeline
from raven.visualization import dashboard, save_snapshot

def main():
    parser=argparse.ArgumentParser(description="RAVEN road perception prototype")
    parser.add_argument("--source",default="0"); parser.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    parser.add_argument("--model-id",default=MODEL_ID,help="Hugging Face model ID or local candidate checkpoint directory")
    parser.add_argument("--width",type=int,default=1280); parser.add_argument("--height",type=int,default=720)
    parser.add_argument("--save",action="store_true"); parser.add_argument("--no-display",action="store_true")
    parser.add_argument("--max-frames",type=int); parser.add_argument("--confidence",type=float,default=0.0)
    args=parser.parse_args(); Path("output/annotated").mkdir(parents=True,exist_ok=True); Path("output/masks").mkdir(parents=True,exist_ok=True); Path("output/logs").mkdir(parents=True,exist_ok=True)
    logging.basicConfig(filename="output/logs/raven_session.log",level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    source_name="CAMERA" if str(args.source).isdigit() else "VIDEO"
    try: capture=VideoCapture(args.source,args.width,args.height)
    except RuntimeError as e: parser.error(str(e))
    try:
        segmenter=SegFormerSegmenter(args.device,model_id=args.model_id,confidence_threshold=args.confidence); pipeline=RavenPipeline(segmenter)
    except RuntimeError as e:
        capture.release()
        parser.error(str(e))
    is_camera=isinstance(capture.source,int); writer=mask_writer=None; count=valid=object_total=0; latencies=[]; t0=time.perf_counter(); paused=False; show_seg=show_bounds=True
    try:
        while args.max_frames is None or count<args.max_frames:
            if paused and not args.no_display:
                key=cv2.waitKey(30)&0xff
                if key in (ord('q'),27): break
                if key==ord('p'): paused=False
                continue
            frame=capture.read()
            if frame is None: break
            result=pipeline.process(frame); count+=1; latencies.append(result["latency_ms"]); valid+=int(result["geometry"]["valid"]); object_total+=len(result["objects"])
            elapsed=time.perf_counter()-t0; fps=count/max(elapsed,1e-9)
            annotated=dashboard(frame,result,source_name,segmenter.device,fps,show_seg,show_bounds)
            if args.save:
                h,w=annotated.shape[:2]
                if writer is None:
                    writer=cv2.VideoWriter("output/annotated/raven_output.mp4",cv2.VideoWriter_fourcc(*"mp4v"),capture.fps or 20,(w,h))
                    mask_writer=cv2.VideoWriter("output/masks/road_mask.mp4",cv2.VideoWriter_fourcc(*"mp4v"),capture.fps or 20,(frame.shape[1],frame.shape[0]),False)
                writer.write(annotated); mask_writer.write(result["road_mask"])
            if not args.no_display:
                cv2.imshow("RAVEN Dashboard",annotated); key=cv2.waitKey(1)&0xff
                if key in (ord('q'),27): break
                if key==ord('p'): paused=True
                if key==ord('m'): show_seg=not show_seg
                if key==ord('b'): show_bounds=not show_bounds
                if key==ord('s'): logging.info("Dashboard screenshot: %s",save_snapshot(annotated))
        elapsed=time.perf_counter()-t0
    finally:
        capture.release()
        if writer is not None: writer.release()
        if mask_writer is not None: mask_writer.release()
        cv2.destroyAllWindows()
    summary={"source":args.source,"frames":count,"average_fps":count/max(elapsed,1e-9),"average_latency_ms":sum(latencies)/len(latencies) if latencies else 0,"maximum_latency_ms":max(latencies,default=0),"valid_road_frames":valid,"road_detection_percent":100*valid/max(count,1),"object_regions":object_total}
    logging.info("Session summary: %s",summary); print("Session summary:",summary)

if __name__=="__main__": main()
