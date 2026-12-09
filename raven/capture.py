import cv2

class VideoCapture:
    def __init__(self, source=0, width=None, height=None, backend="auto"):
        self.source = int(source) if str(source).isdigit() else str(source)
        self.output_size = (int(width), int(height)) if width and height else None
        backend_ids = {
            "auto": cv2.CAP_ANY,
            "dshow": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY),
            "msmf": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
            "v4l2": getattr(cv2, "CAP_V4L2", cv2.CAP_ANY),
        }
        if backend not in backend_ids:
            raise ValueError(f"Unsupported OpenCV camera backend: {backend}")
        self.cap = cv2.VideoCapture(self.source) if backend == "auto" else cv2.VideoCapture(self.source, backend_ids[backend])
        if width: self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height: self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(f"Could not open video source: {source}")
    def read(self):
        ok, frame = self.cap.read()
        if not ok: return None
        if self.output_size and (frame.shape[1], frame.shape[0]) != self.output_size:
            frame = cv2.resize(frame, self.output_size, interpolation=cv2.INTER_AREA)
        return frame
    @property
    def fps(self): return self.cap.get(cv2.CAP_PROP_FPS) or 0.0
    @property
    def size(self): return (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    def release(self): self.cap.release()
    def __enter__(self): return self
    def __exit__(self, *_): self.release()
