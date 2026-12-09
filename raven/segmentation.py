"""SegFormer semantic segmentation with lazy, single-instance model loading."""
import numpy as np
from .preprocessing import validate_frame

MODEL_ID = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
# Many-to-one aliases let the same frame pipeline consume the Cityscapes
# baseline or an offline RAVEN-finetuned checkpoint. These are semantic masks,
# not metric range or instance detections.
ALIASES = {
    "road": ("road", "drivable_surface", "drivable_area"),
    "sidewalk": ("sidewalk",),
    "road_boundary": ("road_boundary", "curb", "curb_boundary"),
    "obstacle": ("obstacle", "static_obstacle", "dynamic_obstacle"),
    "person": ("person",),
    "rider": ("rider",),
    "car": ("car",),
    "truck": ("truck",),
    "bus": ("bus",),
    "vehicle": ("vehicle",),
    "motorcycle": ("motorcycle",),
    "bicycle": ("bicycle",),
}

class SegFormerSegmenter:
    def __init__(self, device="auto", model_id=MODEL_ID, confidence_threshold=0.0, cache_dir=None):
        try:
            import torch
            from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        except ImportError as exc: raise RuntimeError("Segmentation dependencies missing. Install requirements.txt in .venv.") from exc
        if device == "auto": device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable in this PyTorch installation.")
        self.torch, self.device, self.threshold = torch, device, float(confidence_threshold)
        try:
            from huggingface_hub import snapshot_download
            try:
                load_from = snapshot_download(model_id, cache_dir=cache_dir, local_files_only=True)
            except Exception:
                load_from = model_id
            self.processor = SegformerImageProcessor.from_pretrained(load_from, cache_dir=cache_dir)
            self.model = SegformerForSemanticSegmentation.from_pretrained(load_from, cache_dir=cache_dir).to(device).eval()
        except Exception as exc: raise RuntimeError(f"Unable to load {model_id}. Check network access or Hugging Face cache: {exc}") from exc
        self.id2label = {int(k): str(v) for k, v in self.model.config.id2label.items()}
        self.label_ids = {name: [i for i, label in self.id2label.items() if label.lower() in aliases] for name, aliases in ALIASES.items()}
    def infer(self, frame):
        return self.infer_batch([frame])[0]

    def infer_batch(self, frames):
        """Infer a list of camera frames in one model call.

        Batched inference lets the four-camera test use one shared model without
        concurrent calls into a model instance. Batch size should be lowered if
        the available CPU/GPU memory is insufficient.
        """
        frames = list(frames)
        if not frames:
            return []
        for frame in frames:
            validate_frame(frame)
        rgb_images = [frame[:, :, ::-1].copy() for frame in frames]
        inputs = self.processor(images=rgb_images, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            logits = self.model(**inputs).logits
            probs = self.torch.nn.functional.softmax(logits, dim=1)
            results = []
            for index, frame in enumerate(frames):
                frame_probs = self.torch.nn.functional.interpolate(
                    probs[index:index + 1], size=frame.shape[:2], mode="bilinear", align_corners=False
                )[0]
                confidence, labels = frame_probs.max(dim=0)
                confidence = confidence.cpu().numpy()
                labels = labels.cpu().numpy().astype(np.uint8)
                labels[confidence < self.threshold] = 255
                semantic = sum(self.label_ids.values(), [])
                masks = {name: np.isin(labels, ids) & (confidence >= self.threshold) for name, ids in self.label_ids.items()}
                masks["other"] = (labels != 255) & ~np.isin(labels, semantic)
                results.append({"labels": labels, "confidence_map": confidence, "masks": masks, "id2label": self.id2label})
        return results
