# apps/find_my_things/app.py
# Full-video detection + dynamic tracking (Grounded-SAM-2 + SAM2 + HF GroundingDINO)
# - Detect every N frames (N=1 means full video detection)
# - Match detections to existing tracked objects by IoU to avoid creating duplicate IDs
# - Add prompts dynamically to SAM2 video predictor so new objects appearing later can be tracked

import os
import sys
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
import supervision as sv
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

# ---- Make sure repo root is importable no matter where you run this file from ----
ROOT = Path(__file__).resolve().parents[2]  # .../Grounded-SAM-2
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sam2.build_sam import build_sam2_video_predictor, build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from utils.video_utils import create_video_from_images
from utils.track_utils import sample_points_from_masks


# -----------------------------
# Global model cache (load once)
# -----------------------------
_MODEL = {
    "ready": False,
    "device": None,
    "processor": None,
    "grounding_model": None,
    "video_predictor": None,
    "image_predictor": None,
}


def load_models(
    grounding_model_id: str = "IDEA-Research/grounding-dino-tiny",
    sam2_ckpt: str = "./checkpoints/sam2.1_hiera_large.pt",
    sam2_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
):
    if _MODEL["ready"]:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _MODEL["device"] = device

    # speed settings (same idea as official demos)
    if device == "cuda":
        torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    # SAM2 (video + image)
    video_predictor = build_sam2_video_predictor(sam2_cfg, sam2_ckpt)
    sam2_image_model = build_sam2(sam2_cfg, sam2_ckpt)
    image_predictor = SAM2ImagePredictor(sam2_image_model)

    # GroundingDINO via HuggingFace
    processor = AutoProcessor.from_pretrained(grounding_model_id)
    grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(grounding_model_id).to(device)

    _MODEL["processor"] = processor
    _MODEL["grounding_model"] = grounding_model
    _MODEL["video_predictor"] = video_predictor
    _MODEL["image_predictor"] = image_predictor
    _MODEL["ready"] = True


def _bbox_iou_xyxy(a, b) -> float:
    # a,b: [x1,y1,x2,y2]
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter + 1e-6
    return inter / union


def _ensure_3d_mask(mask: np.ndarray) -> np.ndarray:
    # (H,W) -> (1,H,W)
    if mask.ndim == 2:
        return mask[None, ...]
    return mask


def run_tracking(
    video_path: str,
    text_prompt: str,
    prompt_type: str = "box",          # "point" | "box" | "mask"
    box_threshold: float = 0.4,
    text_threshold: float = 0.3,
    stride: int = 1,                   # extraction stride
    detect_every_n_frames: int = 5,     # ✅ NEW: full-video detection frequency (1=every extracted frame)
    match_iou_threshold: float = 0.5,   # ✅ NEW: match detections to existing track IDs
):
    """
    Pipeline:
      1) video -> frames (with stride)
      2) init SAM2 video state
      3) full-video detection:
           every N frames: GroundingDINO -> boxes -> SAM2 image predictor -> masks
           match by IoU to reuse obj_id or create new
           add prompts to SAM2 video predictor at that frame
      4) propagate in video (SAM2)
      5) render annotated frames -> output video
      6) export JSON report
    """
    load_models()

    device = _MODEL["device"]
    processor = _MODEL["processor"]
    grounding_model = _MODEL["grounding_model"]
    video_predictor = _MODEL["video_predictor"]
    image_predictor = _MODEL["image_predictor"]

    assert prompt_type in ["point", "box", "mask"]

    tmp_root = tempfile.mkdtemp(prefix="findmythings_")
    frames_dir = Path(tmp_root) / "frames"
    out_dir = Path(tmp_root) / "annotated_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) video -> frames
    frame_generator = sv.get_video_frames_generator(video_path, stride=int(stride), start=0, end=None)
    with sv.ImageSink(
        target_dir_path=frames_dir,
        overwrite=True,
        image_name_pattern="{:05d}.jpg"
    ) as sink:
        for frame in tqdm(frame_generator, desc="Extracting video frames"):
            sink.save_image(frame)

    frame_names = sorted([p.name for p in frames_dir.glob("*.jpg")], key=lambda x: int(Path(x).stem))
    if len(frame_names) == 0:
        raise RuntimeError("No frames extracted. Check input video/ffmpeg.")

    # 2) init SAM2 video state
    inference_state = video_predictor.init_state(video_path=str(frames_dir))

    # 3) full-video detection (every N frames)
    detect_every_n_frames = max(1, int(detect_every_n_frames))
    match_iou_threshold = float(match_iou_threshold)

    next_obj_id = 1
    id_to_name = {}   # obj_id -> class_name
    last_bbox = {}    # obj_id -> last xyxy (for IoU matching)

    for frame_idx in range(0, len(frame_names), detect_every_n_frames):
        img_path = str(frames_dir / frame_names[frame_idx])
        image_pil = Image.open(img_path).convert("RGB")

        # GroundingDINO detect
        inputs = processor(images=image_pil, text=text_prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = grounding_model(**inputs)

        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=float(box_threshold),
            text_threshold=float(text_threshold),
            target_sizes=[image_pil.size[::-1]],  # (H,W)
        )

        boxes = results[0]["boxes"].detach().cpu().numpy()  # (n,4)
        labels = results[0]["labels"]                       # list[str]

        if boxes.shape[0] == 0:
            continue

        # SAM2 image segmentation on this frame (mask for each box)
        image_predictor.set_image(np.array(image_pil))
        masks, _, _ = image_predictor.predict(
            point_coords=None,
            point_labels=None,
            box=boxes,
            multimask_output=False,
        )
        if masks.ndim == 4:
            masks = masks.squeeze(1)  # (n,H,W)

        # bbox from masks for matching
        det_bboxes = sv.mask_to_xyxy(masks.astype(bool))  # (n,4)

        for j in range(masks.shape[0]):
            new_bbox = det_bboxes[j].tolist()
            new_label = labels[j]
            new_mask = masks[j].astype(bool)

            # --- match to existing obj by IoU ---
            best_id = None
            best_iou = 0.0
            for oid, old_bbox in last_bbox.items():
                iou = _bbox_iou_xyxy(new_bbox, old_bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_id = oid

            if best_id is not None and best_iou >= match_iou_threshold:
                obj_id = int(best_id)
            else:
                obj_id = int(next_obj_id)
                next_obj_id += 1
                id_to_name[obj_id] = new_label

            last_bbox[obj_id] = new_bbox

            # --- add prompt to SAM2 video predictor at this frame ---
            if prompt_type == "mask":
                video_predictor.add_new_mask(
                    inference_state=inference_state,
                    frame_idx=frame_idx,
                    obj_id=obj_id,
                    mask=new_mask,
                )
            elif prompt_type == "box":
                video_predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=frame_idx,
                    obj_id=obj_id,
                    box=boxes[j],
                )
            else:  # point
                pts = sample_points_from_masks(
                    masks=_ensure_3d_mask(new_mask),
                    num_points=10
                )[0]
                lbls = np.ones((pts.shape[0],), dtype=np.int32)
                video_predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=frame_idx,
                    obj_id=obj_id,
                    points=pts,
                    labels=lbls,
                )

    if len(id_to_name) == 0:
        shutil.rmtree(tmp_root, ignore_errors=True)
        raise RuntimeError("No object detected in entire video. Try lower thresholds or change prompt.")

    # 4) propagate
    video_segments = {}
    for out_frame_idx, out_obj_ids, out_mask_logits in video_predictor.propagate_in_video(inference_state):
        video_segments[out_frame_idx] = {
            int(out_obj_id): (out_mask_logits[i] > 0.0).detach().cpu().numpy()
            for i, out_obj_id in enumerate(out_obj_ids)
        }

    # 5) visualize + analytics
    appear_count = {i: 0 for i in id_to_name.keys()}
    first_seen = {i: None for i in id_to_name.keys()}
    last_seen = {i: None for i in id_to_name.keys()}

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    mask_annotator = sv.MaskAnnotator()

    for frame_idx in range(len(frame_names)):
        frame_file = str(frames_dir / frame_names[frame_idx])
        img = cv2.imread(frame_file)

        segments = video_segments.get(frame_idx, {})
        if len(segments) == 0:
            cv2.imwrite(str(out_dir / f"annotated_{frame_idx:05d}.jpg"), img)
            continue

        object_ids = list(segments.keys())
        masks_list = [segments[i] for i in object_ids]
        masks_cat = np.concatenate(masks_list, axis=0)  # (n,H,W)

        detections = sv.Detections(
            xyxy=sv.mask_to_xyxy(masks_cat),
            mask=masks_cat,
            class_id=np.array(object_ids, dtype=np.int32),
        )

        # analytics
        for oid in object_ids:
            if oid in appear_count:
                appear_count[oid] += 1
                if first_seen[oid] is None:
                    first_seen[oid] = frame_idx
                last_seen[oid] = frame_idx
            else:
                # If SAM2 created an id not in our dict (rare), add it
                id_to_name[oid] = f"obj_{oid}"
                appear_count[oid] = 1
                first_seen[oid] = frame_idx
                last_seen[oid] = frame_idx

        annotated = box_annotator.annotate(scene=img.copy(), detections=detections)
        labels = [f"{id_to_name.get(i, f'obj_{i}')} ({i})" for i in object_ids]
        annotated = label_annotator.annotate(annotated, detections=detections, labels=labels)
        annotated = mask_annotator.annotate(scene=annotated, detections=detections)

        cv2.imwrite(str(out_dir / f"annotated_{frame_idx:05d}.jpg"), annotated)

    # 6) frames -> output video
    out_video = str(Path(tmp_root) / "tracked.mp4")
    create_video_from_images(str(out_dir), out_video)

    # 7) json report
    report = []
    for oid in sorted(id_to_name.keys()):
        report.append({
            "object_id": int(oid),
            "name": id_to_name.get(int(oid), f"obj_{oid}"),
            "appear_frames": int(appear_count.get(int(oid), 0)),
            "first_seen_frame": first_seen.get(int(oid), None),
            "last_seen_frame": last_seen.get(int(oid), None),
        })

    report_path = str(Path(tmp_root) / "results.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({
            "video_path": video_path,
            "text_prompt": text_prompt,
            "prompt_type": prompt_type,
            "box_threshold": float(box_threshold),
            "text_threshold": float(text_threshold),
            "frame_stride": int(stride),
            "detect_every_n_frames": int(detect_every_n_frames),
            "match_iou_threshold": float(match_iou_threshold),
            "objects": report,
        }, f, ensure_ascii=False, indent=2)

    return out_video, report_path


def ui_run(video_file, text_prompt, prompt_type, box_th, text_th, stride, detect_every, match_iou):
    return run_tracking(
        video_path=video_file,
        text_prompt=text_prompt,
        prompt_type=prompt_type,
        box_threshold=float(box_th),
        text_threshold=float(text_th),
        stride=int(stride),
        detect_every_n_frames=int(detect_every),
        match_iou_threshold=float(match_iou),
    )


with gr.Blocks(title="Find-My-Things (Grounded-SAM-2)") as demo:
    gr.Markdown(
        "## Find-My-Things：文本找物 + 视频跟踪（Grounded-SAM-2）\n"
        "输入视频和文本提示（例如：`keys. wallet. phone.`），输出带分割掩码的跟踪视频与 JSON 报告。\n\n"
        "**新增：全视频检测**（每 N 帧检测一次，新出现的目标也能加入跟踪）。"
    )

    with gr.Row():
        video_in = gr.Video(label="Upload Video (mp4)", sources=["upload"])
        with gr.Column():
            prompt = gr.Textbox(label="Text Prompt", value="keys. wallet. phone.")
            prompt_type = gr.Radio(["box", "mask", "point"], value="box", label="Prompt Type for SAM2 Video")
            box_th = gr.Slider(0.05, 0.8, value=0.4, step=0.05, label="Box Threshold")
            text_th = gr.Slider(0.05, 0.8, value=0.3, step=0.05, label="Text Threshold")
            stride = gr.Slider(1, 5, value=1, step=1, label="Frame Stride (bigger=faster)")

            detect_every = gr.Slider(1, 30, value=5, step=1, label="Detect every N frames (1=every frame)")
            match_iou = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Match IoU Threshold (higher=less new IDs)")

            run_btn = gr.Button("Run Tracking")

    out_video = gr.Video(label="Output Tracked Video")
    out_json = gr.File(label="Download results.json")

    run_btn.click(
        fn=ui_run,
        inputs=[video_in, prompt, prompt_type, box_th, text_th, stride, detect_every, match_iou],
        outputs=[out_video, out_json],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
