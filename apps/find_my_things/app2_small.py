# apps/find_my_things/app2_multi_time.py
# Full-video detection + dynamic tracking (Grounded-SAM-2 + SAM2 + HF GroundingDINO)
# OOM-safe version:
#   - default uses SAM2 small
#   - optional resize frames (max_side)
#   - detect every N frames, only inject prompts for NEW objects (no repeated add for same id)
#   - limit max_objects and topk detections per detection frame

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # reduce fragmentation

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
    "sam2_key": None,
}


def _sam2_paths(size: str):
    """
    Return (ckpt_path, cfg_path) for SAM2.1 hiera models.
    You have already downloaded all ckpts under ./checkpoints/
    """
    size = size.strip().lower()
    if size == "tiny":
        return "./checkpoints/sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml"
    if size == "small":
        return "./checkpoints/sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml"
    if size in ["base_plus", "base-plus", "baseplus"]:
        return "./checkpoints/sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml"
    if size == "large":
        return "./checkpoints/sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml"
    # fallback
    return "./checkpoints/sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml"


def load_models(
    grounding_model_id: str = "IDEA-Research/grounding-dino-tiny",
    sam2_size: str = "small",
):
    """
    Load once and reuse.
    NOTE: switching SAM2 size will reload SAM2 modules only when size changes.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # speed settings (same idea as official demos)
    if device == "cuda":
        try:
            torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
        except Exception:
            pass
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    ckpt, cfg = _sam2_paths(sam2_size)
    sam2_key = f"{sam2_size}|{ckpt}|{cfg}"

    # If already loaded with same SAM2 size, do nothing
    if _MODEL["ready"] and _MODEL["sam2_key"] == sam2_key:
        return

    # If HF grounding part exists, keep it; but in practice reload cleanly is safer
    processor = AutoProcessor.from_pretrained(grounding_model_id)
    grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(grounding_model_id).to(device)

    # SAM2 (video + image)
    video_predictor = build_sam2_video_predictor(cfg, ckpt)
    sam2_image_model = build_sam2(cfg, ckpt)
    image_predictor = SAM2ImagePredictor(sam2_image_model)

    _MODEL["device"] = device
    _MODEL["processor"] = processor
    _MODEL["grounding_model"] = grounding_model
    _MODEL["video_predictor"] = video_predictor
    _MODEL["image_predictor"] = image_predictor
    _MODEL["ready"] = True
    _MODEL["sam2_key"] = sam2_key

    # clear any leftover cache after reload
    if device == "cuda":
        torch.cuda.empty_cache()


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


def _resize_frame_if_needed(frame_bgr: np.ndarray, max_side: int) -> np.ndarray:
    if max_side <= 0:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return frame_bgr
    scale = max_side / float(m)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    return cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)


def _extract_frames_to_dir(video_path: str, frames_dir: Path, stride: int, max_side: int):
    frame_gen = sv.get_video_frames_generator(video_path, stride=int(stride), start=0, end=None)
    idx = 0
    for frame in tqdm(frame_gen, desc="Extracting video frames"):
        # frame is BGR (numpy)
        frame = _resize_frame_if_needed(frame, int(max_side))
        out_path = frames_dir / f"{idx:05d}.jpg"
        cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        idx += 1
    return idx


def run_tracking(
    video_path: str,
    text_prompt: str,
    prompt_type: str = "box",          # "point" | "box" | "mask"
    box_threshold: float = 0.4,
    text_threshold: float = 0.3,
    stride: int = 1,

    # ---- full video detection controls ----
    detect_every_n_frames: int = 5,     # 1=every frame
    match_iou_threshold: float = 0.55,  # higher -> fewer new IDs
    max_objects: int = 8,               # hard cap of tracked objects to avoid OOM
    topk_per_detect: int = 10,          # keep top K detections each detect frame

    # ---- memory controls ----
    sam2_size: str = "small",           # tiny/small/base_plus/large
    max_side: int = 720,                # resize frames (0=disable)
    add_existing_each_detect: bool = False,  # inject prompt again for matched IDs? (False prevents OOM)
):
    """
    OOM-safe pipeline:
      1) video -> resized frames (max_side) + stride
      2) init SAM2 video state
      3) every N frames: GroundingDINO -> boxes -> SAM2 image predictor -> masks
         - match by IoU (and label) to reuse obj_id OR create new
         - IMPORTANT: only add prompt when it's a NEW object (by default)
      4) propagate in video
      5) render annotated frames -> output video
      6) export JSON report
    """
    assert prompt_type in ["point", "box", "mask"]

    # load models (and reuse)
    load_models(sam2_size=sam2_size)

    device = _MODEL["device"]
    processor = _MODEL["processor"]
    grounding_model = _MODEL["grounding_model"]
    video_predictor = _MODEL["video_predictor"]
    image_predictor = _MODEL["image_predictor"]

    tmp_root = tempfile.mkdtemp(prefix="findmythings_")
    frames_dir = Path(tmp_root) / "frames"
    out_dir = Path(tmp_root) / "annotated_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) extract frames
    n_frames = _extract_frames_to_dir(video_path, frames_dir, stride=stride, max_side=max_side)
    if n_frames <= 0:
        shutil.rmtree(tmp_root, ignore_errors=True)
        raise RuntimeError("No frames extracted. Check input video format.")

    frame_names = sorted([p.name for p in frames_dir.glob("*.jpg")], key=lambda x: int(Path(x).stem))
    if len(frame_names) == 0:
        shutil.rmtree(tmp_root, ignore_errors=True)
        raise RuntimeError("No extracted frame files found.")

    # 2) init state
    inference_state = video_predictor.init_state(video_path=str(frames_dir))

    detect_every_n_frames = max(1, int(detect_every_n_frames))
    max_objects = max(1, int(max_objects))
    topk_per_detect = max(1, int(topk_per_detect))

    # 3) full-video detection (sparse)
    next_obj_id = 1
    id_to_name = {}   # obj_id -> label string
    last_bbox = {}    # obj_id -> xyxy

    # NOTE: We only add prompt for NEW objects by default -> lower memory
    # If you want refresh, enable add_existing_each_detect=True
    created_ids = set()

    # For stable matching, also require label match when possible
    def _match_existing(new_bbox, new_label):
        best_id = None
        best_iou = 0.0
        for oid, old_bbox in last_bbox.items():
            # label constraint (avoid merging different classes)
            old_label = id_to_name.get(oid, None)
            if old_label is not None and old_label != new_label:
                continue
            iou = _bbox_iou_xyxy(new_bbox, old_bbox)
            if iou > best_iou:
                best_iou = iou
                best_id = oid
        return best_id, best_iou

    with torch.inference_mode():
        for frame_idx in range(0, len(frame_names), detect_every_n_frames):
            if len(id_to_name) >= max_objects:
                break  # hard cap

            img_path = str(frames_dir / frame_names[frame_idx])
            image_pil = Image.open(img_path).convert("RGB")

            # GroundingDINO detect
            inputs = processor(images=image_pil, text=text_prompt, return_tensors="pt").to(device)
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
            scores = results[0].get("scores", None)
            if scores is not None:
                scores = scores.detach().cpu().numpy()

            if boxes.shape[0] == 0:
                continue

            # keep topK (avoid too many objects -> OOM)
            if scores is not None and len(scores) > topk_per_detect:
                order = np.argsort(scores)[::-1][:topk_per_detect]
                boxes = boxes[order]
                labels = [labels[i] for i in order.tolist()]
            elif boxes.shape[0] > topk_per_detect:
                boxes = boxes[:topk_per_detect]
                labels = labels[:topk_per_detect]

            # segmentation for these boxes on this frame
            image_predictor.set_image(np.array(image_pil))
            masks, _, _ = image_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=boxes,
                multimask_output=False,
            )
            if masks.ndim == 4:
                masks = masks.squeeze(1)  # (n,H,W)

            det_bboxes = sv.mask_to_xyxy(masks.astype(bool))  # (n,4)

            for j in range(masks.shape[0]):
                if len(id_to_name) >= max_objects:
                    break

                new_bbox = det_bboxes[j].tolist()
                new_label = labels[j]
                new_mask = masks[j].astype(bool)

                best_id, best_iou = _match_existing(new_bbox, new_label)

                is_new = False
                if best_id is not None and best_iou >= float(match_iou_threshold):
                    obj_id = int(best_id)
                else:
                    obj_id = int(next_obj_id)
                    next_obj_id += 1
                    is_new = True
                    id_to_name[obj_id] = new_label

                last_bbox[obj_id] = new_bbox

                # Decide whether to inject prompt into SAM2 video predictor
                # - NEW objects: always inject
                # - EXISTING objects: inject only if add_existing_each_detect is True
                if (is_new and obj_id not in created_ids) or (add_existing_each_detect and obj_id in created_ids):
                    created_ids.add(obj_id)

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

    if len(created_ids) == 0:
        shutil.rmtree(tmp_root, ignore_errors=True)
        raise RuntimeError("No object detected in entire video. Try lower thresholds or change prompt.")

    # IMPORTANT: free cache before propagation
    if device == "cuda":
        torch.cuda.empty_cache()

    # 4) propagate (this is the heavy step)
    video_segments = {}
    with torch.inference_mode():
        for out_frame_idx, out_obj_ids, out_mask_logits in tqdm(
            video_predictor.propagate_in_video(inference_state),
            desc="propagate in video",
            total=len(frame_names)
        ):
            video_segments[out_frame_idx] = {
                int(out_obj_id): (out_mask_logits[i] > 0.0).detach().cpu().numpy()
                for i, out_obj_id in enumerate(out_obj_ids)
            }

    # 5) visualize + report stats
    appear_count = {i: 0 for i in created_ids}
    first_seen = {i: None for i in created_ids}
    last_seen = {i: None for i in created_ids}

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

        for oid in object_ids:
            if oid in appear_count:
                appear_count[oid] += 1
                if first_seen[oid] is None:
                    first_seen[oid] = frame_idx
                last_seen[oid] = frame_idx

        annotated = box_annotator.annotate(scene=img.copy(), detections=detections)
        labels = [f"{id_to_name.get(i, f'obj_{i}')} ({i})" for i in object_ids]
        annotated = label_annotator.annotate(annotated, detections=detections, labels=labels)
        annotated = mask_annotator.annotate(scene=annotated, detections=detections)

        cv2.imwrite(str(out_dir / f"annotated_{frame_idx:05d}.jpg"), annotated)

    # 6) output video
    out_video = str(Path(tmp_root) / "tracked.mp4")
    create_video_from_images(str(out_dir), out_video)

    # 7) json report
    report = []
    for oid in sorted(list(created_ids)):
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
            "max_objects": int(max_objects),
            "topk_per_detect": int(topk_per_detect),
            "sam2_size": sam2_size,
            "max_side": int(max_side),
            "objects": report,
        }, f, ensure_ascii=False, indent=2)

    return out_video, report_path


def ui_run(video_file, text_prompt, prompt_type, box_th, text_th, stride,
           detect_every, match_iou, max_objects, topk_per_detect, sam2_size, max_side):
    return run_tracking(
        video_path=video_file,
        text_prompt=text_prompt,
        prompt_type=prompt_type,
        box_threshold=float(box_th),
        text_threshold=float(text_th),
        stride=int(stride),
        detect_every_n_frames=int(detect_every),
        match_iou_threshold=float(match_iou),
        max_objects=int(max_objects),
        topk_per_detect=int(topk_per_detect),
        sam2_size=str(sam2_size),
        max_side=int(max_side),
        add_existing_each_detect=False,  # OOM-safe default
    )


with gr.Blocks(title="Find-My-Things (Grounded-SAM-2) - Full Video Detect") as demo:
    gr.Markdown(
        "## Find-My-Things：文本找物 + 视频跟踪（Grounded-SAM-2）\n"
        "输入视频和文本提示（例如：`keys. wallet. phone.`），输出带分割掩码的跟踪视频与 JSON 报告。\n\n"
        "**本版本支持全视频检测（每 N 帧检测一次）并自动把新出现的目标加入跟踪，同时默认开启 OOM 安全策略。**\n\n"
        "推荐：多人/企鹅这种多目标场景，优先用 **SAM2 small + Max Side=720 + Max Objects<=8**。"
    )

    with gr.Row():
        video_in = gr.Video(label="Upload Video (mp4)", sources=["upload"])

        with gr.Column():
            prompt = gr.Textbox(label="Text Prompt", value="person.")
            prompt_type = gr.Radio(["box", "mask", "point"], value="box", label="Prompt Type for SAM2 Video")
            box_th = gr.Slider(0.05, 0.8, value=0.35, step=0.05, label="Box Threshold")
            text_th = gr.Slider(0.05, 0.8, value=0.25, step=0.05, label="Text Threshold")

            stride = gr.Slider(1, 5, value=1, step=1, label="Frame Stride (bigger=faster)")
            detect_every = gr.Slider(1, 30, value=5, step=1, label="Detect every N frames (1=every frame)")
            match_iou = gr.Slider(0.1, 0.9, value=0.55, step=0.05, label="Match IoU Threshold")

            max_objects = gr.Slider(1, 30, value=8, step=1, label="Max Objects (OOM safety cap)")
            topk_per_detect = gr.Slider(1, 50, value=10, step=1, label="TopK detections per detect frame")

            sam2_size = gr.Dropdown(
                choices=["tiny", "small", "base_plus", "large"],
                value="small",
                label="SAM2 Model Size (smaller=less VRAM)"
            )
            max_side = gr.Dropdown(
                choices=["0", "720", "960", "1280"],
                value="720",
                label="Resize frames max side (0=disable)"
            )

            run_btn = gr.Button("Run Tracking")

    out_video = gr.Video(label="Output Tracked Video")
    out_json = gr.File(label="Download results.json")

    run_btn.click(
        fn=ui_run,
        inputs=[video_in, prompt, prompt_type, box_th, text_th, stride,
                detect_every, match_iou, max_objects, topk_per_detect, sam2_size, max_side],
        outputs=[out_video, out_json],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
