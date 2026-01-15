import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # Grounded-SAM-2 根目录
sys.path.insert(0, str(ROOT))
import os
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

    # speed settings (same idea as demo script)
    if device == "cuda":
        torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    # SAM2
    video_predictor = build_sam2_video_predictor(sam2_cfg, sam2_ckpt)
    sam2_image_model = build_sam2(sam2_cfg, sam2_ckpt)
    image_predictor = SAM2ImagePredictor(sam2_image_model)

    # GroundingDINO (HF)
    processor = AutoProcessor.from_pretrained(grounding_model_id)
    grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(grounding_model_id).to(device)

    _MODEL["processor"] = processor
    _MODEL["grounding_model"] = grounding_model
    _MODEL["video_predictor"] = video_predictor
    _MODEL["image_predictor"] = image_predictor
    _MODEL["ready"] = True


def run_tracking(
    video_path: str,
    text_prompt: str,
    prompt_type: str = "box",  # "point" | "box" | "mask"
    box_threshold: float = 0.4,
    text_threshold: float = 0.3,
    stride: int = 1,
):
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
    frame_generator = sv.get_video_frames_generator(video_path, stride=stride, start=0, end=None)
    with sv.ImageSink(
        target_dir_path=frames_dir,
        overwrite=True,
        image_name_pattern="{:05d}.jpg"
    ) as sink:
        for frame in tqdm(frame_generator, desc="Extracting video frames"):
            sink.save_image(frame)

    frame_names = sorted([p.name for p in frames_dir.glob("*.jpg")], key=lambda x: int(Path(x).stem))
    if len(frame_names) == 0:
        raise RuntimeError("No frames extracted. Check input video / ffmpeg.")

    # 2) init SAM2 video state
    inference_state = video_predictor.init_state(video_path=str(frames_dir))
    ann_frame_idx = 0

    # 3) grounding on first frame
    img_path = str(frames_dir / frame_names[ann_frame_idx])
    image_pil = Image.open(img_path).convert("RGB")

    inputs = processor(images=image_pil, text=text_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = grounding_model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[image_pil.size[::-1]],
    )

    input_boxes = results[0]["boxes"].detach().cpu().numpy()
    class_names = results[0]["labels"]
    scores = results[0]["scores"].detach().cpu().numpy().tolist()

    if input_boxes.shape[0] == 0:
        # clean tmp and return
        shutil.rmtree(tmp_root, ignore_errors=True)
        raise RuntimeError("No object detected. Try lower thresholds or change prompt.")

    # 4) SAM2 image predictor -> masks on first frame
    image_predictor.set_image(np.array(image_pil))
    masks, _, _ = image_predictor.predict(
        point_coords=None,
        point_labels=None,
        box=input_boxes,
        multimask_output=False,
    )
    if masks.ndim == 4:
        masks = masks.squeeze(1)  # (n, H, W)

    # 5) register prompts to video predictor
    if prompt_type == "point":
        all_points = sample_points_from_masks(masks=masks, num_points=10)
        for obj_id, points in enumerate(all_points, start=1):
            labels = np.ones((points.shape[0],), dtype=np.int32)
            video_predictor.add_new_points_or_box(
                inference_state=inference_state,
                frame_idx=ann_frame_idx,
                obj_id=obj_id,
                points=points,
                labels=labels,
            )
    elif prompt_type == "box":
        for obj_id, box in enumerate(input_boxes, start=1):
            video_predictor.add_new_points_or_box(
                inference_state=inference_state,
                frame_idx=ann_frame_idx,
                obj_id=obj_id,
                box=box,
            )
    else:  # mask
        for obj_id, mask in enumerate(masks, start=1):
            video_predictor.add_new_mask(
                inference_state=inference_state,
                frame_idx=ann_frame_idx,
                obj_id=obj_id,
                mask=mask,
            )

    # 6) propagate
    video_segments = {}
    for out_frame_idx, out_obj_ids, out_mask_logits in video_predictor.propagate_in_video(inference_state):
        video_segments[out_frame_idx] = {
            int(out_obj_id): (out_mask_logits[i] > 0.0).detach().cpu().numpy()
            for i, out_obj_id in enumerate(out_obj_ids)
        }

    # 7) visualize + dump frames + analytics
    id_to_name = {i: name for i, name in enumerate(class_names, start=1)}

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
        masks_cat = np.concatenate(masks_list, axis=0)  # (n, H, W)

        detections = sv.Detections(
            xyxy=sv.mask_to_xyxy(masks_cat),
            mask=masks_cat,
            class_id=np.array(object_ids, dtype=np.int32),
        )

        # analytics
        for oid in object_ids:
            appear_count[oid] += 1
            if first_seen[oid] is None:
                first_seen[oid] = frame_idx
            last_seen[oid] = frame_idx

        annotated = box_annotator.annotate(scene=img.copy(), detections=detections)
        labels = [f"{id_to_name[i]} ({i})" for i in object_ids]
        annotated = label_annotator.annotate(annotated, detections=detections, labels=labels)
        annotated = mask_annotator.annotate(scene=annotated, detections=detections)

        cv2.imwrite(str(out_dir / f"annotated_{frame_idx:05d}.jpg"), annotated)

    # 8) frames -> video
    out_video = str(Path(tmp_root) / "tracked.mp4")
    create_video_from_images(str(out_dir), out_video)

    # 9) json report
    report = []
    for oid in sorted(id_to_name.keys()):
        report.append({
            "object_id": oid,
            "name": id_to_name[oid],
            "appear_frames": appear_count[oid],
            "first_seen_frame": first_seen[oid],
            "last_seen_frame": last_seen[oid],
        })

    report_path = str(Path(tmp_root) / "results.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({
            "video_path": video_path,
            "text_prompt": text_prompt,
            "box_threshold": box_threshold,
            "text_threshold": text_threshold,
            "prompt_type": prompt_type,
            "stride": stride,
            "objects": report,
        }, f, ensure_ascii=False, indent=2)

    return out_video, report_path


def ui_run(video_file, text_prompt, prompt_type, box_th, text_th, stride):
    out_video, out_json = run_tracking(
        video_path=video_file,
        text_prompt=text_prompt,
        prompt_type=prompt_type,
        box_threshold=box_th,
        text_threshold=text_th,
        stride=int(stride),
    )
    return out_video, out_json


with gr.Blocks(title="Find-My-Things (Grounded-SAM-2)") as demo:
    gr.Markdown(
        "## Find-My-Things：文本找物 + 视频跟踪（Grounded-SAM-2）\n"
        "输入视频和文本提示（例如：`keys. wallet. phone.`），输出带分割掩码的跟踪视频与 JSON 报告。"
    )

    with gr.Row():
        video_in = gr.Video(label="Upload Video (mp4)", sources=["upload"])
        with gr.Column():
            prompt = gr.Textbox(label="Text Prompt", value="keys. wallet. phone.")
            prompt_type = gr.Radio(["box", "mask", "point"], value="box", label="Prompt Type for SAM2 Video")
            box_th = gr.Slider(0.05, 0.8, value=0.4, step=0.05, label="Box Threshold")
            text_th = gr.Slider(0.05, 0.8, value=0.3, step=0.05, label="Text Threshold")
            stride = gr.Slider(1, 5, value=1, step=1, label="Frame Stride (bigger=faster)")

            run_btn = gr.Button("Run Tracking")

    out_video = gr.Video(label="Output Tracked Video")
    out_json = gr.File(label="Download results.json")

    run_btn.click(
        fn=ui_run,
        inputs=[video_in, prompt, prompt_type, box_th, text_th, stride],
        outputs=[out_video, out_json],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)
