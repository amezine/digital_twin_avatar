"""TensorFlow-free CLI runner for EchoMimicV3-preview (CUDA & ROCm compatible).

Wraps upstream antgroup/echomimic_v3's WanFunInpaintAudioPipeline with:
- Clean CLI arguments for arbitrary single image + WAV inputs
- OpenCV Haar-cascade face bounding-box detection (avoiding TensorFlow/RetinaFace)
- Sliding-window long-video generation with overlap crossfade
- Explicit VAE slicing/tiling and memory cleanup
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import tempfile
from pathlib import Path

import cv2
import librosa
import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from moviepy import AudioFileClip, VideoFileClip
from omegaconf import OmegaConf
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoTokenizer, Wav2Vec2Model, Wav2Vec2Processor


def detect_face_coords_opencv(image_path: Path) -> tuple[int, int, int, int, int, int]:
    """Detect the primary face bounding box using OpenCV Haar cascade (no TensorFlow).

    Returns:
        (y1, y2, x1, x2, height, width) matching EchoMimicV3's get_mask_coord format.
    """
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    h_img, w_img = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(cascade_path))
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48))

    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda box: int(box[2]) * int(box[3]))
        pad_x = int(w * 0.15)
        pad_y = int(h * 0.15)
        x1 = max(0, int(x) - pad_x)
        y1 = max(0, int(y) - pad_y)
        x2 = min(w_img, int(x + w) + pad_x)
        y2 = min(h_img, int(y + h) + pad_y)
        return y1, y2, x1, x2, h_img, w_img

    # Safe fallback: centered upper-half portrait box if Haar cascade misses a stylized/angled face
    x1 = int(w_img * 0.25)
    x2 = int(w_img * 0.75)
    y1 = int(h_img * 0.08)
    y2 = int(h_img * 0.52)
    return y1, y2, x1, x2, h_img, w_img


def get_sample_size(image: Image.Image, target_size: int) -> tuple[int, int]:
    width, height = image.size
    original_area = width * height
    default_area = target_size * target_size
    if default_area < original_area:
        ratio = math.sqrt(original_area / default_area)
        width = width / ratio // 16 * 16
        height = height / ratio // 16 * 16
    else:
        width = width // 16 * 16
        height = height // 16 * 16
    return max(int(height), 16), max(int(width), 16)


def get_ip_mask(coords: tuple[float, float, float, float, int, int]) -> torch.Tensor:
    y1, y2, x1, x2, h, w = coords
    grid_y, grid_x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    mask = (
        (grid_y.unsqueeze(-1) >= y1)
        & (grid_y.unsqueeze(-1) < y2)
        & (grid_x.unsqueeze(-1) >= x1)
        & (grid_x.unsqueeze(-1) < x2)
    )
    return mask.reshape(-1).float()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EchoMimicV3-preview on a single image+audio.")
    parser.add_argument("--echomimic-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--transformer-path", type=Path, required=True)
    parser.add_argument("--wav2vec-dir", type=Path, required=True)
    parser.add_argument("--image-path", type=Path, required=True)
    parser.add_argument("--audio-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--negative-prompt", type=str, default="")
    parser.add_argument("--sample-size", type=int, default=512)
    parser.add_argument("--num-inference-steps", type=int, default=20)
    parser.add_argument("--guidance-scale", type=float, default=4.0)
    parser.add_argument("--audio-guidance-scale", type=float, default=2.5)
    parser.add_argument("--partial-video-length", type=int, default=81)
    parser.add_argument("--overlap-video-length", type=int, default=8)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=43)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sys.path.insert(0, str(args.echomimic_dir.resolve()))

    from src.pipeline_wan_fun_inpaint_audio import WanFunInpaintAudioPipeline
    from src.utils import filter_kwargs, get_image_to_video_latent3, save_videos_grid
    from src.wan_image_encoder import CLIPModel
    from src.wan_text_encoder import WanT5EncoderModel
    from src.wan_transformer3d_audio import WanTransformerAudioMask3DModel
    from src.wan_vae import AutoencoderKLWan

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    cfg = OmegaConf.load(args.echomimic_dir / "config" / "config.yaml")

    transformer = WanTransformerAudioMask3DModel.from_pretrained(
        os.path.join(
            str(args.model_dir),
            cfg["transformer_additional_kwargs"].get("transformer_subpath", "transformer"),
        ),
        transformer_additional_kwargs=OmegaConf.to_container(cfg["transformer_additional_kwargs"]),
        torch_dtype=weight_dtype,
    )
    state_dict = (
        load_file(str(args.transformer_path))
        if str(args.transformer_path).endswith(".safetensors")
        else torch.load(str(args.transformer_path), map_location="cpu")
    )
    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    transformer.load_state_dict(state_dict, strict=False)

    vae = AutoencoderKLWan.from_pretrained(
        os.path.join(str(args.model_dir), cfg["vae_kwargs"].get("vae_subpath", "vae")),
        additional_kwargs=OmegaConf.to_container(cfg["vae_kwargs"]),
    ).to(weight_dtype)
    if hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    if hasattr(vae, "enable_tiling"):
        vae.enable_tiling()

    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(
            str(args.model_dir),
            cfg["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer"),
        )
    )
    text_encoder = WanT5EncoderModel.from_pretrained(
        os.path.join(
            str(args.model_dir),
            cfg["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder"),
        ),
        additional_kwargs=OmegaConf.to_container(cfg["text_encoder_kwargs"]),
        torch_dtype=weight_dtype,
    ).eval()
    clip_image_encoder = (
        CLIPModel.from_pretrained(
            os.path.join(
                str(args.model_dir),
                cfg["image_encoder_kwargs"].get("image_encoder_subpath", "image_encoder"),
            )
        )
        .to(weight_dtype)
        .eval()
    )

    scheduler = FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(
            FlowMatchEulerDiscreteScheduler,
            OmegaConf.to_container(cfg["scheduler_kwargs"]),
        )
    )

    pipeline = WanFunInpaintAudioPipeline(
        transformer=transformer,
        vae=vae,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        scheduler=scheduler,
        clip_image_encoder=clip_image_encoder,
    )
    pipeline.to(device=device)

    wav2vec_processor = Wav2Vec2Processor.from_pretrained(str(args.wav2vec_dir))
    wav2vec_model = Wav2Vec2Model.from_pretrained(str(args.wav2vec_dir)).eval()
    wav2vec_model.requires_grad_(False)

    ref_img = Image.open(args.image_path).convert("RGB")
    y1, y2, x1, x2, h_orig, w_orig = detect_face_coords_opencv(args.image_path)

    audio_clip = AudioFileClip(str(args.audio_path))
    wav_16k, _ = librosa.load(str(args.audio_path), sr=16000)
    input_values = wav2vec_processor(wav_16k, sampling_rate=16000, return_tensors="pt").input_values
    with torch.no_grad():
        audio_features = wav2vec_model(input_values).last_hidden_state.squeeze(0)
    audio_embeds = audio_features.unsqueeze(0).to(device=device, dtype=weight_dtype)

    t_ratio = vae.config.temporal_compression_ratio
    video_length = int(audio_clip.duration * args.fps)
    video_length = int((video_length - 1) // t_ratio * t_ratio) + 1 if video_length > 1 else 1

    sample_height, sample_width = get_sample_size(ref_img, args.sample_size)
    downratio = math.sqrt(sample_height * sample_width / h_orig / w_orig)
    coords = (
        y1 * downratio // 16,
        y2 * downratio // 16,
        x1 * downratio // 16,
        x2 * downratio // 16,
        sample_height // 16,
        sample_width // 16,
    )
    ip_mask = get_ip_mask(coords).unsqueeze(0)
    ip_mask = torch.cat([ip_mask] * 3).to(device=device, dtype=weight_dtype)

    partial_len = int((args.partial_video_length - 1) // t_ratio * t_ratio) + 1
    overlap_len = args.overlap_video_length
    generator = torch.Generator(device=device).manual_seed(args.seed)

    _, _, clip_image = get_image_to_video_latent3(
        ref_img,
        None,
        video_length=partial_len,
        sample_size=[sample_height, sample_width],
    )

    init_frames = 0
    last_frames = partial_len
    new_sample = None
    mix_ratio = torch.linspace(0, 1, steps=overlap_len).view(1, 1, -1, 1, 1)
    current_ref: Image.Image | list[Image.Image] = ref_img

    stride = max(1, partial_len - overlap_len)
    total_windows = (
        1 if video_length <= partial_len else 1 + math.ceil((video_length - partial_len) / stride)
    )
    window_index = 0

    with torch.no_grad():
        while init_frames < video_length:
            window_index += 1
            if last_frames >= video_length:
                partial_len = video_length - init_frames
                partial_len = (
                    int((partial_len - 1) // t_ratio * t_ratio) + 1 if partial_len > 1 else 1
                )
                if partial_len <= 0:
                    break
            end_frame = min(video_length, init_frames + partial_len)
            print(
                f"[preview] Window {window_index}/{total_windows} "
                f"(frames {init_frames}..{end_frame}/{video_length})",
                flush=True,
            )

            input_video, input_video_mask, _ = get_image_to_video_latent3(
                current_ref,
                None,
                video_length=partial_len,
                sample_size=[sample_height, sample_width],
            )
            partial_audio = audio_embeds[:, init_frames * 2 : (init_frames + partial_len) * 2]

            sample = pipeline(
                args.prompt,
                num_frames=partial_len,
                negative_prompt=args.negative_prompt,
                audio_embeds=partial_audio,
                audio_scale=1.0,
                ip_mask=ip_mask,
                use_un_ip_mask=False,
                height=sample_height,
                width=sample_width,
                generator=generator,
                neg_scale=1.5,
                neg_steps=2,
                use_dynamic_cfg=True,
                use_dynamic_acfg=True,
                guidance_scale=args.guidance_scale,
                audio_guidance_scale=args.audio_guidance_scale,
                num_inference_steps=args.num_inference_steps,
                video=input_video,
                mask_video=input_video_mask,
                clip_image=clip_image,
                cfg_skip_ratio=0,
                shift=5.0,
                use_longvideo_cfg=False,
                overlap_video_length=overlap_len,
                partial_video_length=partial_len,
            ).videos

            if init_frames != 0 and new_sample is not None:
                new_sample[:, :, -overlap_len:] = (
                    new_sample[:, :, -overlap_len:] * (1 - mix_ratio)
                    + sample[:, :, :overlap_len] * mix_ratio
                )
                new_sample = torch.cat([new_sample, sample[:, :, overlap_len:]], dim=2)
                sample = new_sample
            else:
                new_sample = sample

            if last_frames >= video_length:
                break

            current_ref = [
                Image.fromarray(
                    (sample[0, :, i].transpose(0, 1).transpose(1, 2) * 255).numpy().astype(np.uint8)
                )
                for i in range(-overlap_len, 0)
            ]
            init_frames += partial_len - overlap_len
            last_frames = init_frames + partial_len

    assert new_sample is not None
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
        tmp_video = Path(tmp_file.name)

    try:
        save_videos_grid(new_sample[:, :, :video_length], str(tmp_video), fps=args.fps)
        video_clip = VideoFileClip(str(tmp_video))
        trimmed_audio = audio_clip.subclipped(0, min(audio_clip.duration, video_length / args.fps))
        final_clip = video_clip.with_audio(trimmed_audio)
        final_clip.write_videofile(
            str(args.output_path),
            codec="libx264",
            audio_codec="aac",
            threads=2,
        )
        video_clip.close()
        audio_clip.close()
    finally:
        tmp_video.unlink(missing_ok=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"Saved preview video to {args.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
