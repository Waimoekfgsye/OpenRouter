import time
import urllib.request

from .openrouter_common import (
    get_api_key,
    model_choices,
    resolve_model,
    tensor_to_data_url,
    collect_dynamic_inputs,
    save_bytes_to_output,
    _request,
    _headers,
    API_BASE,
)

MAX_REF_SLOTS = 4
FALLBACK_VIDEO_MODELS = [
    "google/veo-3.1-fast  |  ?",
    "bytedance-seed/seedance-2.0-mini  |  ?",
]
RESOLUTIONS = ["480p", "720p", "1080p"]
ASPECT_RATIOS = ["16:9", "9:16", "1:1", "4:3", "3:4"]
TERMINAL_STATES = {"completed", "failed", "cancelled", "expired"}


def _get_json(url, api_key):
    req = urllib.request.Request(url, headers=_headers(api_key), method="GET")
    with urllib.request.urlopen(req, timeout=60) as resp:
        import json
        return json.loads(resp.read())


def _get_bytes(url, api_key):
    req = urllib.request.Request(url, headers=_headers(api_key, json_body=False), method="GET")
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.read()


class OpenRouterVideoGenerate:
    """Generate a short video through OpenRouter's async /videos API. This
    node submits the job, then blocks (polling every few seconds) until the
    clip is ready and saves it into ComfyUI's output/openrouter folder.
    Connect one or two images into ref_image_1 / ref_image_2 for
    image-to-video (used as first / last frame); anything after that is
    passed as a general reference image.
    """

    @classmethod
    def INPUT_TYPES(cls):
        req = {
            "api_key": ("STRING", {"default": "", "tooltip": "Leave blank to use the OPENROUTER_API_KEY environment variable instead."}),
            "model": (model_choices("video", FALLBACK_VIDEO_MODELS),),
            "model_override": ("STRING", {"default": ""}),
            "prompt": ("STRING", {"multiline": True, "default": "a golden retriever playing fetch on a sunny beach"}),
            "mode": (["text-to-video", "image-to-video (use ref_image inputs)"],),
            "resolution": (RESOLUTIONS,),
            "aspect_ratio": (ASPECT_RATIOS,),
            "duration": ("INT", {"default": 5, "min": 1, "max": 60}),
            "generate_audio": ("BOOLEAN", {"default": True}),
            "poll_interval_seconds": ("INT", {"default": 10, "min": 2, "max": 60}),
            "max_wait_minutes": ("INT", {"default": 10, "min": 1, "max": 60}),
        }
        opt = {}
        for i in range(1, MAX_REF_SLOTS + 1):
            opt[f"ref_image_{i}"] = ("IMAGE",)
        return {"required": req, "optional": opt}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("video_path", "job_id")
    FUNCTION = "generate"
    CATEGORY = "OpenRouter"

    def generate(self, api_key, model, model_override, prompt, mode, resolution,
                 aspect_ratio, duration, generate_audio, poll_interval_seconds,
                 max_wait_minutes, **kwargs):
        key = get_api_key(api_key)
        model_id = resolve_model(model, model_override)

        body = {
            "model": model_id,
            "prompt": prompt,
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
            "duration": duration,
            "generate_audio": generate_audio,
        }

        ref_images = collect_dynamic_inputs(kwargs, "ref_image")
        if ref_images:
            data_urls = []
            for image_tensor in ref_images:
                for i in range(image_tensor.shape[0]):
                    data_urls.append(tensor_to_data_url(image_tensor, i))

            # First image = first frame, second = last frame (image-to-video).
            # Anything beyond that is a general style/content reference.
            frame_images = []
            input_references = []
            for idx, url in enumerate(data_urls):
                entry = {"type": "image_url", "image_url": {"url": url}}
                if idx == 0:
                    frame_images.append({**entry, "frame_type": "first_frame"})
                elif idx == 1:
                    frame_images.append({**entry, "frame_type": "last_frame"})
                else:
                    input_references.append(entry)
            if frame_images:
                body["frame_images"] = frame_images
            if input_references:
                body["input_references"] = input_references

        submit = _request("POST", "/videos", key, body)
        job_id = submit.get("id", "")
        polling_url = submit.get("polling_url") or f"{API_BASE}/videos/{job_id}"
        status = submit.get("status", "pending")

        deadline = time.time() + max_wait_minutes * 60
        job = submit
        while status not in TERMINAL_STATES:
            if time.time() > deadline:
                raise RuntimeError(
                    f"OpenRouter video job {job_id} did not finish within "
                    f"{max_wait_minutes} minute(s). Last status: {status}."
                )
            time.sleep(poll_interval_seconds)
            job = _get_json(polling_url, key)
            status = job.get("status", status)

        if status != "completed":
            raise RuntimeError(f"OpenRouter video job {job_id} ended with status "
                                f"'{status}': {job.get('error')}")

        content_url = f"{API_BASE}/videos/{job_id}/content?index=0"
        raw = _get_bytes(content_url, key)
        path = save_bytes_to_output(raw, f"openrouter_video_{job_id}.mp4")
        return (path, job_id)


NODE_CLASS_MAPPINGS = {"OpenRouterVideoGenerate": OpenRouterVideoGenerate}
NODE_DISPLAY_NAME_MAPPINGS = {"OpenRouterVideoGenerate": "OpenRouter Video Generate"}
