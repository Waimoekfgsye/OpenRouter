"""
Shared helpers for the ComfyUI-OpenRouter node pack.

Everything network/formatting related lives here so the individual node
files (nodes_text.py, nodes_image.py, nodes_video.py, nodes_audio.py) can
stay focused on ComfyUI plumbing.
"""

import base64
import io
import json
import os
import time
import wave
import urllib.request
import urllib.error

import numpy as np

API_BASE = "https://openrouter.ai/api/v1"
CACHE_TTL = 600  # seconds - how long a model list is considered fresh
_CACHE_FILE = os.path.join(os.path.dirname(__file__), ".model_cache.json")

_mem_cache = {}


# --------------------------------------------------------------------------
# Any-type marker so a single dynamic input socket can accept IMAGE, AUDIO,
# STRING, or anything else ComfyUI knows about. Used by the "context_N"
# sockets on the Chat node.
# --------------------------------------------------------------------------
class AnyType(str):
    def __ne__(self, other):
        return False

    def __eq__(self, other):
        return True

    def __hash__(self):
        return hash(str.__str__(self))


ANY = AnyType("*")


# --------------------------------------------------------------------------
# API key handling
# --------------------------------------------------------------------------
def get_api_key(widget_key: str = "") -> str:
    key = (widget_key or "").strip()
    if key:
        return key
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    raise RuntimeError(
        "No OpenRouter API key. Paste your key into the 'api_key' field on "
        "the node, or set an OPENROUTER_API_KEY environment variable before "
        "starting ComfyUI. Get a key at https://openrouter.ai/keys"
    )


def _headers(api_key, json_body=True):
    h = {
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": "https://github.com/comfyui-openrouter",
        "X-Title": "ComfyUI-OpenRouter",
    }
    if json_body:
        h["Content-Type"] = "application/json"
    return h


def _request(method, path, api_key="", body=None, timeout=120):
    url = f"{API_BASE}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=_headers(api_key), method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        try:
            msg = e.read().decode("utf-8", errors="ignore")
        except Exception:
            msg = str(e)
        raise RuntimeError(f"OpenRouter API error {e.code}: {msg}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"Could not reach OpenRouter ({url}): {e.reason}") from None


# --------------------------------------------------------------------------
# Model list + pricing label
# --------------------------------------------------------------------------
def _disk_cache_load():
    try:
        with open(_CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _disk_cache_save(cache):
    try:
        with open(_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f)
    except Exception:
        pass


def fetch_models(output_modality=None, api_key="", force=False):
    """Return the raw model list from GET /models, optionally filtered by
    output_modalities (e.g. 'text', 'image', 'video', 'audio', 'transcription').
    Cached in memory + on disk so a missing/expired key or a flaky network
    doesn't break the node's dropdown every time the UI refreshes.
    """
    key = output_modality or "all"
    now = time.time()

    cached = _mem_cache.get(key)
    if not force and cached and (now - cached["ts"] < CACHE_TTL):
        return cached["data"]

    path = "/models"
    if output_modality:
        path += f"?output_modalities={output_modality}"

    try:
        result = _request("GET", path, api_key)
        data = result.get("data", [])
        _mem_cache[key] = {"data": data, "ts": now}
        disk = _disk_cache_load()
        disk[key] = data
        _disk_cache_save(disk)
        return data
    except Exception:
        # Network down / no key yet -> fall back to whatever we saved last
        # time, so the node still shows a usable dropdown.
        disk = _disk_cache_load()
        if key in disk:
            return disk[key]
        return []


def _price_num(pricing, field):
    v = pricing.get(field)
    if v in (None, ""):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def format_model_label(model):
    """'openai/gpt-4o  |  in $2.50/M, out $10.00/M' or '...  |  FREE'"""
    mid = model.get("id", "unknown")
    pricing = model.get("pricing", {}) or {}
    fields = ("prompt", "completion", "request", "image")
    values = [_price_num(pricing, f) for f in fields]
    known = [v for v in values if v is not None]

    if known and all(v == 0.0 for v in known):
        label = "FREE"
    elif not known:
        label = "?"
    else:
        parts = []
        p = _price_num(pricing, "prompt")
        c = _price_num(pricing, "completion")
        img = _price_num(pricing, "image")
        req = _price_num(pricing, "request")
        if p:
            parts.append(f"in ${p * 1_000_000:.2f}/M")
        if c:
            parts.append(f"out ${c * 1_000_000:.2f}/M")
        if img:
            parts.append(f"${img:.4f}/img")
        if req:
            parts.append(f"${req:.4f}/req")
        label = ", ".join(parts) if parts else "PAID"

    return f"{mid}  |  {label}"


def label_to_model_id(label: str) -> str:
    """Reverse of format_model_label - pull the raw model id back out of
    the combo-box string. If the string doesn't look like one of our
    labels (e.g. the user typed a raw id into the override box), it's
    returned unchanged.
    """
    if "  |  " in label:
        return label.split("  |  ", 1)[0].strip()
    return label.strip()


def model_choices(output_modality, fallback):
    models = fetch_models(output_modality=output_modality)
    if not models:
        return fallback
    labels = sorted(format_model_label(m) for m in models)
    return labels


def resolve_model(model_choice: str, model_override: str) -> str:
    override = (model_override or "").strip()
    if override:
        return override
    return label_to_model_id(model_choice)


# --------------------------------------------------------------------------
# IMAGE <-> base64  (ComfyUI IMAGE tensors are [B, H, W, C] float32 0..1)
# --------------------------------------------------------------------------
def tensor_to_data_url(image_tensor, index=0, fmt="PNG"):
    from PIL import Image

    arr = image_tensor[index].detach().cpu().numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def data_url_to_tensor(data_url: str):
    import torch
    from PIL import Image

    if data_url.startswith("data:"):
        b64 = data_url.split(",", 1)[1]
    else:
        b64 = data_url
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    arr = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def stack_tensors(tensors):
    import torch

    if not tensors:
        return None
    max_h = max(t.shape[1] for t in tensors)
    max_w = max(t.shape[2] for t in tensors)
    padded = []
    for t in tensors:
        h, w = t.shape[1], t.shape[2]
        if h != max_h or w != max_w:
            pad = torch.zeros((t.shape[0], max_h, max_w, t.shape[3]), dtype=t.dtype)
            pad[:, :h, :w, :] = t
            t = pad
        padded.append(t)
    return torch.cat(padded, dim=0)


# --------------------------------------------------------------------------
# AUDIO <-> base64 wav  (ComfyUI AUDIO = {"waveform": [B,C,T] float32, "sample_rate": int})
# --------------------------------------------------------------------------
def audio_to_wav_b64(audio):
    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    wf = waveform[0].detach().cpu().numpy()  # [C, T]
    wf = np.clip(wf, -1.0, 1.0)
    pcm16 = (wf * 32767.0).astype(np.int16)
    channels = pcm16.shape[0]
    interleaved = pcm16.T.reshape(-1)  # [T, C] -> flat

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf_out:
        wf_out.setnchannels(channels)
        wf_out.setsampwidth(2)
        wf_out.setframerate(sample_rate)
        wf_out.writeframes(interleaved.tobytes())
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def wav_bytes_to_audio(raw: bytes):
    import torch

    with wave.open(io.BytesIO(raw), "rb") as wf_in:
        channels = wf_in.getnchannels()
        sample_rate = wf_in.getframerate()
        n_frames = wf_in.getnframes()
        sampwidth = wf_in.getsampwidth()
        frames = wf_in.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        # Fallback: treat as 32-bit PCM
        data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0

    data = data.reshape(-1, channels).T  # [C, T]
    tensor = torch.from_numpy(data).unsqueeze(0)  # [1, C, T]
    return {"waveform": tensor, "sample_rate": sample_rate}


# --------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------
def collect_dynamic_inputs(kwargs, prefix):
    """Pull ref_1, ref_2, ... (in order) out of a kwargs dict, skipping
    anything that wasn't connected (ComfyUI passes None for unconnected
    optional inputs).
    """
    items = []
    i = 1
    while True:
        key = f"{prefix}_{i}"
        if key not in kwargs:
            break
        val = kwargs[key]
        if val is not None:
            items.append(val)
        i += 1
    return items


def save_bytes_to_output(raw: bytes, filename: str, subfolder="openrouter"):
    import folder_paths

    out_dir = os.path.join(folder_paths.get_output_directory(), subfolder)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    with open(path, "wb") as f:
        f.write(raw)
    return path
