from .openrouter_common import (
    get_api_key,
    model_choices,
    resolve_model,
    tensor_to_data_url,
    data_url_to_tensor,
    stack_tensors,
    collect_dynamic_inputs,
    _request,
)

MAX_REF_SLOTS = 4
FALLBACK_IMAGE_MODELS = [
    "google/gemini-2.5-flash-image  |  ?",
    "bytedance-seed/seedream-4.5  |  ?",
    "black-forest-labs/flux.2-pro  |  ?",
]
RESOLUTIONS = ["1K", "2K", "4K"]
ASPECT_RATIOS = ["1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3", "21:9"]


class OpenRouterImageGenerate:
    """Generate (or edit) images through OpenRouter's unified /images
    endpoint. Connect images into 'ref_image_1' for image-to-image /
    composition work - a new empty ref slot appears each time you fill one,
    up to four references.
    """

    @classmethod
    def INPUT_TYPES(cls):
        req = {
            "api_key": ("STRING", {"default": "", "tooltip": "Leave blank to use the OPENROUTER_API_KEY environment variable instead."}),
            "model": (model_choices("image", FALLBACK_IMAGE_MODELS),),
            "model_override": ("STRING", {"default": ""}),
            "prompt": ("STRING", {"multiline": True, "default": "a red panda astronaut floating in space, studio lighting"}),
            "mode": (["text-to-image", "image-to-image / composition (use ref_image inputs)"],),
            "resolution": (RESOLUTIONS,),
            "aspect_ratio": (ASPECT_RATIOS,),
            "n": ("INT", {"default": 1, "min": 1, "max": 10}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1, "tooltip": "0 = let the model pick a random seed."}),
        }
        opt = {}
        for i in range(1, MAX_REF_SLOTS + 1):
            opt[f"ref_image_{i}"] = ("IMAGE",)
        return {"required": req, "optional": opt}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "generate"
    CATEGORY = "OpenRouter"

    def generate(self, api_key, model, model_override, prompt, mode, resolution,
                 aspect_ratio, n, seed, **kwargs):
        key = get_api_key(api_key)
        model_id = resolve_model(model, model_override)

        body = {
            "model": model_id,
            "prompt": prompt,
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
            "n": n,
        }
        if seed:
            body["seed"] = seed

        refs = []
        for image_tensor in collect_dynamic_inputs(kwargs, "ref_image"):
            for i in range(image_tensor.shape[0]):
                refs.append({
                    "type": "image_url",
                    "image_url": {"url": tensor_to_data_url(image_tensor, i)},
                })
        if refs:
            body["input_references"] = refs

        result = _request("POST", "/images", key, body)
        data = result.get("data") or []
        if not data:
            raise RuntimeError(f"OpenRouter returned no images: {result}")

        tensors = []
        for item in data:
            b64 = item.get("b64_json")
            if not b64:
                continue
            media_type = item.get("media_type", "image/png")
            tensors.append(data_url_to_tensor(f"data:{media_type};base64,{b64}"))

        if not tensors:
            raise RuntimeError(f"OpenRouter response had no decodable images: {result}")

        return (stack_tensors(tensors),)


NODE_CLASS_MAPPINGS = {"OpenRouterImageGenerate": OpenRouterImageGenerate}
NODE_DISPLAY_NAME_MAPPINGS = {"OpenRouterImageGenerate": "OpenRouter Image Generate"}
