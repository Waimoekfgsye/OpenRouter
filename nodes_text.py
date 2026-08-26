import torch

from .openrouter_common import (
    ANY,
    get_api_key,
    model_choices,
    resolve_model,
    tensor_to_data_url,
    audio_to_wav_b64,
    collect_dynamic_inputs,
    _request,
)

MAX_CONTEXT_SLOTS = 6
FALLBACK_TEXT_MODELS = [
    "openai/gpt-4o-mini  |  ?",
    "google/gemini-2.5-flash  |  ?",
    "meta-llama/llama-3.1-8b-instruct:free  |  FREE",
]


class OpenRouterChat:
    """Text / chat generation through OpenRouter, with any number of extra
    context inputs (images, audio, or plain text/strings from other nodes).
    Connect something into 'context_1' and a new empty 'context_2' socket
    appears automatically - keep chaining as many as you need.
    """

    @classmethod
    def INPUT_TYPES(cls):
        req = {
            "api_key": ("STRING", {"default": "", "tooltip": "Leave blank to use the OPENROUTER_API_KEY environment variable instead."}),
            "model": (model_choices("text", FALLBACK_TEXT_MODELS),),
            "model_override": ("STRING", {"default": "", "tooltip": "Optional: type an exact OpenRouter model id here to skip the dropdown above."}),
            "prompt": ("STRING", {"multiline": True, "default": "Describe what you want the model to do."}),
            "system_prompt": ("STRING", {"multiline": True, "default": ""}),
            "mode": (["chat text", "force JSON output"],),
            "max_tokens": ("INT", {"default": 1024, "min": 1, "max": 200000}),
            "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
        }
        opt = {}
        for i in range(1, MAX_CONTEXT_SLOTS + 1):
            opt[f"context_{i}"] = (ANY,)
        return {"required": req, "optional": opt}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "generate"
    CATEGORY = "OpenRouter"

    def _part_from_value(self, value):
        parts = []
        if torch.is_tensor(value) and value.dim() == 4:
            for i in range(value.shape[0]):
                parts.append({"type": "image_url", "image_url": {"url": tensor_to_data_url(value, i)}})
        elif isinstance(value, dict) and "waveform" in value and "sample_rate" in value:
            parts.append({
                "type": "input_audio",
                "input_audio": {"data": audio_to_wav_b64(value), "format": "wav"},
            })
        elif isinstance(value, str):
            parts.append({"type": "text", "text": value})
        else:
            parts.append({"type": "text", "text": str(value)})
        return parts

    def generate(self, api_key, model, model_override, prompt, system_prompt, mode,
                 max_tokens, temperature, **kwargs):
        key = get_api_key(api_key)
        model_id = resolve_model(model, model_override)

        content = [{"type": "text", "text": prompt}]
        for value in collect_dynamic_inputs(kwargs, "context"):
            content.extend(self._part_from_value(value))

        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": content})

        body = {
            "model": model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if mode == "force JSON output":
            body["response_format"] = {"type": "json_object"}

        result = _request("POST", "/chat/completions", key, body)
        choices = result.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenRouter returned no choices: {result}")
        message = choices[0].get("message", {})
        out = message.get("content", "")
        if isinstance(out, list):
            out = "".join(p.get("text", "") for p in out if isinstance(p, dict))
        return (out,)


NODE_CLASS_MAPPINGS = {"OpenRouterChat": OpenRouterChat}
NODE_DISPLAY_NAME_MAPPINGS = {"OpenRouterChat": "OpenRouter Chat / Text"}
