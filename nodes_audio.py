import base64
import urllib.request

from .openrouter_common import (
    get_api_key,
    model_choices,
    resolve_model,
    audio_to_wav_b64,
    wav_bytes_to_audio,
    _request,
    _headers,
    API_BASE,
)

FALLBACK_SPEECH_MODELS = [
    "openai/gpt-4o-mini-tts  |  ?",
    "google/gemini-2.5-flash-tts  |  ?",
]
FALLBACK_TRANSCRIBE_MODELS = [
    "openai/whisper-large-v3  |  ?",
    "openai/gpt-4o-mini-transcribe  |  ?",
]


class OpenRouterTextToSpeech:
    """Text-to-speech through OpenRouter's /audio/speech endpoint. Requests
    raw PCM back and wraps it into a ComfyUI AUDIO output - if the audio
    sounds wrong (too fast/slow, static), the model's actual PCM sample
    rate probably differs from the 'pcm_sample_rate' widget; adjust it to
    match.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {"default": "", "tooltip": "Leave blank to use the OPENROUTER_API_KEY environment variable instead."}),
                "model": (model_choices("audio", FALLBACK_SPEECH_MODELS),),
                "model_override": ("STRING", {"default": ""}),
                "text": ("STRING", {"multiline": True, "default": "Hello from OpenRouter."}),
                "voice": ("STRING", {"default": "alloy", "tooltip": "Voice name - depends on the chosen model, e.g. alloy/echo/fable/onyx/nova/shimmer for OpenAI models."}),
                "speed": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.05}),
                "pcm_sample_rate": ("INT", {"default": 24000, "min": 8000, "max": 48000}),
                "pcm_channels": ("INT", {"default": 1, "min": 1, "max": 2}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "OpenRouter"

    def generate(self, api_key, model, model_override, text, voice, speed,
                 pcm_sample_rate, pcm_channels):
        key = get_api_key(api_key)
        model_id = resolve_model(model, model_override)

        body = {
            "model": model_id,
            "input": text,
            "voice": voice,
            "response_format": "pcm",
            "speed": speed,
        }

        req = urllib.request.Request(
            f"{API_BASE}/audio/speech",
            data=__import__("json").dumps(body).encode("utf-8"),
            headers=_headers(key),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw_pcm = resp.read()

        # Wrap headerless 16-bit PCM into a WAV container ComfyUI can use.
        import io
        import wave
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(pcm_channels)
            w.setsampwidth(2)
            w.setframerate(pcm_sample_rate)
            w.writeframes(raw_pcm)

        audio = wav_bytes_to_audio(buf.getvalue())
        return (audio,)


class OpenRouterTranscribe:
    """Speech-to-text through OpenRouter's /audio/transcriptions endpoint."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {"default": "", "tooltip": "Leave blank to use the OPENROUTER_API_KEY environment variable instead."}),
                "model": (model_choices("transcription", FALLBACK_TRANSCRIBE_MODELS),),
                "model_override": ("STRING", {"default": ""}),
                "audio": ("AUDIO",),
                "language": ("STRING", {"default": "", "tooltip": "Optional ISO language hint, e.g. 'en' or 'my'. Leave blank to auto-detect."}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "transcribe"
    CATEGORY = "OpenRouter"

    def transcribe(self, api_key, model, model_override, audio, language):
        key = get_api_key(api_key)
        model_id = resolve_model(model, model_override)

        body = {
            "model": model_id,
            "input_audio": {"data": audio_to_wav_b64(audio), "format": "wav"},
        }
        if language.strip():
            body["language"] = language.strip()

        result = _request("POST", "/audio/transcriptions", key, body)
        return (result.get("text", ""),)


NODE_CLASS_MAPPINGS = {
    "OpenRouterTextToSpeech": OpenRouterTextToSpeech,
    "OpenRouterTranscribe": OpenRouterTranscribe,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "OpenRouterTextToSpeech": "OpenRouter Text to Speech",
    "OpenRouterTranscribe": "OpenRouter Transcribe (Speech to Text)",
}
