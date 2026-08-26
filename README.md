# ComfyUI-OpenRouter

Custom ComfyUI nodes that talk to [OpenRouter](https://openrouter.ai) so you
can generate **text, images, video, and speech** (and transcribe audio)
from inside a ComfyUI workflow, using any model OpenRouter offers.

- Model dropdowns are pulled live from OpenRouter and labelled `FREE` or
  with the per-token / per-image price, so you can see cost before you run.
- Image / video / chat nodes have **dynamic inputs**: connect something
  into the first empty socket and a new empty one appears automatically,
  so you can chain in as many reference images (or context items) as you
  need.

## What's in the box

| Node | What it does |
|---|---|
| OpenRouter Chat / Text | Text generation / chat, with optional images, audio, or text plugged in as extra context |
| OpenRouter Image Generate | Text-to-image or image-to-image (via reference inputs), with resolution/aspect-ratio settings |
| OpenRouter Video Generate | Text-to-video or image-to-video, resolution/aspect-ratio/duration, waits for the clip and saves it |
| OpenRouter Text to Speech | Turns text into an AUDIO output |
| OpenRouter Transcribe | Turns an AUDIO input into text |

## 1. Get an OpenRouter API key

1. Go to https://openrouter.ai and sign up (free).
2. Go to https://openrouter.ai/keys and click **Create Key**.
3. Copy the key - it looks like `sk-or-v1-...`. Keep this private.
4. Add credit if you want to use paid models (free-labelled models don't
   need this, but do have low daily limits).

## 2. Install the node pack

You don't need to build or compile anything - it's plain Python files.

1. Find your ComfyUI folder, then open the `custom_nodes` folder inside it
   (e.g. `ComfyUI/custom_nodes`).
2. Copy the whole `ComfyUI-OpenRouter` folder (the one this README is in)
   into `custom_nodes`, so you end up with:
   `ComfyUI/custom_nodes/ComfyUI-OpenRouter/__init__.py` and so on.
3. Close ComfyUI if it's running, then start it again.
4. In the node search box, type `OpenRouter` - you should see the five
   nodes listed above. If you don't see them, check the ComfyUI startup
   console/terminal window for a red error message and re-check step 2.

No extra `pip install` is required - the pack only uses libraries ComfyUI
already ships with (PIL/Pillow, numpy, torch, and Python's built-in
networking/wave modules).

## 3. Give the nodes your API key

You have two options - pick whichever is easier for you:

**Option A - paste it into each node.** Every node has an `api_key` text
box at the top. Paste your key there. Simple, but you'll be repeating it
on every node.

**Option B - set it once as an environment variable** (recommended if you
use these nodes a lot): before you launch ComfyUI, set
`OPENROUTER_API_KEY` to your key, then leave the `api_key` box on every
node empty. How you set an environment variable depends on your OS/how you
launch ComfyUI - if you're not sure how, Option A is completely fine.

## 4. Using the nodes

- **Model dropdown**: pick a model. The label after `|` tells you the
  price - `FREE` means $0, otherwise you'll see the per-million-token or
  per-image rate.
- **model_override**: optional text box - if a model you want isn't in
  the dropdown yet (OpenRouter adds new ones often), type its exact id
  here (e.g. `openai/gpt-5.2`) and it will be used instead of the
  dropdown.
- **Dynamic inputs** (Chat's `context_1`, Image/Video's `ref_image_1`):
  connect a node into the first slot and a new empty slot appears below
  it automatically. Disconnect and the extra empty slots tidy themselves
  back down to one.
- **Video generation is slow** (30 seconds to several minutes). The node
  will sit there "running" while it waits - that's normal. It saves the
  finished `.mp4` into `ComfyUI/output/openrouter/` and also outputs the
  file path as text, in case you want to feed that path into another
  node (e.g. a video-loader node from another custom-node pack, if you
  have one installed).
- **Text to Speech**: if the voice sounds sped-up, slowed-down, or like
  static, try changing `pcm_sample_rate` (common values: 16000, 22050,
  24000, 44100) - different models return PCM audio at different rates
  and there's no universal way to detect that automatically.

## Troubleshooting

- **"No OpenRouter API key" error**: you left `api_key` blank on the node
  and didn't set the `OPENROUTER_API_KEY` environment variable either -
  do one of the two (see step 3).
- **"OpenRouter API error 400"**: usually means the model you picked
  doesn't support one of the settings you chose (e.g. a resolution it
  doesn't offer). Try a different resolution/aspect ratio, or a
  different model.
- **"OpenRouter API error 402"**: you're out of credit for a paid model -
  add credit at https://openrouter.ai/settings/credits or switch to a
  `FREE`-labelled model.
- **Model dropdown looks empty or outdated**: that list is fetched from
  OpenRouter when the node is created and cached for 10 minutes (and also
  saved to disk so it still works if you're offline for a moment). Just
  use `model_override` to type the id directly if you're in a hurry.
