# Stable Diffusion Subject Extract

Separate a main subject from its background in **Forge-family WebUIs** using BiRefNet. The subject can be a person, animal, product, vehicle or another prominent foreground object.

## Outputs

- **Subject PNG:** the extracted subject on a transparent background.
- **Mask PNG:** a greyscale mask, with the subject in white and the background in black.
- **Background PNG:** the scene with the subject removed and the resulting area filled from nearby pixels.

The background fill is a smooth continuation of the surroundings, not generative inpainting. When the subject occupies most of the frame, the filled area may look like a soft patch. For a clean plate, use the extracted mask with an inpainting workflow.

![Original, extracted subject, mask and filled background](docs/example.webp)

## Install

Copy this folder into `extensions/sd-subject-extract/` and restart the WebUI. The included installer handles the required Python packages when they are missing. BiRefNet weights are downloaded from Hugging Face on first use. torch 2.16 works too, also where the WebUI ships a `timm` older than 1.0.25.

## Use it

<img src="docs/panel.webp" width="560" alt="The Subject Extract panel">

### After txt2img or img2img

1. Enable **Subject Extract** in the generation panel.
2. Choose a model and select the outputs you need.
3. Generate as usual.

The extension runs after the other image-processing extensions. Results can be shown in the gallery and saved to a `subject-extract` folder next to the WebUI's output folders.

### From PNG Info

Drop an image into **PNG Info** and use the **Subject Extract** panel. If that WebUI does not provide a suitable panel there, the extension creates a separate **Subject Extract** tab. PNG Info results are saved under `outputs/subject-extract` by default.

The saved files can retain the source image's generation parameters as PNG text metadata. Turn off **Keep the image's generation parameters** to omit them. The source seed is included in the output filenames when available, and the results note whether generation parameters were present.

## Models

| Model | When to use it |
|---|---|
| **BiRefNet (general, best)** | Default choice for general subject extraction. |
| **BiRefNet matting (soft hair / fur)** | Try for softer boundaries such as hair or fur. |
| **BiRefNet HR (2048, large images)** | Higher-resolution input for detailed or large images; uses more resources. |
| **BiRefNet lite (fast, less VRAM)** | A lighter option when speed or memory matters more. |
| **BiRefNet V2 (general, fine hair / thin detail)** | Newer model with a DINOv3 backbone. Keeps more fine detail such as whiskers, wires and stray hair. 625 MB download. |
| **BiRefNet V2 HR photo (main subject of large photos)** | V2 trained to pick the main subject of high-resolution photos. 625 MB download. |
| **BiRefNet V2 lite (fast, less VRAM)** | Small V2 model, 71 MB download. |

### BiRefNet V2

- **reForge** (with its built-in ComfyUI backend) runs V2 with its own loader. Subject Extract uses the [Comfy-Org single files](https://huggingface.co/Comfy-Org/BiRefNet-v2) from `models/background_removal`, and downloads the file there on first use. You can also put the files there yourself.
- **Forge Neo and other WebUIs** load the [ZhengPeng7](https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K) repositories through `transformers` (4.49 or newer). V2 needs `timm` 1.0.23 or newer, so the installer updates `timm` when it is older.
- V2 runs in bfloat16 on GPUs that support it and in float32 otherwise, never in float16.
- V2 may treat objects the subject holds or touches as part of the subject. If you need a tighter cut, try V1 or **Largest object only**.

**Licence:** the BiRefNet-V2 code and weights are MIT, but the weights are built on Meta's DINOv3 backbone, so using them also falls under the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license). It allows commercial use. It forbids military, weapons, nuclear and espionage uses and anything under ITAR or sanctions, and you must credit DINOv3 if you publish research made with it. The V1 models are MIT only.

The model is kept in system RAM between runs. The available models trade speed, memory use and edge detail, so check the cutout at its intended output size.

## Testing

Run `python tests_se.py` from the extension folder to exercise the processing path with a stand-in for BiRefNet. The test does not need to download the model or use a GPU.
