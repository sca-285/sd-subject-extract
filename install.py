import os

import launch

# BiRefNet's model code (loaded from Hugging Face with trust_remote_code) needs
# these three on top of what the WebUI already ships.
for package in ("timm", "kornia", "einops"):
    if not launch.is_installed(package):
        launch.run_pip(f"install {package}", f"Subject Extract requirement: {package}")


def _reforge_runs_v2_itself():
    """New reForge ships its own BiRefNet-V2 loader and pins timm, so leave timm alone there."""
    try:
        from modules.paths_internal import script_path
    except Exception:
        script_path = os.getcwd()
    return os.path.isfile(os.path.join(script_path, "comfy", "bg_removal_model.py"))


# BiRefNet V2 through transformers needs timm 1.0.23 or newer.
try:
    from importlib.metadata import version
    from packaging.version import Version

    if not _reforge_runs_v2_itself() and Version(version("timm")) < Version("1.0.23"):
        launch.run_pip('install "timm>=1.0.23"', "Subject Extract requirement: timm 1.0.23+ for BiRefNet V2")
except Exception as exc:
    print(f"[Subject Extract] Could not update timm ({exc}); the V1 models still work.")
