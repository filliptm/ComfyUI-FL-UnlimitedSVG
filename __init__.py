from pathlib import Path

import folder_paths
from comfy_api.latest import ComfyExtension


folder_paths.add_model_folder_path(
    "unlimited_svg",
    str(Path(folder_paths.models_dir) / "unlimited_svg"),
    is_default=True,
)

from .nodes import (
    FLUnlimitedSVGModelLoader,
    FLUnlimitedSVGRasterize,
    FLUnlimitedSVGRefine,
    FLUnlimitedSVGSave,
    FLUnlimitedSVGVectorize,
)


class FLUnlimitedSVGExtension(ComfyExtension):
    async def get_node_list(self):
        return [
            FLUnlimitedSVGModelLoader,
            FLUnlimitedSVGVectorize,
            FLUnlimitedSVGRefine,
            FLUnlimitedSVGRasterize,
            FLUnlimitedSVGSave,
        ]


async def comfy_entrypoint():
    return FLUnlimitedSVGExtension()


WEB_DIRECTORY = "./web"

__all__ = ["comfy_entrypoint", "FLUnlimitedSVGExtension", "WEB_DIRECTORY"]
