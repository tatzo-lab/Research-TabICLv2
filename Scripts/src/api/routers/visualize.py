"""図の作成。PNGをそのまま出力する。"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, Response
from PIL import Image

from ...reporting import accuracy_vs_context
from ...schemas import VisualizeRequest

router = APIRouter()


@router.post("/visualize")
def visualize(payload: VisualizeRequest) -> Response:
    records = [
        {"model": p.model, "n_train": p.n_train, "roc_auc": p.roc_auc}
        for p in payload.points
    ]
    with tempfile.TemporaryDirectory() as directory:
        out_path = Path(directory) / "figure.png"
        accuracy_vs_context(records, out_path, payload.title)
        content = out_path.read_bytes()
        with Image.open(out_path) as image:
            width, height = image.size
    return Response(
        content=content,
        media_type="image/png",
        headers={"X-Width": str(width), "X-Height": str(height)},
    )
