"""重みの取得。"""

from __future__ import annotations

from pathlib import Path

#: Hugging Face Hubのリポジトリと、分類用のチェックポイント
REPO_ID = "jingang/TabICL"
CHECKPOINT = "tabicl-classifier-v2-20260212.ckpt"


def download_checkpoint() -> Path:
    """重みをHugging Faceのキャッシュに取得する。tabiclも同じ場所を読む。"""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=REPO_ID, filename=CHECKPOINT))
