#!/usr/bin/env python3
"""学習済みの重み（110MB）と、受講記録のデータ（約46MB）を取得する。"""

from src.dataset import download_course_zip
from src.model import download_checkpoint

if __name__ == "__main__":
    for path in (download_checkpoint(), download_course_zip()):
        print(path, path.stat().st_size)
