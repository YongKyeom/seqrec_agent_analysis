from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_cache(path: Path) -> dict[str, Any] | None:
    """캐시 JSON을 로드한다.

    Args:
        path: 캐시 파일 경로.

    Returns:
        dict[str, Any] | None: 캐시가 있으면 dict를, 없으면 None을 반환한다.

    Raises:
        json.JSONDecodeError: 캐시 파일이 손상됐을 때 발생한다.

    Side Effects:
        파일을 읽는다.
    """
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def save_cache(path: Path, payload: dict[str, Any]) -> Path:
    """캐시 JSON을 저장한다.

    Args:
        path: 캐시 파일 경로.
        payload: 저장할 payload.

    Returns:
        Path: 저장된 경로.

    Raises:
        OSError: 파일 쓰기가 실패할 때 발생한다.

    Side Effects:
        캐시 파일을 생성한다.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, ensure_ascii=False, indent=2, sort_keys=True)
    return path
