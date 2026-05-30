"""inference bundle 런타임 로딩 테스트.

명시한 체크포인트 경로 우선 사용과, bundle 설정이 없을 때 기본 경로 fallback으로
런타임이 생성되는지 검증한다.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from src.services.common.bundle import load_bundle_runtime


def _copy_checkpoint_to_tmp(tmp_root: Path, source: Path = Path("result/ml-100k/sasrec/checkpoints/best_model.pt")) -> Path:
    """학습 체크포인트를 임시 디렉터리 구조로 복사한다.

    Args:
        tmp_root: 임시 루트 경로.
        source: 복사할 원본 체크포인트 경로.

    Returns:
        Path: 복사된 임시 체크포인트 경로.

    Raises:
        FileNotFoundError: 원본 체크포인트가 없을 때 발생한다.

    Side Effects:
        임시 디렉터리에 체크포인트 파일을 생성한다.
    """
    destination = tmp_root / "result" / "ml-100k" / "sasrec" / "checkpoints" / "best_model.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return destination


def test_load_bundle_runtime_prefers_explicit_checkpoint_path(tmp_path: Path) -> None:
    """명시한 체크포인트 경로를 우선 사용해 런타임을 만드는지 검증한다.

    기대 결과: 전달한 경로로 런타임이 생성되고 메타데이터·디바이스가 일치한다.

    Args:
        tmp_path: pytest 임시 디렉터리.

    Returns:
        None.

    Raises:
        AssertionError: 런타임 메타데이터 또는 디바이스가 기대와 다를 때 발생한다.

    Side Effects:
        임시 디렉터리에 체크포인트와 bundle 디렉터리를 생성한다.
    """
    checkpoint_path = _copy_checkpoint_to_tmp(tmp_path)
    bundle_dir = tmp_path / "result" / "ml-100k" / "sasrec" / "artifacts" / "inference_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    runtime = load_bundle_runtime(
        str(bundle_dir),
        device_name="cpu",
        checkpoint_path=checkpoint_path,
    )

    assert runtime.checkpoint_metadata["num_items"] == 1349
    assert runtime.device.type == "cpu"


def test_load_bundle_runtime_falls_back_to_sibling_checkpoints_when_bundle_config_missing(tmp_path: Path) -> None:
    """bundle 설정이 없을 때 기본 경로 fallback으로 런타임을 만드는지 검증한다.

    기대 결과: 형제 체크포인트 경로로 런타임이 생성되고 id_maps·sequence_summary는 빈 값이다.

    Args:
        tmp_path: pytest 임시 디렉터리.

    Returns:
        None.

    Raises:
        AssertionError: fallback 런타임 구성이 기대와 다를 때 발생한다.

    Side Effects:
        임시 디렉터리에 체크포인트와 bundle 디렉터리를 생성한다.
    """
    _copy_checkpoint_to_tmp(tmp_path)
    bundle_dir = tmp_path / "result" / "ml-100k" / "sasrec" / "artifacts" / "inference_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    runtime = load_bundle_runtime(
        str(bundle_dir),
        device_name="cpu",
    )

    assert runtime.bundle_dir == bundle_dir
    assert runtime.checkpoint_metadata["num_items"] == 1349
    assert runtime.id_maps == {}
    assert runtime.sequence_summary == {}
