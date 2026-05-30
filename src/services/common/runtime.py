"""서비스 계층 공통 입력 경로와 런타임 디바이스를 계산하는 모듈.

데이터셋 이름을 받아 체크포인트, inference bundle, metadata 경로 묶음을 만들고,
실행 환경에 맞는 torch 디바이스를 선택한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class RuntimePaths:
    """서비스 계층 공통 입력 경로 묶음.

    Args:
        project_root: 프로젝트 루트 경로.
        dataset_name: 대상 데이터셋 이름.
        checkpoint_path: 체크포인트 경로.
        inference_bundle_dir: inference bundle 디렉터리.
        preset_manifest_path: preset manifest 경로.
        movie_catalog_path: metadata catalog 경로.
        title_search_index_path: title-search index 경로.
        metadata_coverage_path: metadata coverage 경로.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    project_root: Path
    dataset_name: str
    checkpoint_path: Path
    inference_bundle_dir: Path
    preset_manifest_path: Path
    movie_catalog_path: Path
    title_search_index_path: Path
    metadata_coverage_path: Path


def get_project_root() -> Path:
    """현재 저장소의 프로젝트 루트를 계산한다.

    Args:
        없음.

    Returns:
        Path: 프로젝트 루트 경로.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return Path(__file__).resolve().parents[3]


def build_runtime_paths(*, dataset_name: str = "ml-100k", project_root: Path | None = None) -> RuntimePaths:
    """서비스 계층이 소비할 기본 입력 경로를 계산한다.

    Args:
        dataset_name: 대상 데이터셋 이름.
        project_root: 프로젝트 루트. None이면 현재 저장소 기준으로 계산한다.

    Returns:
        RuntimePaths: 공통 입력 경로 묶음.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    resolved_root = project_root or get_project_root()
    return RuntimePaths(
        project_root=resolved_root,
        dataset_name=dataset_name,
        checkpoint_path=resolved_root / "result" / dataset_name / "sasrec" / "checkpoints" / "best_model.pt",
        inference_bundle_dir=resolved_root / "result" / dataset_name / "sasrec" / "artifacts" / "inference_bundle",
        preset_manifest_path=resolved_root / "result" / "analysis" / "presets" / "manifest.json",
        movie_catalog_path=resolved_root / "data" / "processed" / dataset_name / "movie_catalog.jsonl",
        title_search_index_path=resolved_root / "data" / "processed" / dataset_name / "title_search_index.json",
        metadata_coverage_path=resolved_root / "data" / "processed" / dataset_name / "metadata_coverage.json",
    )


def resolve_runtime_device(device_name: str = "auto") -> torch.device:
    """서비스 런타임에서 사용할 디바이스를 결정한다.

    Args:
        device_name: `auto`, `cpu`, `cuda`, `mps` 중 하나.

    Returns:
        torch.device: 선택된 디바이스.

    Raises:
        ValueError: 지원하지 않는 디바이스일 때 발생한다.

    Side Effects:
        없음.
    """
    normalized = device_name.lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if normalized == "cuda":
        return torch.device("cuda")
    if normalized == "cpu":
        return torch.device("cpu")
    if normalized == "mps":
        return torch.device("mps")
    raise ValueError(f"지원하지 않는 런타임 device입니다: {device_name}")
