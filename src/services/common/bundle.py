"""inference bundle을 로드해 SASRec 런타임 객체로 만드는 모듈.

체크포인트, 설정 파일, ID 매핑, sequence summary를 우선순위 경로에서 찾아
eval 모드 SASRec 모델과 함께 `BundleRuntime`에 담는다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from src.models.sasrec import SASRec
from src.services.common.runtime import get_project_root, resolve_runtime_device
from src.training.config import DataSettings, SASRecSettings, load_data_settings, load_sasrec_settings


@dataclass(frozen=True)
class BundleRuntime:
    """inference bundle 로드 결과.

    Args:
        bundle_dir: inference bundle 디렉터리.
        device: 모델이 올라간 디바이스.
        data_settings: 데이터 설정.
        sasrec_settings: SASRec 설정.
        model: eval 모드 SASRec 모델.
        id_maps: ID 매핑 JSON.
        sequence_summary: sequence summary JSON.
        checkpoint_metadata: 체크포인트 메타데이터.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    bundle_dir: Path
    device: torch.device
    data_settings: DataSettings
    sasrec_settings: SASRecSettings
    model: SASRec
    id_maps: dict[str, Any]
    sequence_summary: dict[str, Any]
    checkpoint_metadata: dict[str, Any]


def _load_json(path: Path) -> dict[str, Any]:
    """JSON 파일을 로드한다.

    Args:
        path: JSON 파일 경로.

    Returns:
        dict[str, Any]: 파싱된 JSON payload.

    Raises:
        FileNotFoundError: 파일이 없을 때 발생한다.
        json.JSONDecodeError: JSON 파싱이 실패할 때 발생한다.

    Side Effects:
        파일을 읽는다.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def _infer_dataset_name(bundle_dir: Path) -> str:
    """bundle 경로에서 dataset 이름을 추론한다.

    Args:
        bundle_dir: inference bundle 또는 모델 폴더 경로.

    Returns:
        str: 추론한 dataset 이름. 추론 실패 시 `ml-100k`.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    parts = bundle_dir.parts
    for idx, value in enumerate(parts):
        if value == "result" and idx + 1 < len(parts):
            return parts[idx + 1]
    return "ml-100k"


def _resolve_config_path(bundle_dir: Path, dataset_name: str, config_name: str) -> Path:
    """dataset 기준 기본 config 경로를 계산한다.

    Args:
        bundle_dir: bundle/모델 루트 경로.
        dataset_name: 대상 데이터셋 이름.
        config_name: 설정 파일명.

    Returns:
        Path: 설정 파일 경로.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return get_project_root() / "config" / "dataset" / dataset_name / config_name


def _load_data_settings_with_fallback(bundle_dir: Path, dataset_name: str) -> DataSettings:
    """bundle config 없이도 동작 가능한 data settings 로딩을 보장한다.

    Args:
        bundle_dir: inference bundle 디렉터리.
        dataset_name: 대상 데이터셋 이름.

    Returns:
        DataSettings: 로드된 설정.

    Raises:
        FileNotFoundError: bundle와 기본 config 경로 둘 다 없을 때 발생한다.
        KeyError: 필수 설정 키가 없을 때 발생한다.

    Side Effects:
        파일을 읽는다.
    """
    bundle_path = bundle_dir / "data_settings.yaml"
    if bundle_path.exists():
        return load_data_settings(bundle_path)
    default_path = _resolve_config_path(bundle_dir, dataset_name, "data_settings.yaml")
    if not default_path.exists():
        raise FileNotFoundError(f"data 설정 파일을 찾을 수 없습니다: {bundle_path} / {default_path}")
    return load_data_settings(default_path)


def _load_sasrec_settings_with_fallback(bundle_dir: Path, dataset_name: str) -> SASRecSettings:
    """bundle config 없이도 동작 가능한 SASRec 설정 로딩을 보장한다.

    Args:
        bundle_dir: inference bundle 디렉터리.
        dataset_name: 대상 데이터셋 이름.

    Returns:
        SASRecSettings: 로드된 설정.

    Raises:
        FileNotFoundError: bundle와 기본 config 경로 둘 다 없을 때 발생한다.
        KeyError: 필수 설정 키가 없을 때 발생한다.

    Side Effects:
        파일을 읽는다.
    """
    bundle_path = bundle_dir / "sasrec_settings.yaml"
    if bundle_path.exists():
        return load_sasrec_settings(bundle_path)
    default_path = _resolve_config_path(bundle_dir, dataset_name, "sasrec_settings.yaml")
    if not default_path.exists():
        raise FileNotFoundError(f"SASRec 설정 파일을 찾을 수 없습니다: {bundle_path} / {default_path}")
    return load_sasrec_settings(default_path)


def _load_json_with_fallback(*, primary: Path, fallback: list[Path]) -> dict[str, Any]:
    """JSON 파일 우선순위 로딩으로 누락된 번들 파일을 보완한다.

    Args:
        primary: 기본 JSON 경로.
        fallback: 순차적으로 시도할 fallback 경로 목록.

    Returns:
        dict[str, Any]: 파싱된 JSON payload. 파일이 없으면 빈 dict.

    Raises:
        json.JSONDecodeError: JSON 파싱이 실패할 때 발생한다.

    Side Effects:
        파일을 읽을 수 있으면 파일을 읽는다.
    """
    if primary.exists():
        return _load_json(primary)
    for path in fallback:
        if path.exists():
            return _load_json(path)
    return {}


def _resolve_checkpoint_path(bundle_dir: Path, checkpoint_path: Path | None = None) -> Path:
    """체크포인트 경로를 우선순위로 결정한다.

    Args:
        bundle_dir: inference bundle 디렉터리.
        checkpoint_path: 명시적 체크포인트 경로(선택).

    Returns:
        Path: 존재하는 체크포인트 경로.

    Raises:
        FileNotFoundError: 체크포인트를 찾지 못할 때 발생한다.

    Side Effects:
        파일 존재 여부를 확인한다.
    """
    if checkpoint_path is not None:
        resolved_checkpoint_path = checkpoint_path
        if resolved_checkpoint_path.is_dir():
            resolved_checkpoint_path = resolved_checkpoint_path / "best_model.pt"
        if resolved_checkpoint_path.exists():
            return resolved_checkpoint_path
        raise FileNotFoundError(f"요청한 체크포인트를 찾을 수 없습니다: {resolved_checkpoint_path}")

    candidate_paths = [
        bundle_dir / "best_model.pt",
        bundle_dir.parent.parent / "checkpoints" / "best_model.pt",
        bundle_dir / "checkpoints" / "best_model.pt",
    ]
    if bundle_dir.name == "inference_bundle":
        candidate_paths.append(bundle_dir.parent / "checkpoints" / "best_model.pt")

    for candidate in candidate_paths:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"best_model.pt를 찾을 수 없습니다: {bundle_dir}")


def _extract_model_state_dict(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """여러 checkpoint 포맷에서 모델 state dict를 꺼낸다.

    Args:
        checkpoint: 로드된 checkpoint payload.

    Returns:
        dict[str, Any]: 모델 state dict.

    Raises:
        RuntimeError: 지원하는 모델 state 키가 없을 때 발생한다.

    Side Effects:
        없음.
    """
    if "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if "model_state" in checkpoint:
        return checkpoint["model_state"]
    raise RuntimeError("checkpoint에 `model_state_dict` 또는 `model_state`가 없습니다.")


def _infer_num_items_from_checkpoint(checkpoint: dict[str, Any]) -> int | None:
    """checkpoint tensor shape에서 num_items를 복원한다.

    Args:
        checkpoint: 로드된 checkpoint payload.

    Returns:
        int | None: 복원된 `num_items` 또는 None.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    state_dict = _extract_model_state_dict(checkpoint)
    embedding_weight = state_dict.get("item_embedding.weight")
    if embedding_weight is None or getattr(embedding_weight, "ndim", 0) != 2:
        return None
    return int(embedding_weight.size(0) - 1)


@lru_cache(maxsize=4)
def load_bundle_runtime(
    bundle_dir: str,
    device_name: str = "auto",
    *,
    checkpoint_path: str | Path | None = None,
    dataset_name: str | None = None,
) -> BundleRuntime:
    """inference bundle을 로드해 런타임 객체를 만든다.

    Args:
        bundle_dir: inference bundle 디렉터리 문자열.
        device_name: `auto`, `cpu`, `cuda`, `mps` 중 하나.
        checkpoint_path: 명시적 체크포인트 경로. None이면 bundle/checkpoint 후보 경로를 탐색한다.
        dataset_name: dataset 이름. None이면 `result/<dataset_name>/...` 경로에서 추정한다.

    Returns:
        BundleRuntime: 로드된 런타임 객체.

    Raises:
        FileNotFoundError: bundle나 체크포인트/설정 파일이 없을 때 발생한다.
        RuntimeError: 체크포인트 로딩이 실패할 때 발생한다.

    Side Effects:
        모델 파라미터를 메모리에 적재한다.
    """
    resolved_dir = Path(bundle_dir)
    resolved_checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
    device = resolve_runtime_device(device_name)
    resolved_dataset_name = dataset_name or _infer_dataset_name(resolved_dir)
    checkpoint_path_obj = _resolve_checkpoint_path(resolved_dir, resolved_checkpoint_path)
    data_settings = _load_data_settings_with_fallback(resolved_dir, dataset_name=resolved_dataset_name)
    sasrec_settings = _load_sasrec_settings_with_fallback(resolved_dir, dataset_name=resolved_dataset_name)
    artifact_root = resolved_dir.parent
    fallback_id_maps = [artifact_root / "id_maps.json", artifact_root / "preset_inputs" / "id_maps.json"]
    id_maps = _load_json_with_fallback(
        primary=resolved_dir / "id_maps.json",
        fallback=fallback_id_maps,
    )
    fallback_sequence_summary = [
        artifact_root / "sequence_summary.json",
        artifact_root / "preset_inputs" / "sequence_summary.json",
        resolved_dir / "sequence_summary.json",
    ]
    sequence_summary = _load_json_with_fallback(
        primary=resolved_dir / "sequence_summary.json",
        fallback=fallback_sequence_summary,
    )

    checkpoint = torch.load(checkpoint_path_obj, map_location=device)
    checkpoint_metadata = dict(checkpoint.get("metadata", {}))
    if "num_items" not in checkpoint_metadata:
        checkpoint_metadata["num_items"] = id_maps.get("num_items")
    if checkpoint_metadata.get("num_items") is None:
        checkpoint_metadata["num_items"] = _infer_num_items_from_checkpoint(checkpoint)
    if checkpoint_metadata.get("num_items") is None:
        raise RuntimeError("checkpoint metadata에 num_items가 없습니다.")

    model = SASRec(
        num_items=int(checkpoint_metadata["num_items"]),
        max_seq_len=data_settings.sequence.max_len,
        hidden_units=sasrec_settings.model.hidden_units,
        num_heads=sasrec_settings.model.num_heads,
        num_layers=sasrec_settings.model.num_layers,
        dropout=sasrec_settings.model.dropout,
        scale_embedding=sasrec_settings.model.scale_embedding,
        norm_first=sasrec_settings.model.norm_first,
    )
    model.load_state_dict(_extract_model_state_dict(checkpoint))
    model.to(device)
    model.eval()

    return BundleRuntime(
        bundle_dir=resolved_dir,
        device=device,
        data_settings=data_settings,
        sasrec_settings=sasrec_settings,
        model=model,
        id_maps=id_maps,
        sequence_summary=sequence_summary,
        checkpoint_metadata=checkpoint_metadata,
    )
