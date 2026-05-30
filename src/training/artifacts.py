"""학습 산출물 경로 구성과 체크포인트·metric·설정·inference bundle 저장을 담당한다.

학습/평가 파이프라인이 만든 결과를 일관된 디렉터리 구조와 파일 형식으로 기록해,
런타임과 분석 단계가 같은 산출물을 다시 읽도록 맞춘다.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import yaml

from src.data.ml100k_pipeline import PreparedML100KDataset
from src.training.config import DataSettings, SASRecSettings, dump_settings_snapshot
from src.training.datasets import PreparedSequenceData


@dataclass(frozen=True)
class RunArtifactPaths:
    """학습 산출물 경로 묶음."""

    root_dir: Path
    checkpoints_dir: Path
    metrics_dir: Path
    artifacts_dir: Path
    checkpoint_path: Path
    valid_metrics_path: Path
    test_metrics_path: Path
    config_snapshot_path: Path
    id_maps_path: Path
    inference_bundle_dir: Path
    preset_input_dir: Path


def build_run_artifact_paths(*, result_root: Path, dataset_name: str, model_name: str) -> RunArtifactPaths:
    """학습 산출물 디렉터리 경로를 생성한다.

    Args:
        result_root: 결과 루트 디렉터리.
        dataset_name: 데이터셋 이름.
        model_name: 모델 이름.

    Returns:
        RunArtifactPaths: 생성된 경로 묶음.

    Raises:
        OSError: 디렉터리 생성이 실패할 때 발생한다.

    Side Effects:
        결과 디렉터리를 생성한다.
    """
    root_dir = result_root / dataset_name / model_name
    checkpoints_dir = root_dir / "checkpoints"
    metrics_dir = root_dir / "metrics"
    artifacts_dir = root_dir / "artifacts"
    inference_bundle_dir = artifacts_dir / "inference_bundle"
    preset_input_dir = artifacts_dir / "preset_inputs"

    for path in [checkpoints_dir, metrics_dir, artifacts_dir, inference_bundle_dir, preset_input_dir]:
        path.mkdir(parents=True, exist_ok=True)

    return RunArtifactPaths(
        root_dir=root_dir,
        checkpoints_dir=checkpoints_dir,
        metrics_dir=metrics_dir,
        artifacts_dir=artifacts_dir,
        checkpoint_path=checkpoints_dir / "best_model.pt",
        valid_metrics_path=metrics_dir / "valid_metrics.json",
        test_metrics_path=metrics_dir / "test_metrics.json",
        config_snapshot_path=artifacts_dir / "run_config_snapshot.yaml",
        id_maps_path=artifacts_dir / "id_maps.json",
        inference_bundle_dir=inference_bundle_dir,
        preset_input_dir=preset_input_dir,
    )


def _timestamp() -> str:
    """UTC 타임스탬프 문자열을 반환한다.

    Args:
        없음.

    Returns:
        str: ISO 8601 UTC 문자열.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return datetime.now(UTC).isoformat()


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    """JSON 파일을 저장한다.

    Args:
        path: 출력 경로.
        payload: 직렬화할 딕셔너리.

    Returns:
        Path: 저장 경로.

    Raises:
        OSError: 파일 쓰기가 실패할 때 발생한다.
        TypeError: JSON 직렬화 불가 값이 있을 때 발생한다.

    Side Effects:
        파일을 생성한다.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, ensure_ascii=False, indent=2, sort_keys=True)
    return path


def write_yaml(path: Path, payload: dict[str, Any]) -> Path:
    """YAML 파일을 저장한다.

    Args:
        path: 출력 경로.
        payload: 직렬화할 딕셔너리.

    Returns:
        Path: 저장 경로.

    Raises:
        OSError: 파일 쓰기가 실패할 때 발생한다.
        yaml.YAMLError: YAML 직렬화가 실패할 때 발생한다.

    Side Effects:
        파일을 생성한다.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file_obj:
        yaml.safe_dump(payload, file_obj, allow_unicode=True, sort_keys=False)
    return path


def save_checkpoint(
    *,
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    epoch: int,
    metrics: dict[str, float],
    metadata: dict[str, Any],
) -> Path:
    """체크포인트를 저장한다.

    Args:
        path: 체크포인트 저장 경로.
        model: 학습 모델.
        optimizer: 옵티마이저.
        scheduler: 스케줄러.
        epoch: 저장 epoch.
        metrics: best validation metrics.
        metadata: 추가 메타데이터.

    Returns:
        Path: 저장 경로.

    Raises:
        OSError: 파일 쓰기가 실패할 때 발생한다.

    Side Effects:
        체크포인트 파일을 생성한다.
    """
    payload = {
        "epoch": epoch,
        "metrics": metrics,
        "metadata": metadata,
        "created_at": _timestamp(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def save_metrics(path: Path, *, split_name: str, epoch: int, metrics: dict[str, float], monitor_metric: str | None = None) -> Path:
    """metric JSON을 저장한다.

    Args:
        path: metric JSON 경로.
        split_name: `valid` 또는 `test`.
        epoch: metric이 계산된 epoch.
        metrics: metric 값.
        monitor_metric: 모니터링 metric 이름.

    Returns:
        Path: 저장 경로.

    Raises:
        OSError: 파일 쓰기가 실패할 때 발생한다.

    Side Effects:
        metric JSON 파일을 생성한다.
    """
    payload = {
        "split": split_name,
        "epoch": epoch,
        "monitor_metric": monitor_metric,
        "metrics": metrics,
        "created_at": _timestamp(),
    }
    return write_json(path, payload)


def save_config_snapshot(
    path: Path,
    *,
    data_settings: DataSettings,
    sasrec_settings: SASRecSettings,
    cli_overrides: dict[str, Any],
) -> Path:
    """설정 스냅샷 YAML을 저장한다.

    Args:
        path: 스냅샷 경로.
        data_settings: 데이터 설정.
        sasrec_settings: 모델/학습 설정.
        cli_overrides: CLI override 정보.

    Returns:
        Path: 저장 경로.

    Raises:
        OSError: 파일 쓰기가 실패할 때 발생한다.
        yaml.YAMLError: YAML 직렬화가 실패할 때 발생한다.

    Side Effects:
        설정 스냅샷 파일을 생성한다.
    """
    payload = dump_settings_snapshot(data_settings=data_settings, sasrec_settings=sasrec_settings)
    payload["cli_overrides"] = cli_overrides
    payload["created_at"] = _timestamp()
    return write_yaml(path, payload)


def save_id_maps(path: Path, *, prepared_dataset: PreparedML100KDataset, sequence_data: PreparedSequenceData) -> Path:
    """런타임 조인용 ID 매핑을 저장한다.

    Args:
        path: JSON 저장 경로.
        prepared_dataset: raw canonical 기준 MovieLens 100K 결과.
        sequence_data: 학습용 필터와 재인덱싱이 반영된 split 결과.

    Returns:
        Path: 저장 경로.

    Raises:
        OSError: 파일 쓰기가 실패할 때 발생한다.

    Side Effects:
        ID 매핑 JSON을 생성한다.
    """
    payload = {
        "dataset": "ml-100k",
        "pad_id": 0,
        "num_users": sequence_data.num_users,
        "num_items": sequence_data.num_items,
        "raw_user_to_index": sequence_data.raw_user_to_index,
        "user_index_to_raw": {str(key): value for key, value in sequence_data.user_index_to_raw.items()},
        "raw_item_to_index": sequence_data.raw_item_to_index,
        "item_index_to_raw": {str(key): value for key, value in sequence_data.item_index_to_raw.items()},
        "canonical_path": str(prepared_dataset.canonical_path),
        "raw_items_path": str(prepared_dataset.raw_items_path),
        "created_at": _timestamp(),
    }
    return write_json(path, payload)


def save_sequence_summary(path: Path, *, sequence_data: PreparedSequenceData, prepared_dataset: PreparedML100KDataset) -> Path:
    """preset 분석과 런타임이 참고할 split 요약을 저장한다.

    Args:
        path: JSON 경로.
        sequence_data: 학습/평가 분할 결과.
        prepared_dataset: 정규화된 원본 데이터.

    Returns:
        Path: 저장 경로.

    Raises:
        OSError: 파일 쓰기가 실패할 때 발생한다.

    Side Effects:
        JSON 파일을 생성한다.
    """
    payload = {
        "dataset": "ml-100k",
        "canonical_path": str(prepared_dataset.canonical_path),
        "num_users": sequence_data.num_users,
        "num_items": sequence_data.num_items,
        "users": [
            {
                "user_index": summary.user_index,
                "raw_user_id": summary.raw_user_id,
                "train_items": summary.train_items,
                "valid_items": summary.valid_items,
                "test_items": summary.test_items,
                "full_items": summary.full_items,
                "train_timestamps": summary.train_timestamps,
                "valid_timestamps": summary.valid_timestamps,
                "test_timestamps": summary.test_timestamps,
            }
            for summary in sequence_data.split_summaries.values()
        ],
        "created_at": _timestamp(),
    }
    return write_json(path, payload)


def save_inference_bundle(
    *,
    bundle_dir: Path,
    checkpoint_path: Path,
    data_config_path: Path,
    model_config_path: Path,
    config_snapshot_path: Path,
    id_maps_path: Path,
    sequence_summary_path: Path,
    valid_metrics_path: Path,
    test_metrics_path: Path,
    monitor_metric: str,
) -> Path:
    """런타임이 바로 로드할 수 있는 inference bundle을 저장한다.

    Args:
        bundle_dir: bundle 디렉터리.
        checkpoint_path: best checkpoint 경로.
        data_config_path: 원본 data config 경로.
        model_config_path: 원본 model config 경로.
        config_snapshot_path: 실행 시점 config snapshot 경로.
        id_maps_path: ID 매핑 경로.
        sequence_summary_path: split 요약 경로.
        valid_metrics_path: validation metric 경로.
        test_metrics_path: test metric 경로.
        monitor_metric: best 모델 선정 기준 metric.

    Returns:
        Path: `bundle_manifest.json` 경로.

    Raises:
        OSError: 파일 복사 또는 쓰기가 실패할 때 발생한다.

    Side Effects:
        bundle 디렉터리에 파일을 복사/생성한다.
    """
    bundle_dir.mkdir(parents=True, exist_ok=True)

    copied_checkpoint = bundle_dir / "best_model.pt"
    copied_data_config = bundle_dir / "data_settings.yaml"
    copied_model_config = bundle_dir / "sasrec_settings.yaml"
    copied_config_snapshot = bundle_dir / "run_config_snapshot.yaml"
    copied_id_maps = bundle_dir / "id_maps.json"
    copied_sequence_summary = bundle_dir / "sequence_summary.json"
    copied_valid_metrics = bundle_dir / "valid_metrics.json"
    copied_test_metrics = bundle_dir / "test_metrics.json"

    for source, destination in [
        (checkpoint_path, copied_checkpoint),
        (data_config_path, copied_data_config),
        (model_config_path, copied_model_config),
        (config_snapshot_path, copied_config_snapshot),
        (id_maps_path, copied_id_maps),
        (sequence_summary_path, copied_sequence_summary),
        (valid_metrics_path, copied_valid_metrics),
        (test_metrics_path, copied_test_metrics),
    ]:
        shutil.copy2(source, destination)

    manifest = {
        "dataset": "ml-100k",
        "model": "sasrec",
        "created_at": _timestamp(),
        "monitor_metric": monitor_metric,
        "files": {
            "checkpoint": copied_checkpoint.name,
            "data_settings": copied_data_config.name,
            "sasrec_settings": copied_model_config.name,
            "run_config_snapshot": copied_config_snapshot.name,
            "id_maps": copied_id_maps.name,
            "sequence_summary": copied_sequence_summary.name,
            "valid_metrics": copied_valid_metrics.name,
            "test_metrics": copied_test_metrics.name,
        },
    }
    return write_json(bundle_dir / "bundle_manifest.json", manifest)
