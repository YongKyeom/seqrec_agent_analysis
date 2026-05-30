"""기존 SASRec checkpoint를 다시 평가해 metric과 bundle 사본을 갱신하는 CLI 진입점.

학습을 다시 돌리지 않고, 저장된 checkpoint로 valid/test metric을 재계산한다.
ID 매핑과 sequence summary를 함께 다시 기록해 런타임/데모 정합성을 맞춘다.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.ml100k_pipeline import prepare_ml100k_dataset
from src.models.sasrec import SASRec
from src.training.artifacts import (
    build_run_artifact_paths,
    save_config_snapshot,
    save_id_maps,
    save_metrics,
    save_sequence_summary,
)
from src.training.config import load_data_settings, load_sasrec_settings
from src.training.datasets import NextItemEvalDataset, build_sequence_splits
from src.training.pipeline import evaluate_model
from src.utils.logger import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_CONFIG = PROJECT_ROOT / "config" / "dataset" / "ml-100k" / "data_settings.yaml"
DEFAULT_MODEL_CONFIG = PROJECT_ROOT / "config" / "dataset" / "ml-100k" / "sasrec_settings.yaml"
DEFAULT_RESULT_ROOT = PROJECT_ROOT / "result"


def _resolve_device(device_name: str) -> torch.device:
    """평가 실행 디바이스를 결정한다.

    Args:
        device_name: `auto`, `cpu`, `cuda`, `mps` 중 하나.

    Returns:
        torch.device: 선택된 디바이스.

    Raises:
        ValueError: 지원하지 않는 device 문자열일 때 발생한다.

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
    raise ValueError(f"지원하지 않는 device입니다: {device_name}")


def _parse_args(args: Sequence[str]) -> argparse.Namespace:
    """CLI 인자를 파싱한다.

    Args:
        args: 원시 CLI 인자 목록.

    Returns:
        argparse.Namespace: 파싱된 인자 객체.

    Raises:
        SystemExit: argparse 검증이 실패하면 발생한다.

    Side Effects:
        없음.
    """
    parser = argparse.ArgumentParser(description="기존 SASRec checkpoint를 다시 평가해 metric JSON을 갱신한다.")
    parser.add_argument("--data-config", type=Path, default=DEFAULT_DATA_CONFIG)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=None)
    return parser.parse_args(args)


def _build_model(*, num_items: int, max_seq_len: int, model_config) -> SASRec:
    """평가용 SASRec 모델 인스턴스를 생성한다.

    Args:
        num_items: 학습 대상 아이템 수.
        max_seq_len: 최대 시퀀스 길이.
        model_config: SASRec model 설정 객체.

    Returns:
        SASRec: 초기화된 모델.

    Raises:
        없음.

    Side Effects:
        모델 파라미터가 초기화된다.
    """
    return SASRec(
        num_items=num_items,
        max_seq_len=max_seq_len,
        hidden_units=model_config.hidden_units,
        num_heads=model_config.num_heads,
        num_layers=model_config.num_layers,
        dropout=model_config.dropout,
        scale_embedding=model_config.scale_embedding,
        norm_first=model_config.norm_first,
    )


def main(args: Sequence[str] | None = None) -> None:
    """checkpoint 재평가 CLI 진입점.

    Args:
        args: CLI 인자 목록. None이면 시스템 인자를 사용한다.

    Returns:
        None.

    Raises:
        FileNotFoundError: checkpoint 파일이 없을 때 발생한다.
        RuntimeError: checkpoint payload에 model state가 없을 때 발생한다.

    Side Effects:
        valid/test metric JSON과 inference bundle 사본을 갱신한다.
    """
    parsed = _parse_args(args if args is not None else sys.argv[1:])
    data_settings = load_data_settings(parsed.data_config)
    sasrec_settings = load_sasrec_settings(parsed.model_config)
    device = _resolve_device(parsed.device)

    artifact_paths = build_run_artifact_paths(
        result_root=parsed.result_root,
        dataset_name=data_settings.dataset,
        model_name=sasrec_settings.model.name,
    )
    monitor_metric = f"ndcg@{data_settings.metrics.topk[0]}"
    checkpoint_path = parsed.checkpoint_path or artifact_paths.checkpoint_path
    logger = get_logger(
        name=f"checkpoint_eval_{data_settings.dataset}",
        log_dir=PROJECT_ROOT / "log" / "training",
    )

    prepared_dataset = prepare_ml100k_dataset(
        canonical_path=PROJECT_ROOT / "data" / f"{data_settings.dataset}.txt",
        raw_root=PROJECT_ROOT / "data" / "raw" / data_settings.dataset,
        min_user_interactions=data_settings.split.min_interactions,
        min_item_interactions=data_settings.split.min_item_interactions,
        overwrite=False,
        log_dir=PROJECT_ROOT / "log" / "training",
    )
    sequence_data = build_sequence_splits(
        prepared_dataset,
        split_strategy=data_settings.split.strategy,
        ratio=data_settings.split.ratio,
        min_interactions=data_settings.split.min_interactions,
        min_item_interactions=data_settings.split.min_item_interactions,
    )

    loader_num_workers = max(0, parsed.num_workers if parsed.num_workers is not None else data_settings.loader.num_workers)
    valid_loader = DataLoader(
        NextItemEvalDataset(
            examples=sequence_data.valid_examples,
            max_len=data_settings.sequence.max_len,
            num_items=sequence_data.num_items,
            mask_seen_items=data_settings.evaluation.mask_seen_items,
        ),
        batch_size=data_settings.loader.eval_batch_size,
        shuffle=False,
        num_workers=loader_num_workers,
    )
    test_loader = DataLoader(
        NextItemEvalDataset(
            examples=sequence_data.test_examples,
            max_len=data_settings.sequence.max_len,
            num_items=sequence_data.num_items,
            mask_seen_items=data_settings.evaluation.mask_seen_items,
        ),
        batch_size=data_settings.loader.eval_batch_size,
        shuffle=False,
        num_workers=loader_num_workers,
    )

    model = _build_model(
        num_items=sequence_data.num_items,
        max_seq_len=data_settings.sequence.max_len,
        model_config=sasrec_settings.model,
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_state_dict = checkpoint.get("model_state_dict") or checkpoint.get("model_state")
    if model_state_dict is None:
        raise RuntimeError("checkpoint에 `model_state_dict` 또는 `model_state`가 없습니다.")
    model.load_state_dict(model_state_dict)

    epoch = int(checkpoint.get("epoch", 0))
    valid_metrics = evaluate_model(
        model=model,
        loader=valid_loader,
        device=device,
        topk=list(data_settings.metrics.topk),
    )
    test_metrics = evaluate_model(
        model=model,
        loader=test_loader,
        device=device,
        topk=list(data_settings.metrics.topk),
    )

    # 현재 checkpoint에 맞는 ID 매핑과 sequence summary를 다시 기록해 runtime/demo 정합성을 맞춘다.
    save_config_snapshot(
        artifact_paths.config_snapshot_path,
        data_settings=data_settings,
        sasrec_settings=sasrec_settings,
        cli_overrides={
            "device": str(device),
            "checkpoint_path": str(checkpoint_path),
            "num_workers": loader_num_workers,
        },
    )
    save_id_maps(artifact_paths.id_maps_path, prepared_dataset=prepared_dataset, sequence_data=sequence_data)
    sequence_summary_path = save_sequence_summary(
        artifact_paths.preset_input_dir / "sequence_summary.json",
        sequence_data=sequence_data,
        prepared_dataset=prepared_dataset,
    )

    shutil.copy2(checkpoint_path, artifact_paths.inference_bundle_dir / "best_model.pt")
    shutil.copy2(parsed.data_config, artifact_paths.inference_bundle_dir / "data_settings.yaml")
    shutil.copy2(parsed.model_config, artifact_paths.inference_bundle_dir / "sasrec_settings.yaml")
    shutil.copy2(artifact_paths.config_snapshot_path, artifact_paths.inference_bundle_dir / "run_config_snapshot.yaml")
    shutil.copy2(artifact_paths.id_maps_path, artifact_paths.inference_bundle_dir / "id_maps.json")
    shutil.copy2(sequence_summary_path, artifact_paths.inference_bundle_dir / "sequence_summary.json")
    save_metrics(
        artifact_paths.valid_metrics_path,
        split_name="valid",
        epoch=epoch,
        metrics=valid_metrics,
        monitor_metric=monitor_metric,
    )
    save_metrics(
        artifact_paths.test_metrics_path,
        split_name="test",
        epoch=epoch,
        metrics=test_metrics,
        monitor_metric=monitor_metric,
    )
    shutil.copy2(artifact_paths.valid_metrics_path, artifact_paths.inference_bundle_dir / "valid_metrics.json")
    shutil.copy2(artifact_paths.test_metrics_path, artifact_paths.inference_bundle_dir / "test_metrics.json")

    logger.info(
        "checkpoint 재평가 완료: epoch=%d valid_%s=%.4f test_%s=%.4f checkpoint=%s",
        epoch,
        monitor_metric,
        valid_metrics[monitor_metric],
        monitor_metric,
        test_metrics[monitor_metric],
        checkpoint_path,
    )
    print(
        {
            "checkpoint_path": str(checkpoint_path),
            "epoch": epoch,
            "valid_metrics": valid_metrics,
            "test_metrics": test_metrics,
        }
    )


if __name__ == "__main__":
    main()
