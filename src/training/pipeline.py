"""MovieLens 100K SASRec 학습/평가 파이프라인을 end-to-end로 묶는다.

데이터 준비, split 구성, 모델/옵티마이저/스케줄러 생성, epoch 학습, full-ranking 평가,
early stopping, best checkpoint 선정과 산출물 저장까지 한 흐름으로 실행한다.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from src.analysis import build_preset_manifest
from src.data.ml100k_pipeline import prepare_ml100k_dataset
from src.models.sasrec import SASRec
from src.training.artifacts import (
    RunArtifactPaths,
    build_run_artifact_paths,
    save_checkpoint,
    save_config_snapshot,
    save_id_maps,
    save_inference_bundle,
    save_metrics,
    save_sequence_summary,
)
from src.training.config import DataSettings, SASRecSettings
from src.training.datasets import NextItemEvalDataset, PreparedSequenceData, SequenceTrainingDataset, build_sequence_splits
from src.training.metrics import evaluate_ranking
from src.utils.logger import get_logger


@dataclass(frozen=True)
class TrainingRunResult:
    """학습 실행 결과 요약."""

    best_epoch: int
    valid_metrics: dict[str, float]
    test_metrics: dict[str, float]
    artifact_paths: RunArtifactPaths
    inference_bundle_manifest_path: Path
    preset_manifest_path: Path


def _metric_keys_from_monitor(monitor_metric: str) -> list[str]:
    """모니터 메트릭과 함께 출력할 요약 메트릭 키를 구성한다.

    Args:
        monitor_metric: 예를 들어 `ndcg@10` 형태의 모니터 메트릭.

    Returns:
        list[str]: 로그 요약용 메트릭 키 목록.

    Raises:
        ValueError: `@k` 형식이 아니면 발생한다.

    Side Effects:
        없음.
    """
    if "@" not in monitor_metric:
        raise ValueError(f"monitor_metric 형식이 올바르지 않습니다: {monitor_metric}")
    _, suffix = monitor_metric.split("@", maxsplit=1)
    return [f"hit@{suffix}", f"ndcg@{suffix}", f"mrr@{suffix}"]


def _summarize_monitor_metrics(metrics: dict[str, float], *, metric_keys: list[str]) -> str:
    """official trainer 로그 형식의 메트릭 요약 문자열을 생성한다.

    Args:
        metrics: 메트릭 딕셔너리.
        metric_keys: 출력할 메트릭 키 순서.

    Returns:
        str: `hit@10=..., ndcg@10=..., mrr@10=...` 형식 문자열.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return ", ".join(f"{metric_key}={metrics[metric_key]:.4f}" for metric_key in metric_keys if metric_key in metrics)


def set_global_seed(seed: int) -> None:
    """재현성을 위해 전역 시드를 고정한다.

    Args:
        seed: 고정할 시드 값.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Python, NumPy, Torch RNG 상태를 변경한다.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_dataloaders(
    *,
    data_settings: DataSettings,
    sequence_data: PreparedSequenceData,
    num_workers_override: int | None = None,
) -> tuple[DataLoader[dict[str, Tensor]], DataLoader[dict[str, Tensor | str]], DataLoader[dict[str, Tensor | str]]]:
    """학습/검증/테스트 DataLoader를 생성한다.

    Args:
        data_settings: 데이터 설정.
        sequence_data: split 결과.
        num_workers_override: DataLoader worker 수 override 값.

    Returns:
        tuple[DataLoader, DataLoader, DataLoader]: train/valid/test DataLoader.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    train_dataset = SequenceTrainingDataset(
        train_sequences=sequence_data.train_sequences,
        max_len=data_settings.sequence.max_len,
    )
    valid_dataset = NextItemEvalDataset(
        examples=sequence_data.valid_examples,
        max_len=data_settings.sequence.max_len,
        num_items=sequence_data.num_items,
        mask_seen_items=data_settings.evaluation.mask_seen_items,
    )
    test_dataset = NextItemEvalDataset(
        examples=sequence_data.test_examples,
        max_len=data_settings.sequence.max_len,
        num_items=sequence_data.num_items,
        mask_seen_items=data_settings.evaluation.mask_seen_items,
    )

    loader_num_workers = max(0, num_workers_override if num_workers_override is not None else data_settings.loader.num_workers)
    train_loader = DataLoader(
        train_dataset,
        batch_size=data_settings.loader.train_batch_size,
        shuffle=True,
        num_workers=loader_num_workers,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=data_settings.loader.eval_batch_size,
        shuffle=False,
        num_workers=loader_num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=data_settings.loader.eval_batch_size,
        shuffle=False,
        num_workers=loader_num_workers,
    )
    return train_loader, valid_loader, test_loader


def _build_model(*, sequence_data: PreparedSequenceData, data_settings: DataSettings, sasrec_settings: SASRecSettings) -> SASRec:
    """SASRec 모델을 생성한다.

    Args:
        sequence_data: split 결과.
        data_settings: 데이터 설정.
        sasrec_settings: SASRec 설정.

    Returns:
        SASRec: 초기화된 모델.

    Raises:
        없음.

    Side Effects:
        모델 파라미터가 초기화된다.
    """
    return SASRec(
        num_items=sequence_data.num_items,
        max_seq_len=data_settings.sequence.max_len,
        hidden_units=sasrec_settings.model.hidden_units,
        num_heads=sasrec_settings.model.num_heads,
        num_layers=sasrec_settings.model.num_layers,
        dropout=sasrec_settings.model.dropout,
        scale_embedding=sasrec_settings.model.scale_embedding,
        norm_first=sasrec_settings.model.norm_first,
    )


def _build_optimizer(model: SASRec, sasrec_settings: SASRecSettings) -> torch.optim.Optimizer:
    """옵티마이저를 생성한다.

    Args:
        model: SASRec 모델.
        sasrec_settings: SASRec 설정.

    Returns:
        torch.optim.Optimizer: 초기화된 옵티마이저.

    Raises:
        ValueError: 지원하지 않는 optimizer일 때 발생한다.

    Side Effects:
        옵티마이저 상태가 초기화된다.
    """
    optimization = sasrec_settings.optimization
    if optimization.optimizer.lower() != "adam":
        raise ValueError(f"현재는 Adam optimizer만 지원합니다: {optimization.optimizer}")

    return torch.optim.Adam(
        model.parameters(),
        lr=optimization.lr,
        betas=optimization.betas,
        eps=optimization.eps,
        weight_decay=optimization.weight_decay,
    )


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    sasrec_settings: SASRecSettings,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """학습률 스케줄러를 생성한다.

    Args:
        optimizer: 옵티마이저.
        sasrec_settings: SASRec 설정.

    Returns:
        torch.optim.lr_scheduler.LRScheduler | None: 스케줄러 또는 None.

    Raises:
        ValueError: 지원하지 않는 scheduler일 때 발생한다.

    Side Effects:
        스케줄러 상태가 초기화된다.
    """
    scheduler_name = sasrec_settings.scheduler.name.lower()
    if scheduler_name == "cosine_anneal":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=sasrec_settings.scheduler.t_max,
            eta_min=sasrec_settings.scheduler.eta_min,
        )
    if scheduler_name in {"none", ""}:
        return None
    raise ValueError(f"현재는 cosine_anneal scheduler만 지원합니다: {sasrec_settings.scheduler.name}")


def _compute_sequence_loss(
    *,
    model: SASRec,
    input_ids: Tensor,
    target_ids: Tensor,
    l2_emb: float,
) -> Tensor:
    """full-CE 학습 손실을 계산한다.

    Args:
        model: SASRec 모델.
        input_ids: 입력 시퀀스. `(batch, seq_len)`.
        target_ids: 타깃 시퀀스. `(batch, seq_len)`.
        l2_emb: 임베딩 L2 penalty 계수.

    Returns:
        Tensor: 스칼라 손실.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    encoded = model(input_ids, return_attention=False)
    logits = model.sequence_logits(encoded.hidden_states)
    logits[..., 0] = float("-inf")
    targets = target_ids.clone()
    targets[targets == 0] = -100
    loss = functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=-100,
    )
    if l2_emb > 0:
        loss = loss + l2_emb * model.embedding_l2(input_ids)
    return loss


def train_one_epoch(
    *,
    model: SASRec,
    train_loader: DataLoader[dict[str, Tensor]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_grad_norm: float,
    l2_emb: float,
) -> float:
    """한 epoch 학습을 수행한다.

    Args:
        model: SASRec 모델.
        train_loader: 학습 DataLoader.
        optimizer: 옵티마이저.
        device: 실행 디바이스.
        max_grad_norm: gradient clipping 임계값.
        l2_emb: 임베딩 L2 penalty 계수.

    Returns:
        float: 평균 학습 손실.

    Raises:
        없음.

    Side Effects:
        모델 파라미터와 옵티마이저 상태를 갱신한다.
    """
    model.train()
    total_loss = 0.0
    total_batches = 0

    for batch in train_loader:
        input_ids = batch["input_ids"].to(device)
        target_ids = batch["target_ids"].to(device)

        optimizer.zero_grad(set_to_none=True)
        loss = _compute_sequence_loss(
            model=model,
            input_ids=input_ids,
            target_ids=target_ids,
            l2_emb=l2_emb,
        )
        loss.backward()
        clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        total_loss += float(loss.item())
        total_batches += 1

    if total_batches == 0:
        return 0.0
    return total_loss / total_batches


def evaluate_model(
    *,
    model: SASRec,
    loader: DataLoader[dict[str, Tensor | str]],
    device: torch.device,
    topk: list[int],
) -> dict[str, float]:
    """full-ranking 평가를 수행한다.

    Args:
        model: SASRec 모델.
        loader: 검증 또는 테스트 DataLoader.
        device: 실행 디바이스.
        topk: 평가할 K 목록.

    Returns:
        dict[str, float]: 평균 ranking metric.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    model.eval()
    total_examples = 0
    metric_sums: dict[str, float] = {}

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            target_items = batch["target_item"].to(device)
            seen_mask = batch["seen_mask"].to(device)

            prediction = model.predict(input_ids, return_attention=False)
            scores = prediction.scores.masked_fill(seen_mask, torch.finfo(prediction.scores.dtype).min)
            batch_metrics = evaluate_ranking(scores, target_items, topk)
            batch_size = input_ids.size(0)
            total_examples += batch_size
            for key, value in batch_metrics.items():
                metric_sums[key] = metric_sums.get(key, 0.0) + value * batch_size

    if total_examples == 0:
        return {f"{metric}@{k}": 0.0 for metric in ["hit", "ndcg", "mrr"] for k in topk}

    return {key: value / total_examples for key, value in metric_sums.items()}


def _load_best_checkpoint(model: SASRec, checkpoint_path: Path, *, device: torch.device) -> dict[str, Any]:
    """best checkpoint를 로드한다.

    Args:
        model: SASRec 모델.
        checkpoint_path: best checkpoint 경로.
        device: 실행 디바이스.

    Returns:
        dict[str, Any]: checkpoint payload.

    Raises:
        FileNotFoundError: 체크포인트 파일이 없을 때 발생한다.

    Side Effects:
        모델 파라미터를 checkpoint 값으로 덮어쓴다.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_state_dict = checkpoint.get("model_state_dict") or checkpoint.get("model_state")
    if model_state_dict is None:
        raise RuntimeError("checkpoint에 `model_state_dict` 또는 `model_state`가 없습니다.")
    model.load_state_dict(model_state_dict)
    return checkpoint


def run_training_pipeline(
    *,
    data_settings: DataSettings,
    sasrec_settings: SASRecSettings,
    data_config_path: Path,
    model_config_path: Path,
    project_root: Path,
    result_root: Path,
    analysis_root: Path,
    seed: int,
    device: torch.device,
    overwrite_data: bool,
    insecure_download: bool,
    num_epochs_override: int | None = None,
    num_workers_override: int | None = None,
    preset_candidate_count: int = 9,
) -> TrainingRunResult:
    """MovieLens 100K SASRec 학습 파이프라인을 end-to-end로 실행한다.

    Args:
        data_settings: 데이터 설정.
        sasrec_settings: SASRec 설정.
        data_config_path: 데이터 설정 YAML 경로.
        model_config_path: 모델 설정 YAML 경로.
        project_root: 프로젝트 루트 경로.
        result_root: `result/` 루트 경로.
        analysis_root: `result/analysis/presets` 루트 경로.
        seed: 재현성 시드.
        device: 실행 디바이스.
        overwrite_data: True면 canonical/raw 파일을 다시 생성한다.
        insecure_download: True면 다운로드 SSL 검증을 비활성화한다.
        num_epochs_override: CLI에서 덮어쓴 epoch 수.
        num_workers_override: CLI에서 덮어쓴 DataLoader worker 수.
        preset_candidate_count: preset manifest에 포함할 대표 사용자 수.

    Returns:
        TrainingRunResult: 학습 결과 요약.

    Raises:
        Exception: 데이터 준비, 학습, 저장 중 발생한 예외를 그대로 전달한다.

    Side Effects:
        데이터 다운로드, 체크포인트 저장, metric 저장, bundle 생성 등을 수행한다.
    """
    artifact_paths = build_run_artifact_paths(
        result_root=result_root,
        dataset_name=data_settings.dataset,
        model_name=sasrec_settings.model.name,
    )
    log_dir = project_root / "log" / "training"
    logger = get_logger(name=f"sasrec_training_{data_settings.dataset}", log_dir=log_dir)
    set_global_seed(seed)
    effective_epochs = num_epochs_override or sasrec_settings.optimization.num_epochs
    monitor_metric = f"ndcg@{data_settings.metrics.topk[0]}"

    try:
        # 1) raw MovieLens 100K를 점검하고 canonical interaction sequence를 생성한다.
        prepared_dataset = prepare_ml100k_dataset(
            canonical_path=project_root / data_settings.path,
            raw_root=project_root / "data" / "raw",
            min_user_interactions=data_settings.split.min_interactions,
            min_item_interactions=data_settings.split.min_item_interactions,
            overwrite=overwrite_data,
            insecure=insecure_download,
            log_dir=log_dir,
        )

        # 2) 실험 환경과 맞춘 ratio 8:1:1 split을 구성하고 train/eval 샘플을 만든다.
        sequence_data = build_sequence_splits(
            prepared_dataset,
            split_strategy=data_settings.split.strategy,
            ratio=data_settings.split.ratio,
            min_interactions=data_settings.split.min_interactions,
            min_item_interactions=data_settings.split.min_item_interactions,
        )
        train_loader, valid_loader, test_loader = _build_dataloaders(
            data_settings=data_settings,
            sequence_data=sequence_data,
            num_workers_override=num_workers_override,
        )
        model = _build_model(
            sequence_data=sequence_data,
            data_settings=data_settings,
            sasrec_settings=sasrec_settings,
        ).to(device)
        optimizer = _build_optimizer(model, sasrec_settings)
        scheduler = _build_scheduler(optimizer, sasrec_settings=sasrec_settings)

        logger.info(
            "[Start Training] dataset: %s, model: %s, device: %s",
            data_settings.dataset,
            sasrec_settings.model.name,
            device,
        )

        best_epoch = 0
        best_valid_metrics: dict[str, float] = {}
        best_score = float("-inf")
        epochs_without_improvement = 0

        monitor_metric_keys = _metric_keys_from_monitor(monitor_metric)

        for epoch in range(1, effective_epochs + 1):
            train_loss = train_one_epoch(
                model=model,
                train_loader=train_loader,
                optimizer=optimizer,
                device=device,
                max_grad_norm=sasrec_settings.optimization.max_grad_norm,
                l2_emb=sasrec_settings.model.l2_emb,
            )
            valid_metrics = evaluate_model(
                model=model,
                loader=valid_loader,
                device=device,
                topk=data_settings.metrics.topk,
            )
            valid_score = valid_metrics[monitor_metric]
            if scheduler is not None:
                scheduler.step()

            logger.info(
                "[Training] Epoch: %d, Train Loss: %.4f, Valid(%s): %s",
                epoch,
                train_loss,
                monitor_metric,
                _summarize_monitor_metrics(valid_metrics, metric_keys=monitor_metric_keys),
            )

            if valid_score > best_score + data_settings.early_stopping.min_delta:
                best_score = valid_score
                best_epoch = epoch
                best_valid_metrics = valid_metrics
                epochs_without_improvement = 0

                save_checkpoint(
                    path=artifact_paths.checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    metrics=valid_metrics,
                    metadata={
                        "dataset": data_settings.dataset,
                        "model": sasrec_settings.model.name,
                        "monitor_metric": monitor_metric,
                        "seed": seed,
                        "num_users": sequence_data.num_users,
                        "num_items": sequence_data.num_items,
                    },
                )
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= data_settings.early_stopping.patience:
                logger.info(
                    "[Trigger Early Stopping] patience: %d, Best epochs: %d",
                    data_settings.early_stopping.patience,
                    best_epoch,
                )
                break

        if best_epoch == 0:
            raise RuntimeError("best checkpoint가 저장되지 않았습니다.")

        _load_best_checkpoint(model, artifact_paths.checkpoint_path, device=device)
        test_metrics = evaluate_model(
            model=model,
            loader=test_loader,
            device=device,
            topk=data_settings.metrics.topk,
        )

        save_metrics(
            artifact_paths.valid_metrics_path,
            split_name="valid",
            epoch=best_epoch,
            metrics=best_valid_metrics,
            monitor_metric=monitor_metric,
        )
        save_metrics(
            artifact_paths.test_metrics_path,
            split_name="test",
            epoch=best_epoch,
            metrics=test_metrics,
            monitor_metric=monitor_metric,
        )
        save_config_snapshot(
            artifact_paths.config_snapshot_path,
            data_settings=data_settings,
            sasrec_settings=sasrec_settings,
            cli_overrides={
                "seed": seed,
                "device": str(device),
                "overwrite_data": overwrite_data,
                "insecure_download": insecure_download,
                "num_epochs_override": num_epochs_override,
                "num_workers_override": num_workers_override,
            },
        )
        save_id_maps(
            artifact_paths.id_maps_path,
            prepared_dataset=prepared_dataset,
            sequence_data=sequence_data,
        )
        sequence_summary_path = save_sequence_summary(
            artifact_paths.preset_input_dir / "sequence_summary.json",
            sequence_data=sequence_data,
            prepared_dataset=prepared_dataset,
        )
        inference_bundle_manifest_path = save_inference_bundle(
            bundle_dir=artifact_paths.inference_bundle_dir,
            checkpoint_path=artifact_paths.checkpoint_path,
            data_config_path=data_config_path,
            model_config_path=model_config_path,
            config_snapshot_path=artifact_paths.config_snapshot_path,
            id_maps_path=artifact_paths.id_maps_path,
            sequence_summary_path=sequence_summary_path,
            valid_metrics_path=artifact_paths.valid_metrics_path,
            test_metrics_path=artifact_paths.test_metrics_path,
            monitor_metric=monitor_metric,
        )
        preset_manifest_path = build_preset_manifest(
            analysis_root=analysis_root,
            sequence_data=sequence_data,
            sequence_summary_path=sequence_summary_path,
            inference_bundle_manifest_path=inference_bundle_manifest_path,
            candidate_count=preset_candidate_count,
        )

        logger.info(
            "[최적 검증] epoch: %d, Valid(%s): %s",
            best_epoch,
            monitor_metric,
            _summarize_monitor_metrics(best_valid_metrics, metric_keys=monitor_metric_keys),
        )
        logger.info("Saved best sasrec model for dataset %s at %s", data_settings.dataset, artifact_paths.checkpoint_path)
        logger.info(
            "[End of Training] dataset: %s, model: %s, best_epoch: %d, best_valid: %s, best_test: %s",
            data_settings.dataset,
            sasrec_settings.model.name,
            best_epoch,
            best_valid_metrics,
            test_metrics,
        )
        return TrainingRunResult(
            best_epoch=best_epoch,
            valid_metrics=best_valid_metrics,
            test_metrics=test_metrics,
            artifact_paths=artifact_paths,
            inference_bundle_manifest_path=inference_bundle_manifest_path,
            preset_manifest_path=preset_manifest_path,
        )
    except Exception:
        logger.exception("SASRec 학습 파이프라인 실행 중 오류가 발생했습니다.", exc_info=True)
        raise
