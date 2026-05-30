"""데이터/모델 설정 YAML을 타입 검증된 dataclass로 로드하고 스냅샷으로 묶는다.

split, 시퀀스, negative sampling, metric, loader, optimization, scheduler 설정을
구조화해 파이프라인과 산출물 저장 단계가 같은 설정 객체를 공유하게 한다.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SplitSettings:
    """데이터 split 설정."""

    strategy: str
    ratio: tuple[int, int, int]
    min_interactions: int
    min_item_interactions: int


@dataclass(frozen=True)
class SequenceSettings:
    """시퀀스 구성 설정."""

    max_len: int
    pad_id: int


@dataclass(frozen=True)
class NegativeSamplingSettings:
    """negative sampling 설정."""

    train_per_positive: int
    eval_candidates_valid: int
    eval_candidates_test: int


@dataclass(frozen=True)
class MetricSettings:
    """평가 metric 설정."""

    topk: list[int]


@dataclass(frozen=True)
class EvaluationSettings:
    """평가 프로토콜 설정."""

    mask_seen_items: bool


@dataclass(frozen=True)
class LoaderSettings:
    """DataLoader 설정."""

    train_batch_size: int
    eval_batch_size: int
    num_workers: int


@dataclass(frozen=True)
class EarlyStoppingSettings:
    """조기 종료 설정."""

    patience: int
    min_delta: float


@dataclass(frozen=True)
class DataSettings:
    """데이터 파이프라인 설정."""

    dataset: str
    path: str
    split: SplitSettings
    sequence: SequenceSettings
    negative_sampling: NegativeSamplingSettings
    metrics: MetricSettings
    evaluation: EvaluationSettings
    loader: LoaderSettings
    early_stopping: EarlyStoppingSettings


@dataclass(frozen=True)
class ModelSettings:
    """SASRec 모델 설정."""

    name: str
    loader_type: str
    loss_type: str
    full_negative_sampling: bool
    hidden_units: int
    num_heads: int
    num_layers: int
    dropout: float
    l2_emb: float
    scale_embedding: bool
    norm_first: bool


@dataclass(frozen=True)
class OptimizationSettings:
    """최적화 설정."""

    optimizer: str
    lr: float
    betas: tuple[float, float]
    eps: float
    weight_decay: float
    max_grad_norm: float
    num_epochs: int


@dataclass(frozen=True)
class SchedulerSettings:
    """스케줄러 설정."""

    name: str
    t_max: int
    eta_min: float


@dataclass(frozen=True)
class SASRecSettings:
    """학습용 SASRec 설정."""

    model: ModelSettings
    optimization: OptimizationSettings
    scheduler: SchedulerSettings


def _load_yaml(path: Path) -> dict[str, Any]:
    """YAML 파일을 읽는다.

    Args:
        path: YAML 경로.

    Returns:
        dict[str, Any]: 파싱된 설정 딕셔너리.

    Raises:
        FileNotFoundError: 파일이 없을 때 발생한다.
        yaml.YAMLError: YAML 파싱이 실패할 때 발생한다.

    Side Effects:
        파일을 읽는다.
    """
    with path.open("r", encoding="utf-8") as file_obj:
        return yaml.safe_load(file_obj)


def load_data_settings(path: Path) -> DataSettings:
    """데이터 설정을 로드한다.

    Args:
        path: 데이터 설정 YAML 경로.

    Returns:
        DataSettings: 타입 검증된 데이터 설정.

    Raises:
        FileNotFoundError: 파일이 없을 때 발생한다.
        KeyError: 필수 키가 없을 때 발생한다.
        yaml.YAMLError: YAML 파싱이 실패할 때 발생한다.

    Side Effects:
        파일을 읽는다.
    """
    payload = _load_yaml(path)
    split = payload["split"]
    sequence = payload["sequence"]
    negative_sampling = payload["negative_sampling"]
    metrics = payload["metrics"]
    evaluation = payload.get("evaluation", {})
    loader = payload["loader"]
    early_stopping = payload["early_stopping"]

    return DataSettings(
        dataset=payload["dataset"],
        path=payload["path"],
        split=SplitSettings(
            strategy=split["strategy"],
            ratio=tuple(split["ratio"]),
            min_interactions=split["min_interactions"],
            min_item_interactions=split["min_item_interactions"],
        ),
        sequence=SequenceSettings(
            max_len=sequence["max_len"],
            pad_id=sequence["pad_id"],
        ),
        negative_sampling=NegativeSamplingSettings(
            train_per_positive=negative_sampling["train_per_positive"],
            eval_candidates_valid=negative_sampling["eval_candidates_valid"],
            eval_candidates_test=negative_sampling["eval_candidates_test"],
        ),
        metrics=MetricSettings(topk=list(metrics["topk"])),
        evaluation=EvaluationSettings(mask_seen_items=bool(evaluation.get("mask_seen_items", False))),
        loader=LoaderSettings(
            train_batch_size=loader["train_batch_size"],
            eval_batch_size=loader["eval_batch_size"],
            num_workers=loader["num_workers"],
        ),
        early_stopping=EarlyStoppingSettings(
            patience=early_stopping["patience"],
            min_delta=early_stopping["min_delta"],
        ),
    )


def load_sasrec_settings(path: Path) -> SASRecSettings:
    """SASRec 설정을 로드한다.

    Args:
        path: SASRec 설정 YAML 경로.

    Returns:
        SASRecSettings: 타입 검증된 SASRec 설정.

    Raises:
        FileNotFoundError: 파일이 없을 때 발생한다.
        KeyError: 필수 키가 없을 때 발생한다.
        yaml.YAMLError: YAML 파싱이 실패할 때 발생한다.

    Side Effects:
        파일을 읽는다.
    """
    payload = _load_yaml(path)
    model = payload["model"]
    optimization = payload["optimization"]
    scheduler = payload["scheduler"]

    return SASRecSettings(
        model=ModelSettings(
            name=model["name"],
            loader_type=model["loader_type"],
            loss_type=model["loss_type"],
            full_negative_sampling=model["full_negative_sampling"],
            hidden_units=model["hidden_units"],
            num_heads=model["num_heads"],
            num_layers=model["num_layers"],
            dropout=model["dropout"],
            l2_emb=model["l2_emb"],
            scale_embedding=model["scale_embedding"],
            norm_first=model["norm_first"],
        ),
        optimization=OptimizationSettings(
            optimizer=optimization["optimizer"],
            lr=optimization["lr"],
            betas=tuple(optimization["betas"]),
            eps=optimization["eps"],
            weight_decay=optimization["weight_decay"],
            max_grad_norm=optimization["max_grad_norm"],
            num_epochs=optimization["num_epochs"],
        ),
        scheduler=SchedulerSettings(
            name=scheduler["name"],
            t_max=int(scheduler.get("t_max", optimization["num_epochs"])),
            eta_min=float(scheduler.get("eta_min", 0.0)),
        ),
    )


def dump_settings_snapshot(data_settings: DataSettings, sasrec_settings: SASRecSettings) -> dict[str, Any]:
    """설정 스냅샷 dict를 생성한다.

    Args:
        data_settings: 데이터 설정.
        sasrec_settings: SASRec 설정.

    Returns:
        dict[str, Any]: 직렬화 가능한 설정 스냅샷.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return {
        "data_settings": asdict(data_settings),
        "sasrec_settings": asdict(sasrec_settings),
    }
