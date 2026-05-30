"""학습 산출물 계약 테스트.

체크포인트, metrics, config snapshot, id_maps, sequence summary, inference bundle,
preset manifest가 런타임·preset 입력 계약대로 생성되는지 검증한다.
"""
from __future__ import annotations

from pathlib import Path

import torch

from src.analysis import build_preset_manifest
from src.data.ml100k_pipeline import PreparedML100KDataset, UserSequence
from src.models.sasrec import SASRec
from src.training.artifacts import (
    build_run_artifact_paths,
    save_checkpoint,
    save_config_snapshot,
    save_id_maps,
    save_inference_bundle,
    save_metrics,
    save_sequence_summary,
)
from src.training.config import (
    DataSettings,
    EarlyStoppingSettings,
    EvaluationSettings,
    LoaderSettings,
    MetricSettings,
    ModelSettings,
    NegativeSamplingSettings,
    OptimizationSettings,
    SASRecSettings,
    SchedulerSettings,
    SequenceSettings,
    SplitSettings,
)
from src.training.datasets import build_sequence_splits


def _build_prepared_dataset(tmp_path: Path) -> PreparedML100KDataset:
    """테스트용 정규화 데이터셋(사용자 시퀀스·id 매핑·통계)을 만든다.

    Args:
        tmp_path: pytest 임시 디렉터리. 데이터 경로 구성에만 쓴다.

    Returns:
        PreparedML100KDataset: 소규모 합성 시퀀스로 채운 정규화 결과.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    user_sequences = {
        1: UserSequence(
            user_index=1,
            raw_user_id="101",
            item_indices=[1, 2, 3, 4, 5, 6],
            raw_item_ids=["11", "12", "13", "14", "15", "16"],
            timestamps=[1, 2, 3, 4, 5, 6],
        ),
        2: UserSequence(
            user_index=2,
            raw_user_id="102",
            item_indices=[2, 3, 4, 5, 6, 7, 8],
            raw_item_ids=["12", "13", "14", "15", "16", "17", "18"],
            timestamps=[1, 2, 3, 4, 5, 6, 7],
        ),
        3: UserSequence(
            user_index=3,
            raw_user_id="103",
            item_indices=[3, 4, 5, 6, 7, 8, 9, 10],
            raw_item_ids=["13", "14", "15", "16", "17", "18", "19", "20"],
            timestamps=[2, 3, 4, 5, 6, 7, 8, 9],
        ),
    }
    return PreparedML100KDataset(
        canonical_path=tmp_path / "data" / "ml-100k.txt",
        raw_archive_path=tmp_path / "data" / "raw" / "ml-100k" / "ml-100k.zip",
        raw_interactions_path=tmp_path / "data" / "raw" / "ml-100k" / "u.data",
        raw_items_path=tmp_path / "data" / "raw" / "ml-100k" / "u.item",
        user_sequences=user_sequences,
        raw_user_to_index={"101": 1, "102": 2, "103": 3},
        user_index_to_raw={1: "101", 2: "102", 3: "103"},
        raw_item_to_index={str(10 + index): index for index in range(1, 11)},
        item_index_to_raw={index: str(10 + index) for index in range(1, 11)},
        stats={"dataset": "ml-100k", "num_users": 3, "num_items": 10, "num_interactions": 21},
    )


def _build_data_settings() -> DataSettings:
    """테스트용 data settings를 만든다.

    Args:
        없음.

    Returns:
        DataSettings: split·sequence·평가 설정을 채운 data settings.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return DataSettings(
        dataset="ml-100k",
        path="data/ml-100k.txt",
        split=SplitSettings(
            strategy="ratio",
            ratio=(8, 1, 1),
            min_interactions=5,
            min_item_interactions=1,
        ),
        sequence=SequenceSettings(max_len=5, pad_id=0),
        negative_sampling=NegativeSamplingSettings(
            train_per_positive=0,
            eval_candidates_valid=0,
            eval_candidates_test=0,
        ),
        metrics=MetricSettings(topk=[10, 20]),
        evaluation=EvaluationSettings(mask_seen_items=True),
        loader=LoaderSettings(train_batch_size=2, eval_batch_size=2, num_workers=0),
        early_stopping=EarlyStoppingSettings(patience=3, min_delta=0.0),
    )


def _build_sasrec_settings() -> SASRecSettings:
    """테스트용 SASRec settings를 만든다.

    Args:
        없음.

    Returns:
        SASRecSettings: model·optimization·scheduler 설정을 채운 SASRec settings.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return SASRecSettings(
        model=ModelSettings(
            name="sasrec",
            loader_type="sequence",
            loss_type="full_ce",
            full_negative_sampling=True,
            hidden_units=8,
            num_heads=2,
            num_layers=2,
            dropout=0.1,
            l2_emb=0.0,
            scale_embedding=True,
            norm_first=True,
        ),
        optimization=OptimizationSettings(
            optimizer="adam",
            lr=0.001,
            betas=(0.9, 0.98),
            eps=1.0e-8,
            weight_decay=0.0,
            max_grad_norm=5.0,
            num_epochs=3,
        ),
        scheduler=SchedulerSettings(name="cosine_anneal", t_max=3, eta_min=0.0),
    )


def test_artifact_contract_is_built_for_runtime_and_preset_inputs(tmp_path: Path) -> None:
    """학습 산출물이 런타임·preset 입력 계약대로 모두 생성되는지 검증한다.

    기대 결과: 체크포인트·metrics·id_maps·sequence summary·inference bundle·preset manifest
    파일이 지정 경로에 빠짐없이 만들어진다.

    Args:
        tmp_path: pytest 임시 디렉터리.

    Returns:
        None.

    Raises:
        AssertionError: 산출물 파일 중 하나라도 생성되지 않으면 발생한다.

    Side Effects:
        임시 디렉터리에 학습 산출물과 config·preset 파일을 기록한다.
    """
    prepared_dataset = _build_prepared_dataset(tmp_path)
    sequence_data = build_sequence_splits(
        prepared_dataset,
        split_strategy="ratio",
        ratio=(8, 1, 1),
        min_interactions=5,
        min_item_interactions=1,
    )
    artifact_paths = build_run_artifact_paths(
        result_root=tmp_path / "result",
        dataset_name="ml-100k",
        model_name="sasrec",
    )

    model = SASRec(
        num_items=10,
        max_seq_len=5,
        hidden_units=8,
        num_heads=2,
        num_layers=2,
        dropout=0.1,
        scale_embedding=True,
        norm_first=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
    config_dir = tmp_path / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    data_config_path = config_dir / "data_settings.yaml"
    model_config_path = config_dir / "sasrec_settings.yaml"
    data_config_path.write_text("dataset: ml-100k\n", encoding="utf-8")
    model_config_path.write_text("model:\n  name: sasrec\n", encoding="utf-8")

    valid_metrics = {"hit@10": 0.5, "ndcg@10": 0.4, "mrr@10": 0.3}
    test_metrics = {"hit@10": 0.6, "ndcg@10": 0.5, "mrr@10": 0.4}

    checkpoint_path = save_checkpoint(
        path=artifact_paths.checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=2,
        metrics=valid_metrics,
        metadata={"dataset": "ml-100k", "model": "sasrec"},
    )
    save_metrics(artifact_paths.valid_metrics_path, split_name="valid", epoch=2, metrics=valid_metrics, monitor_metric="ndcg@10")
    save_metrics(artifact_paths.test_metrics_path, split_name="test", epoch=2, metrics=test_metrics, monitor_metric="ndcg@10")
    save_config_snapshot(
        artifact_paths.config_snapshot_path,
        data_settings=_build_data_settings(),
        sasrec_settings=_build_sasrec_settings(),
        cli_overrides={"seed": 42},
    )
    save_id_maps(artifact_paths.id_maps_path, prepared_dataset=prepared_dataset, sequence_data=sequence_data)
    sequence_summary_path = save_sequence_summary(
        artifact_paths.preset_input_dir / "sequence_summary.json",
        sequence_data=sequence_data,
        prepared_dataset=prepared_dataset,
    )
    inference_bundle_manifest_path = save_inference_bundle(
        bundle_dir=artifact_paths.inference_bundle_dir,
        checkpoint_path=checkpoint_path,
        data_config_path=data_config_path,
        model_config_path=model_config_path,
        config_snapshot_path=artifact_paths.config_snapshot_path,
        id_maps_path=artifact_paths.id_maps_path,
        sequence_summary_path=sequence_summary_path,
        valid_metrics_path=artifact_paths.valid_metrics_path,
        test_metrics_path=artifact_paths.test_metrics_path,
        monitor_metric="ndcg@10",
    )
    preset_manifest_path = build_preset_manifest(
        analysis_root=tmp_path / "result" / "analysis" / "presets",
        sequence_data=sequence_data,
        sequence_summary_path=sequence_summary_path,
        inference_bundle_manifest_path=inference_bundle_manifest_path,
        candidate_count=3,
    )

    assert artifact_paths.checkpoint_path.exists()
    assert artifact_paths.valid_metrics_path.exists()
    assert artifact_paths.test_metrics_path.exists()
    assert artifact_paths.id_maps_path.exists()
    assert sequence_summary_path.exists()
    assert inference_bundle_manifest_path.exists()
    assert preset_manifest_path.exists()
