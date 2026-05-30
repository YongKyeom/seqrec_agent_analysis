"""학습용 시퀀스를 분석 단계에서 다시 복원하는 모듈.

최종 학습과 같은 필터·분할 규칙으로 시퀀스 데이터를 만든다.
raw user id 기준 전체 시퀀스 사전을 분석 코드가 바로 쓸 형태로 제공한다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.data.ml100k_pipeline import prepare_ml100k_dataset
from src.training.datasets import PreparedSequenceData, build_sequence_splits


def load_trainable_sequence_data(
    *,
    dataset_name: str,
    project_root: Path,
    data_settings: dict[str, Any],
    log_dir: Path | None = None,
) -> PreparedSequenceData:
    """최종 학습과 동일한 필터/분할 규칙으로 시퀀스 데이터를 다시 구성한다.

    Args:
        dataset_name: 대상 데이터셋 이름.
        project_root: 프로젝트 루트 경로.
        data_settings: `data_settings.yaml`에서 읽은 설정 사전.
        log_dir: 데이터 준비 로그를 남길 디렉터리.

    Returns:
        PreparedSequenceData: 학습/검증/테스트 분할이 반영된 시퀀스 데이터.

    Raises:
        FileNotFoundError: raw data 또는 canonical 파일이 없을 때 발생할 수 있다.
        ValueError: split 설정이 잘못되었을 때 발생할 수 있다.

    Side Effects:
        필요 시 raw 파일 점검과 canonical 파일 재생성을 수행할 수 있다.
    """
    canonical_path = project_root / "data" / f"{dataset_name}.txt"
    prepared_dataset = prepare_ml100k_dataset(
        canonical_path=canonical_path,
        raw_root=project_root / "data" / "raw" / dataset_name,
        min_user_interactions=int(data_settings["split"]["min_interactions"]),
        min_item_interactions=int(data_settings["split"]["min_item_interactions"]),
        overwrite=False,
        log_dir=log_dir,
    )
    return build_sequence_splits(
        prepared_dataset,
        split_strategy=str(data_settings["split"]["strategy"]),
        ratio=tuple(int(value) for value in data_settings["split"]["ratio"]),
        min_interactions=int(data_settings["split"]["min_interactions"]),
        min_item_interactions=int(data_settings["split"]["min_item_interactions"]),
    )


def build_trainable_user_sequences(sequence_data: PreparedSequenceData) -> dict[str, list[int]]:
    """PreparedSequenceData에서 raw user id 기준 전체 학습 대상 시퀀스를 복원한다.

    Args:
        sequence_data: 분할이 반영된 시퀀스 데이터.

    Returns:
        dict[str, list[int]]: raw user id 기준 full item sequence 사전.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return {
        summary.raw_user_id: list(summary.full_items)
        for summary in sequence_data.split_summaries.values()
    }
