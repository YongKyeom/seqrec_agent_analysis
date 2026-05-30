"""Preset 사례 생성 전 단계 manifest를 만드는 모듈.

대표 사용자를 길이 분포 기준으로 뽑고, family 디렉터리 구조와 manifest를 준비한다.
preset_cases 모듈이 이 manifest를 받아 실제 사례 JSON을 채운다.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from src.training.artifacts import write_json
from src.training.datasets import PreparedSequenceData, UserSplitSummary

PRESET_FAMILIES = {
    "recency": "최근성 변화 시나리오",
    "reorder": "순서 변경 시나리오",
    "genre_removal": "장르 제거 시나리오",
}


def _timestamp() -> str:
    """UTC ISO 타임스탬프를 반환한다.

    Args:
        없음.

    Returns:
        str: UTC ISO 8601 문자열.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return datetime.now(UTC).isoformat()


def _select_candidate_users(split_summaries: list[UserSplitSummary], *, candidate_count: int) -> list[UserSplitSummary]:
    """preset 분석에 사용할 대표 사용자를 선택한다.

    Args:
        split_summaries: 사용자 split 요약 목록.
        candidate_count: 선택할 후보 수.

    Returns:
        list[UserSplitSummary]: 길이 분포를 반영해 뽑은 후보 목록.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    eligible = [
        summary
        for summary in split_summaries
        if len(summary.train_items) >= 10 and len(summary.valid_items) >= 1 and len(summary.test_items) >= 1
    ]
    if not eligible:
        eligible = [summary for summary in split_summaries if len(summary.train_items) >= 3]

    eligible = sorted(eligible, key=lambda summary: (len(summary.full_items), summary.user_index))
    if len(eligible) <= candidate_count:
        return eligible

    positions = []
    for index in range(candidate_count):
        if candidate_count == 1:
            positions.append(0)
        else:
            positions.append(round(index * (len(eligible) - 1) / (candidate_count - 1)))

    unique_positions = []
    for position in positions:
        if position not in unique_positions:
            unique_positions.append(position)

    while len(unique_positions) < candidate_count and len(unique_positions) < len(eligible):
        for position in range(len(eligible)):
            if position not in unique_positions:
                unique_positions.append(position)
            if len(unique_positions) == candidate_count:
                break

    return [eligible[position] for position in unique_positions]


def _build_length_thresholds(split_summaries: list[UserSplitSummary]) -> tuple[int, int]:
    """사용자 길이 그룹 구분용 임계값을 계산한다.

    Args:
        split_summaries: 사용자 split 요약 목록.

    Returns:
        tuple[int, int]: `short_max`, `medium_max` 임계값.

    Raises:
        ValueError: 입력이 비어 있으면 발생한다.

    Side Effects:
        없음.
    """
    if not split_summaries:
        raise ValueError("사용자 길이 임계값을 계산할 split_summaries가 비어 있습니다.")

    lengths = sorted(len(summary.full_items) for summary in split_summaries)
    short_index = max(0, round((len(lengths) - 1) * 0.33))
    medium_index = max(short_index, round((len(lengths) - 1) * 0.67))
    return lengths[short_index], lengths[medium_index]


def _resolve_user_group(*, history_length: int, short_max: int, medium_max: int) -> str:
    """사용자 길이를 short/medium/long 그룹으로 매핑한다.

    Args:
        history_length: 전체 시퀀스 길이.
        short_max: short 상한.
        medium_max: medium 상한.

    Returns:
        str: 사용자 길이 그룹 라벨.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    if history_length <= short_max:
        return "short"
    if history_length <= medium_max:
        return "medium"
    return "long"


def build_preset_manifest(
    *,
    analysis_root: Path,
    sequence_data: PreparedSequenceData,
    sequence_summary_path: Path,
    inference_bundle_manifest_path: Path,
    candidate_count: int = 9,
) -> Path:
    """다음 단계용 preset manifest와 디렉터리 구조를 생성한다.

    Args:
        analysis_root: `result/analysis/presets` 루트 디렉터리.
        sequence_data: 학습/평가 분할 결과.
        sequence_summary_path: split 요약 JSON 경로.
        inference_bundle_manifest_path: inference bundle manifest 경로.
        candidate_count: 대표 사용자 수.

    Returns:
        Path: 저장된 manifest 경로.

    Raises:
        OSError: 파일 쓰기 또는 디렉터리 생성이 실패할 때 발생한다.

    Side Effects:
        preset family 디렉터리와 manifest 파일을 생성한다.
    """
    analysis_root.mkdir(parents=True, exist_ok=True)
    for family_name in PRESET_FAMILIES:
        (analysis_root / family_name).mkdir(parents=True, exist_ok=True)

    candidate_users = _select_candidate_users(
        list(sequence_data.split_summaries.values()),
        candidate_count=candidate_count,
    )
    short_max, medium_max = _build_length_thresholds(list(sequence_data.split_summaries.values()))
    candidate_payload = []
    for index, summary in enumerate(candidate_users, start=1):
        history_length = len(summary.full_items)
        candidate_payload.append(
            {
                "preset_user_id": f"preset_user_{index:02d}",
                "user_index": summary.user_index,
                "raw_user_id": summary.raw_user_id,
                "train_length": len(summary.train_items),
                "valid_length": len(summary.valid_items),
                "test_length": len(summary.test_items),
                "full_length": history_length,
                "user_group": _resolve_user_group(
                    history_length=history_length,
                    short_max=short_max,
                    medium_max=medium_max,
                ),
                "source_sequence_summary": str(sequence_summary_path),
            }
        )

    payload = {
        "status": "ready_for_case_generation",
        "dataset": "ml-100k",
        "model": "sasrec",
        "created_at": _timestamp(),
        "source_sequence_summary": str(sequence_summary_path),
        "source_inference_bundle_manifest": str(inference_bundle_manifest_path),
        "families": [
            {
                "family_id": family_name,
                "description": description,
                "path": str(analysis_root / family_name),
                "case_schema_version": 1,
            }
            for family_name, description in PRESET_FAMILIES.items()
        ],
        "candidate_users": candidate_payload,
    }
    return write_json(analysis_root / "manifest.json", payload)
