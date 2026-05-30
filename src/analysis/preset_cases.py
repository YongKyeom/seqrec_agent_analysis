"""Streamlit preset 라이브러리에 쓸 사례 JSON을 생성하는 모듈.

대표 사용자 시퀀스에 최근성·순서·장르 편집을 적용해 수정 전후 추천을 비교한다.
비교 결과를 manifest와 family/user/case JSON으로 다시 저장한다.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.analysis.preset_manifest import PRESET_FAMILIES, build_preset_manifest
from src.analysis.trainable_sequences import build_trainable_user_sequences, load_trainable_sequence_data
from src.services.common import (
    build_attention_visualization,
    build_runtime_paths,
    build_score_delta_records,
    load_catalog_store,
    load_preset_store,
)
from src.services.common.catalog import CatalogStore
from src.services.common.contracts import GatewayCompareRequest, GatewayCompareResponse
from src.services.gateway.clients import DirectAgentClient, DirectInferenceClient
from src.services.gateway.service import GatewayService
from src.training.artifacts import write_json
from src.utils.logger import get_logger


@dataclass(frozen=True)
class PresetCaseDefinition:
    """단일 preset case 계산 정의.

    Args:
        family_id: 사례 묶음 id(recency/reorder/genre_removal).
        case_id: 묶음 안에서 사례를 구분하는 id.
        case_title: 화면 표시용 사례 제목.
        edit_description: 시퀀스 편집 내용을 설명하는 문장.
        original_sequence: 편집 전 내부 item id 시퀀스.
        edited_sequence: 편집 후 내부 item id 시퀀스.
        tags: 분석 태그 목록.
        focus_genre: 장르 제거 사례에서 제거 대상 장르. 없으면 None.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    family_id: str
    case_id: str
    case_title: str
    edit_description: str
    original_sequence: list[int]
    edited_sequence: list[int]
    tags: list[str] = field(default_factory=list)
    focus_genre: str | None = None


def _parse_args() -> argparse.Namespace:
    """CLI 인자를 파싱한다.

    Args:
        없음.

    Returns:
        argparse.Namespace: 파싱된 인자 객체.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    parser = argparse.ArgumentParser(description="Build preset compare cases for the Streamlit preset library.")
    parser.add_argument("--dataset-name", default="ml-100k")
    parser.add_argument("--candidate-count", type=int, default=9)
    parser.add_argument("--top-k", type=int, default=10)
    return parser.parse_args()


def _load_yaml(path: Path) -> dict[str, Any]:
    """YAML 파일을 읽는다.

    Args:
        path: YAML 파일 경로.

    Returns:
        dict[str, Any]: 파싱된 YAML 객체.

    Raises:
        FileNotFoundError: 파일이 없을 때 발생한다.
        yaml.YAMLError: 파싱이 실패하면 발생한다.

    Side Effects:
        파일을 읽는다.
    """
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _build_gateway_service(*, dataset_name: str) -> GatewayService:
    """Preset 계산용 direct gateway 서비스를 구성한다.

    Args:
        dataset_name: 대상 데이터셋 이름.

    Returns:
        GatewayService: direct backend 기반 gateway 서비스.

    Raises:
        FileNotFoundError: 런타임 입력 산출물이 없을 때 발생할 수 있다.

    Side Effects:
        catalog/preset 파일을 읽고 backend client를 초기화한다.
    """
    runtime_paths = build_runtime_paths(dataset_name=dataset_name)
    load_catalog_store.cache_clear()
    load_preset_store.cache_clear()
    return GatewayService(
        catalog_store=load_catalog_store(
            str(runtime_paths.movie_catalog_path),
            str(runtime_paths.title_search_index_path),
        ),
        preset_store=load_preset_store(str(runtime_paths.preset_manifest_path)),
        inference_client=DirectInferenceClient(),
        agent_client=DirectAgentClient(),
    )


def _resolve_title(catalog_store: CatalogStore, internal_item_id: int) -> str:
    """내부 item id를 대표 제목으로 변환한다.

    Args:
        catalog_store: 메타데이터 카탈로그 저장소.
        internal_item_id: 내부 item id.

    Returns:
        str: 대표 제목.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    try:
        return catalog_store.get_record(internal_item_id).canonical_title
    except KeyError:
        return f"Item {internal_item_id}"


def _record_genres(catalog_store: CatalogStore, internal_item_id: int) -> list[str]:
    """아이템의 장르 목록을 반환한다.

    Args:
        catalog_store: 메타데이터 카탈로그 저장소.
        internal_item_id: 내부 item id.

    Returns:
        list[str]: 장르 목록.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    try:
        return list(catalog_store.get_record(internal_item_id).genres)
    except KeyError:
        return []


def _move_tail_window(sequence: list[int], *, window_size: int, rotate_by: int) -> list[int]:
    """tail window를 회전한 새 시퀀스를 만든다.

    Args:
        sequence: 원본 시퀀스.
        window_size: 마지막 window 크기.
        rotate_by: 회전 offset.

    Returns:
        list[int]: 회전된 시퀀스.

    Raises:
        ValueError: `window_size`가 유효하지 않으면 발생한다.

    Side Effects:
        없음.
    """
    if window_size <= 0 or len(sequence) < window_size:
        raise ValueError("tail window 크기가 시퀀스보다 큽니다.")

    tail = sequence[-window_size:]
    rotated = tail[rotate_by:] + tail[:rotate_by]
    return sequence[:-window_size] + rotated


def _build_recency_cases(sequence: list[int]) -> list[PresetCaseDefinition]:
    """최근성 변화 계열 preset case 정의를 만든다.

    Args:
        sequence: 사용자 전체 시퀀스.

    Returns:
        list[PresetCaseDefinition]: 생성 가능한 case 목록.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    cases: list[PresetCaseDefinition] = []
    if len(sequence) >= 8:
        cases.append(
            PresetCaseDefinition(
                family_id="recency",
                case_id="drop_last_1",
                case_title="가장 최근 영화 1편 제거",
                edit_description="시퀀스의 마지막 영화 1편을 제거해 최근성 민감도를 본다.",
                original_sequence=list(sequence),
                edited_sequence=list(sequence[:-1]),
                tags=["recency", "remove_last"],
            )
        )
    if len(sequence) >= 10:
        cases.append(
            PresetCaseDefinition(
                family_id="recency",
                case_id="drop_last_3",
                case_title="가장 최근 영화 3편 제거",
                edit_description="마지막 3편을 제거해 최신 문맥이 추천에 주는 영향을 비교한다.",
                original_sequence=list(sequence),
                edited_sequence=list(sequence[:-3]),
                tags=["recency", "trim_recent_window"],
            )
        )
    return cases


def _build_reorder_cases(sequence: list[int]) -> list[PresetCaseDefinition]:
    """순서 변경 계열 preset case 정의를 만든다.

    Args:
        sequence: 사용자 전체 시퀀스.

    Returns:
        list[PresetCaseDefinition]: 생성 가능한 case 목록.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    cases: list[PresetCaseDefinition] = []
    if len(sequence) >= 8:
        window = min(6, len(sequence))
        cases.append(
            PresetCaseDefinition(
                family_id="reorder",
                case_id="reverse_tail6",
                case_title="최근 6편 순서 반전",
                edit_description="가장 최근 6편의 순서를 완전히 뒤집어 순서 민감도를 확인한다.",
                original_sequence=list(sequence),
                edited_sequence=sequence[:-window] + list(reversed(sequence[-window:])),
                tags=["reorder", "reverse"],
            )
        )
        cases.append(
            PresetCaseDefinition(
                family_id="reorder",
                case_id="rotate_tail6",
                case_title="최근 6편 순환 이동",
                edit_description="최근 6편을 두 칸 회전해 순서 정보만 바꾼다.",
                original_sequence=list(sequence),
                edited_sequence=_move_tail_window(sequence, window_size=window, rotate_by=min(2, window - 1)),
                tags=["reorder", "rotate"],
            )
        )
    return cases


def _build_genre_removal_case(sequence: list[int], *, catalog_store: CatalogStore) -> list[PresetCaseDefinition]:
    """장르 제거 계열 preset case 정의를 만든다.

    Args:
        sequence: 사용자 전체 시퀀스.
        catalog_store: 메타데이터 카탈로그 저장소.

    Returns:
        list[PresetCaseDefinition]: 생성 가능한 case 목록.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    if len(sequence) < 10:
        return []

    tail_window = sequence[-12:]
    genre_counts: dict[str, int] = {}
    for item_id in tail_window:
        for genre in _record_genres(catalog_store, item_id):
            genre_counts[genre] = genre_counts.get(genre, 0) + 1

    if not genre_counts:
        return []

    target_genre, target_count = max(genre_counts.items(), key=lambda row: (row[1], row[0]))
    if target_count < 2:
        return []

    removable_positions: list[int] = []
    for index in range(len(sequence) - 1, max(-1, len(sequence) - 13), -1):
        if target_genre in _record_genres(catalog_store, sequence[index]):
            removable_positions.append(index)
        if len(removable_positions) == 2:
            break

    if not removable_positions:
        return []

    edited_sequence = [item for index, item in enumerate(sequence) if index not in set(removable_positions)]
    if len(edited_sequence) < 5:
        return []

    sanitized_genre = target_genre.lower().replace(" ", "_").replace("'", "")
    return [
        PresetCaseDefinition(
            family_id="genre_removal",
            case_id=f"remove_recent_{sanitized_genre}",
            case_title=f"최근 문맥에서 {target_genre} 장르 제거",
            edit_description=f"최근 12편 안에서 {target_genre} 장르가 붙은 작품을 최대 2편 제거한다.",
            original_sequence=list(sequence),
            edited_sequence=edited_sequence,
            tags=["genre_removal", "metadata_driven"],
            focus_genre=target_genre,
        )
    ]


def _build_case_definitions(sequence: list[int], *, catalog_store: CatalogStore) -> list[PresetCaseDefinition]:
    """사용자 시퀀스로부터 family별 preset case 정의를 모은다.

    Args:
        sequence: 사용자 전체 시퀀스.
        catalog_store: 메타데이터 카탈로그 저장소.

    Returns:
        list[PresetCaseDefinition]: family별 case 정의 목록.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    definitions = [
        *_build_recency_cases(sequence),
        *_build_reorder_cases(sequence),
        *_build_genre_removal_case(sequence, catalog_store=catalog_store),
    ]
    return [
        case
        for case in definitions
        if case.original_sequence != case.edited_sequence
    ]


def _build_case_summary(compare_response: GatewayCompareResponse, *, case_title: str) -> str:
    """Preset case 대표 요약 문장을 만든다.

    Args:
        compare_response: 계산된 compare 응답.
        case_title: 사례 제목.

    Returns:
        str: 카드/목록에 쓸 짧은 요약 문장.

    Raises:
        IndexError: 추천 결과가 비어 있으면 발생할 수 있다.

    Side Effects:
        없음.
    """
    before_top1 = compare_response.before_recommendations[0].canonical_title
    after_top1 = compare_response.after_recommendations[0].canonical_title
    new_count = sum(1 for item in compare_response.rank_changes if item.movement == "new")
    dropped_count = sum(1 for item in compare_response.rank_changes if item.movement == "dropped")
    return (
        f"{case_title}: 1위 추천이 {before_top1}에서 {after_top1}(으)로 바뀌었고, "
        f"Top-{len(compare_response.after_recommendations)}에서 신규 {new_count}개, 이탈 {dropped_count}개가 발생했다."
    )


def _title_resolver_factory(catalog_store: CatalogStore) -> Callable[[int], str]:
    """CatalogStore 기반 title resolver 함수를 만든다.

    Args:
        catalog_store: 메타데이터 카탈로그 저장소.

    Returns:
        callable: `internal_item_id -> canonical_title` resolver.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    def _resolve(internal_item_id: int) -> str:
        """내부 item id를 대표 제목으로 바꾼다.

        Args:
            internal_item_id: 내부 item id.

        Returns:
            str: 대표 제목.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        return _resolve_title(catalog_store, internal_item_id)

    return _resolve


def _build_case_payload(
    *,
    gateway_service: GatewayService,
    case_definition: PresetCaseDefinition,
    preset_user: dict[str, object],
    top_k: int,
) -> dict[str, object]:
    """단일 preset case JSON payload를 구성한다.

    Args:
        gateway_service: direct gateway 서비스.
        case_definition: preset case 정의.
        preset_user: manifest candidate user payload.
        top_k: compare Top-K 크기.

    Returns:
        dict[str, object]: 저장 가능한 case JSON payload.

    Raises:
        ValueError: compare 입력이 잘못되면 발생할 수 있다.

    Side Effects:
        inference backend를 호출한다.
    """
    compare_response = gateway_service.compare(
        GatewayCompareRequest(
            original_sequence=case_definition.original_sequence,
            edited_sequence=case_definition.edited_sequence,
            top_k=top_k,
        )
    ).model_copy(
        update={
            "mode": "preset",
            "preset_status": "available",
            "message": f"preset 사례 `{case_definition.case_title}`를 불러왔다.",
        }
    )
    title_resolver = _title_resolver_factory(gateway_service.catalog_store)
    attention_visualization = build_attention_visualization(compare_response, title_resolver=title_resolver)
    score_delta_records = build_score_delta_records(compare_response, title_resolver=title_resolver)
    top_score_delta = max(
        (record for record in score_delta_records if record.score_delta is not None),
        key=lambda record: abs(float(record.score_delta)),
        default=None,
    )

    preset_id = f"{case_definition.family_id}/{preset_user['preset_user_id']}/{case_definition.case_id}"
    return {
        "preset_id": preset_id,
        "family_id": case_definition.family_id,
        "family_label": PRESET_FAMILIES[case_definition.family_id],
        "preset_user_id": preset_user["preset_user_id"],
        "raw_user_id": preset_user["raw_user_id"],
        "user_group": preset_user.get("user_group", "unknown"),
        "case_id": case_definition.case_id,
        "case_title": case_definition.case_title,
        "edit_description": case_definition.edit_description,
        "summary": _build_case_summary(compare_response, case_title=case_definition.case_title),
        "sequence_length": len(case_definition.original_sequence),
        "edited_length": len(case_definition.edited_sequence),
        "focus_genre": case_definition.focus_genre,
        "analysis_tags": case_definition.tags,
        "attention_focus_summary": attention_visualization.focus_shift_summary,
        "top_score_delta_title": top_score_delta.title if top_score_delta else None,
        "top_score_delta_value": (
            round(float(top_score_delta.score_delta), 4)
            if top_score_delta and top_score_delta.score_delta is not None
            else None
        ),
        "compare_response": compare_response.model_dump(mode="json"),
    }


def build_preset_cases(
    *,
    dataset_name: str,
    candidate_count: int = 9,
    top_k: int = 10,
) -> Path:
    """Preset case JSON을 재생성한다.

    Args:
        dataset_name: 대상 데이터셋 이름.
        candidate_count: manifest에 포함할 대표 사용자 수.
        top_k: compare Top-K 크기.

    Returns:
        Path: 저장된 preset manifest 경로.

    Raises:
        FileNotFoundError: inference bundle 또는 metadata 입력이 없으면 발생할 수 있다.
        ValueError: case 생성 입력이 잘못되면 발생할 수 있다.

    Side Effects:
        preset manifest와 family/user/case JSON 파일을 다시 생성한다.
    """
    runtime_paths = build_runtime_paths(dataset_name=dataset_name)
    logger = get_logger(
        name=f"preset_case_builder_{dataset_name}",
        log_dir=runtime_paths.project_root / "log" / "analysis",
    )
    analysis_root = runtime_paths.project_root / "result" / "analysis" / "presets"
    data_settings = _load_yaml(runtime_paths.inference_bundle_dir / "data_settings.yaml")
    sequence_data = load_trainable_sequence_data(
        dataset_name=dataset_name,
        project_root=runtime_paths.project_root,
        data_settings=data_settings,
        log_dir=runtime_paths.project_root / "log" / "analysis",
    )

    manifest_path = build_preset_manifest(
        analysis_root=analysis_root,
        sequence_data=sequence_data,
        sequence_summary_path=runtime_paths.inference_bundle_dir / "sequence_summary.json",
        inference_bundle_manifest_path=runtime_paths.inference_bundle_dir / "bundle_manifest.json",
        candidate_count=candidate_count,
    )
    load_preset_store.cache_clear()
    gateway_service = _build_gateway_service(dataset_name=dataset_name)
    user_sequences = build_trainable_user_sequences(sequence_data)
    manifest = load_preset_store(str(manifest_path)).manifest

    # 이전 case 파일을 지우지 않고 재사용하면 stale case가 섞일 수 있어 family 디렉터리를 명시적으로 비운다.
    for family in manifest.get("families", []):
        family_path = Path(str(family["path"]))
        for case_path in sorted(family_path.glob("**/*.json")):
            case_path.unlink()

    total_cases = 0
    for preset_user in manifest.get("candidate_users", []):
        raw_user_id = str(preset_user["raw_user_id"])
        original_sequence = user_sequences.get(raw_user_id, [])
        if len(original_sequence) < 8:
            logger.info("사용자 %s는 시퀀스가 짧아 preset case 생성을 건너뜁니다.", raw_user_id)
            continue

        case_definitions = _build_case_definitions(
            original_sequence,
            catalog_store=gateway_service.catalog_store,
        )
        for case_definition in case_definitions:
            payload = _build_case_payload(
                gateway_service=gateway_service,
                case_definition=case_definition,
                preset_user=preset_user,
                top_k=top_k,
            )
            output_path = analysis_root / case_definition.family_id / str(preset_user["preset_user_id"]) / f"{case_definition.case_id}.json"
            write_json(output_path, payload)
            total_cases += 1

    logger.info("Preset case 생성을 완료했습니다. candidate_users=%d total_cases=%d", len(manifest.get("candidate_users", [])), total_cases)
    return manifest_path


def main() -> None:
    """CLI 진입점이다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        preset case JSON과 로그 파일을 생성한다.
    """
    parsed = _parse_args()
    build_preset_cases(
        dataset_name=str(parsed.dataset_name),
        candidate_count=int(parsed.candidate_count),
        top_k=int(parsed.top_k),
    )


if __name__ == "__main__":
    main()
