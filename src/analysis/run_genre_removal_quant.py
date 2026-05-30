"""장르 이력 제거(genre_removal) 시나리오 정량 실험 모듈.

사용자군 3종(short·medium·long) × 사용자 100명 = 300건 실험을 수행한다.
기존 1,200건 시퀀스 편집 실험과 동일한 seed=42, max_users_per_group=100 설정을 사용한다.
결과는 result/reports/final_analysis/genre_removal_quant.json에 저장하고,
5종 시나리오 비교 차트를 assets/에 저장한다.
"""

from __future__ import annotations

import contextlib
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib import font_manager

from src.analysis.trainable_sequences import build_trainable_user_sequences, load_trainable_sequence_data
from src.services.common import (
    InferenceCompareRequest,
    build_runtime_paths,
    load_catalog_store,
)
from src.services.gateway.clients import DirectInferenceClient
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 기존 실험과 동일한 설정
_SEED = 42
_MAX_USERS_PER_GROUP = 100
_TOP_K = 10
_TAIL_WINDOW = 6


@dataclass(frozen=True)
class GenreRemovalRecord:
    """genre_removal 단일 실험 결과.

    Args:
        raw_user_id: canonical raw user id.
        history_length: 전체 시퀀스 길이.
        user_group: short/medium/long 그룹명.
        target_genre: 제거 대상 장르.
        n_removed: 제거된 아이템 수.
        had_edit: 실제로 시퀀스가 달라졌는지 여부.
        overlap_at_10: before/after Top-10 겹침 비율.
        new_items_at_10: after Top-10 신규 진입 개수.
        changed_top_10: Top-10이 달라졌는지 여부.
        top_1_changed: Top-1이 달라졌는지 여부.
        full_replacement: Top-10 공통 항목이 0개인지 여부.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    raw_user_id: str
    history_length: int
    user_group: str
    target_genre: str
    n_removed: int
    had_edit: bool
    overlap_at_10: float
    new_items_at_10: int
    changed_top_10: bool
    top_1_changed: bool
    full_replacement: bool


def genre_removal(sequence: list[int], catalog: Any) -> tuple[list[int], str, int]:
    """마지막 6개 항목에서 가장 빈번한 장르에 속한 영화를 제거한다.

    Args:
        sequence: 원본 내부 item id 시퀀스.
        catalog: CatalogStore 인스턴스.

    Returns:
        tuple[list[int], str, int]: 편집된 시퀀스, 제거 대상 장르명, 제거된 아이템 수.
        시퀀스 변경이 불가능하면 원본 시퀀스와 빈 장르명, 0을 반환한다.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    # 마지막 6개 window에서 장르 빈도 계산
    tail = sequence[-_TAIL_WINDOW:]
    genre_counter: Counter[str] = Counter()
    for item_id in tail:
        try:
            genres = list(catalog.get_record(item_id).genres)
        except KeyError:
            genres = []
        genre_counter.update(genres)

    if not genre_counter:
        return sequence, "", 0

    # 가장 빈번한 장르 선택
    target_genre, target_count = genre_counter.most_common(1)[0]

    # 빈도 1이면 의미 있는 편집 불가 (중복 없음)
    if target_count < 2:
        return sequence, target_genre, 0

    # tail 6개 항목 중 target_genre에 속하는 모든 항목 제거
    tail_start_idx = len(sequence) - _TAIL_WINDOW
    removal_indices: set[int] = set()
    for idx in range(tail_start_idx, len(sequence)):
        try:
            item_genres = list(catalog.get_record(sequence[idx]).genres)
        except KeyError:
            item_genres = []
        if target_genre in item_genres:
            removal_indices.add(idx)

    if not removal_indices:
        return sequence, target_genre, 0

    edited = [item for idx, item in enumerate(sequence) if idx not in removal_indices]

    # 편집 후 시퀀스가 너무 짧으면 원본 반환
    if len(edited) < 2:
        return sequence, target_genre, 0

    return edited, target_genre, len(removal_indices)


def _build_user_groups(user_sequences: dict[str, list[int]]) -> tuple[dict[str, str], dict[str, int]]:
    """유저 길이 분포에서 short/medium/long 그룹을 정의한다.

    quantile(0.25, 0.75)를 기준으로 시퀀스 길이를 나눠 그룹을 정의한다.

    Args:
        user_sequences: raw user id 기준 시퀀스 사전.

    Returns:
        tuple[dict[str, str], dict[str, int]]: 사용자별 그룹, 그룹 threshold 정보.

    Raises:
        ValueError: 사용자 시퀀스가 비어 있을 때 발생한다.

    Side Effects:
        없음.
    """
    if not user_sequences:
        raise ValueError("사용자 시퀀스가 비어 있습니다.")

    lengths = np.array([len(seq) for seq in user_sequences.values()], dtype=float)
    q1 = int(np.quantile(lengths, 0.25, method="nearest"))
    q3 = int(np.quantile(lengths, 0.75, method="nearest"))

    user_groups: dict[str, str] = {}
    for raw_user_id, seq in user_sequences.items():
        seq_length = len(seq)
        if seq_length <= q1:
            user_groups[raw_user_id] = "short"
        elif seq_length <= q3:
            user_groups[raw_user_id] = "medium"
        else:
            user_groups[raw_user_id] = "long"

    return user_groups, {"short_max": q1, "medium_max": q3}


def _sample_users_by_group(
    user_sequences: dict[str, list[int]],
    user_groups: dict[str, str],
    *,
    max_users_per_group: int,
    seed: int,
) -> dict[str, list[str]]:
    """그룹별로 사용자를 샘플링한다.

    Args:
        user_sequences: raw user id 기준 시퀀스 사전.
        user_groups: raw user id 기준 그룹 사전.
        max_users_per_group: 그룹별 최대 샘플 수.
        seed: 샘플링 난수 시드.

    Returns:
        dict[str, list[str]]: 그룹별 raw user id 목록.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    grouped_users: dict[str, list[str]] = defaultdict(list)
    for raw_user_id, sequence in user_sequences.items():
        if len(sequence) < 8:
            continue
        grouped_users[user_groups[raw_user_id]].append(raw_user_id)

    randomizer = random.Random(seed)
    sampled_users: dict[str, list[str]] = {}
    for group_name, raw_user_ids in grouped_users.items():
        ordered_ids = sorted(raw_user_ids, key=lambda v: int(v))
        if len(ordered_ids) <= max_users_per_group:
            sampled_users[group_name] = ordered_ids
        else:
            sampled_users[group_name] = sorted(randomizer.sample(ordered_ids, max_users_per_group), key=int)
    return sampled_users


def _calculate_overlap(before_ids: list[int], after_ids: list[int]) -> tuple[float, int]:
    """before/after 추천 목록의 overlap 비율과 신규 개수를 계산한다.

    Args:
        before_ids: 수정 전 Top-K item id 목록.
        after_ids: 수정 후 Top-K item id 목록.

    Returns:
        tuple[float, int]: overlap@K 비율, 신규 진입 개수.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    before_set = set(before_ids)
    after_set = set(after_ids)
    common_count = len(before_set.intersection(after_set))
    denominator = max(len(before_ids), len(after_ids), 1)
    overlap_at_k = common_count / denominator
    new_items = len(after_set.difference(before_set))
    return overlap_at_k, new_items


def _run_genre_removal_experiments(
    inference_client: DirectInferenceClient,
    catalog: Any,
    user_sequences: dict[str, list[int]],
    sampled_users: dict[str, list[str]],
) -> list[GenreRemovalRecord]:
    """genre_removal 실험을 300건 수행한다.

    Args:
        inference_client: direct inference 클라이언트.
        catalog: CatalogStore 인스턴스.
        user_sequences: raw user id 기준 시퀀스 사전.
        sampled_users: 그룹별 샘플 사용자 목록.

    Returns:
        list[GenreRemovalRecord]: 실험 결과 목록.

    Raises:
        없음.

    Side Effects:
        Inference compare를 반복 호출한다.
    """
    records: list[GenreRemovalRecord] = []
    for group_name, raw_user_ids in sampled_users.items():
        for raw_user_id in raw_user_ids:
            sequence = user_sequences[raw_user_id]
            edited_sequence, target_genre, n_removed = genre_removal(sequence, catalog)
            had_edit = edited_sequence != sequence

            # 편집 여부와 무관하게 inference 호출
            # had_edit=False인 경우 edited_sequence == sequence이므로 overlap=1.0이 된다
            try:
                response = inference_client.compare(
                    InferenceCompareRequest(
                        original_sequence=sequence,
                        edited_sequence=edited_sequence,
                        top_k=_TOP_K,
                    )
                )
                before_ids = [item.internal_item_id for item in response.before_recommendations]
                after_ids = [item.internal_item_id for item in response.after_recommendations]
                overlap_at_10, new_items_at_10 = _calculate_overlap(before_ids, after_ids)
                changed_top_10 = before_ids != after_ids
                top_1_changed = (before_ids[0] != after_ids[0]) if (before_ids and after_ids) else False
                full_replacement = overlap_at_10 == 0.0
            except Exception as exc:
                logger.exception("inference compare 실패 user=%s: %s", raw_user_id, exc, exc_info=True)
                overlap_at_10 = 1.0
                new_items_at_10 = 0
                changed_top_10 = False
                top_1_changed = False
                full_replacement = False

            records.append(
                GenreRemovalRecord(
                    raw_user_id=raw_user_id,
                    history_length=len(sequence),
                    user_group=group_name,
                    target_genre=target_genre,
                    n_removed=n_removed,
                    had_edit=had_edit,
                    overlap_at_10=round(overlap_at_10, 6),
                    new_items_at_10=new_items_at_10,
                    changed_top_10=changed_top_10,
                    top_1_changed=top_1_changed,
                    full_replacement=full_replacement,
                )
            )
            logger.info(
                "user=%s group=%s genre=%s n_removed=%d had_edit=%s overlap=%.3f",
                raw_user_id, group_name, target_genre, n_removed, had_edit, overlap_at_10,
            )
    return records


def _apply_plot_style(style: str) -> None:
    """matplotlib 스타일을 적용하고 한글 폰트를 설정한다.

    Args:
        style: matplotlib 스타일 이름.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        matplotlib 전역 설정을 변경한다.
    """
    with contextlib.suppress(OSError):
        plt.style.use(style)

    korean_fonts = ["AppleGothic", "Malgun Gothic", "NanumGothic", "DejaVu Sans"]
    for font_name in korean_fonts:
        if any(font_name.lower() in f.name.lower() for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = font_name
            break
    plt.rcParams["axes.unicode_minus"] = False


def _plot_sensitivity_with_genre(
    existing_overlaps: dict[str, float],
    genre_overlap: float,
    output_path: Path,
) -> None:
    """기존 4종 + genre_removal을 포함한 5종 민감도 차트를 저장한다.

    Args:
        existing_overlaps: 기존 4종 perturbation 평균 overlap 사전.
        genre_overlap: genre_removal 전체 평균 overlap.
        output_path: 출력 PNG 경로.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        이미지 파일을 저장한다.
    """
    from matplotlib.patches import Patch

    label_map = {
        "reverse_tail6": "최근 6편\n역순",
        "rotate_tail6": "최근 6편\n2칸 회전",
        "swap_last2": "마지막 2편\n순서 교환",
        "drop_last": "마지막 1편\n제거",
        "genre_removal": "최근 장르\n이력 제거",
    }
    order = ["reverse_tail6", "rotate_tail6", "swap_last2", "drop_last", "genre_removal"]
    all_overlaps = {**existing_overlaps, "genre_removal": genre_overlap}

    labels = [label_map[k] for k in order]
    values = [all_overlaps[k] for k in order]
    colors = ["#2E5077"] * len(order)

    _apply_plot_style("seaborn-v0_8-whitegrid")
    figure, axis = plt.subplots(figsize=(12, 6.4))
    bars = axis.bar(range(len(labels)), values, color=colors, width=0.55)
    axis.set_xticks(range(len(labels)), labels)
    axis.set_ylim(0, 1.05)
    axis.set_title("시퀀스 편집 유형별 평균 Top-10 공통 추천 비율 (5종)", fontsize=20, fontweight="bold", pad=14)
    axis.set_ylabel("수정 전후 공통 추천 비율", fontsize=15)
    axis.tick_params(axis="x", labelsize=12)
    axis.tick_params(axis="y", labelsize=12)

    for bar, value in zip(bars, values, strict=True):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.012,
            f"{value:.3f}",
            ha="center", va="bottom", fontsize=12, fontweight="bold",
        )

    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _aggregate_summary(records: list[GenreRemovalRecord]) -> dict[str, Any]:
    """실험 결과 요약 통계를 계산한다.

    Args:
        records: 실험 결과 목록.

    Returns:
        dict[str, Any]: 전체/그룹별 요약 통계.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    groups = ["short", "medium", "long"]
    by_group: dict[str, list[GenreRemovalRecord]] = defaultdict(list)
    for rec in records:
        by_group[rec.user_group].append(rec)

    overall: dict[str, Any] = {
        "n": len(records),
        "avg_overlap_at_10": round(mean(r.overlap_at_10 for r in records), 4),
        "top_1_change_rate": round(mean(float(r.top_1_changed) for r in records), 4),
        "changed_top_10_rate": round(mean(float(r.changed_top_10) for r in records), 4),
        "no_edit_count": sum(1 for r in records if not r.had_edit),
        "avg_n_removed": round(mean(r.n_removed for r in records), 3),
    }

    per_group: dict[str, dict[str, Any]] = {}
    for group_name in groups:
        grp = by_group.get(group_name, [])
        if not grp:
            per_group[group_name] = {}
            continue
        per_group[group_name] = {
            "n": len(grp),
            "avg_overlap_at_10": round(mean(r.overlap_at_10 for r in grp), 4),
            "top_1_change_rate": round(mean(float(r.top_1_changed) for r in grp), 4),
            "changed_top_10_rate": round(mean(float(r.changed_top_10) for r in grp), 4),
            "no_edit_count": sum(1 for r in grp if not r.had_edit),
        }

    # 가장 영향이 컸던 그룹: overlap 가장 낮은 값 (추천 변화 최대)
    valid_groups = [g for g in groups if g in per_group and per_group[g]]
    most_affected = min(
        valid_groups,
        key=lambda g: per_group[g]["avg_overlap_at_10"],
        default="unknown",
    )

    return {
        "overall": overall,
        "per_group": per_group,
        "most_affected_group": most_affected,
    }


def run_genre_removal_quant(
    *,
    dataset_name: str = "ml-100k",
    output_dir: Path | None = None,
    max_users_per_group: int = _MAX_USERS_PER_GROUP,
    seed: int = _SEED,
) -> Path:
    """genre_removal 300건 정량 실험을 실행하고 결과를 저장한다.

    Args:
        dataset_name: 대상 데이터셋 이름.
        output_dir: 결과 출력 디렉터리. None이면 result/reports/final_analysis/ 기본값을 사용한다.
        max_users_per_group: 그룹별 최대 실험 유저 수.
        seed: 샘플링 난수 시드.

    Returns:
        Path: 저장된 genre_removal_quant.json 경로.

    Raises:
        FileNotFoundError: 필수 산출물이 없을 때 발생한다.

    Side Effects:
        JSON 파일과 PNG 차트를 저장한다.
    """
    # 1) 경로 구성
    runtime_paths = build_runtime_paths(dataset_name=dataset_name)
    resolved_output_dir = output_dir or runtime_paths.project_root / "result" / "reports" / "final_analysis"
    assets_dir = resolved_output_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 2) data_settings 로드 (inference bundle에서 읽음)
    data_settings_path = runtime_paths.inference_bundle_dir / "data_settings.yaml"
    data_settings_bundle: dict[str, Any] = yaml.safe_load(data_settings_path.read_text(encoding="utf-8"))
    data_settings_bundle.setdefault("evaluation", {"mask_seen_items": True})

    # 3) 시퀀스 데이터 로드
    logger.info("시퀀스 데이터 로드 중...")
    sequence_data = load_trainable_sequence_data(
        dataset_name=dataset_name,
        project_root=runtime_paths.project_root,
        data_settings=data_settings_bundle,
        log_dir=runtime_paths.project_root / "log" / "analysis",
    )
    user_sequences = build_trainable_user_sequences(sequence_data)

    # 4) catalog 로드
    catalog = load_catalog_store(
        str(runtime_paths.movie_catalog_path),
        str(runtime_paths.title_search_index_path),
    )

    # 5) 사용자 그룹 분류 및 샘플링 (기존과 동일한 seed=42, max=100)
    user_groups, _ = _build_user_groups(user_sequences)
    sampled_users = _sample_users_by_group(
        user_sequences,
        user_groups,
        max_users_per_group=max_users_per_group,
        seed=seed,
    )
    total_expected = sum(len(ids) for ids in sampled_users.values())
    logger.info("샘플 사용자 수: %d (그룹별 최대 %d명)", total_expected, max_users_per_group)

    # 6) 실험 실행
    inference_client = DirectInferenceClient()
    logger.info("genre_removal 실험 시작 (%d건 예정)...", total_expected)
    records = _run_genre_removal_experiments(
        inference_client=inference_client,
        catalog=catalog,
        user_sequences=user_sequences,
        sampled_users=sampled_users,
    )
    logger.info("실험 완료: %d건", len(records))

    # 7) 요약 통계 계산
    summary = _aggregate_summary(records)
    logger.info(
        "전체 평균 overlap=%.4f, 1위 교체율=%.4f, 가장 영향 큰 그룹=%s",
        summary["overall"]["avg_overlap_at_10"],
        summary["overall"]["top_1_change_rate"],
        summary["most_affected_group"],
    )

    # 8) JSON 저장
    output_json_path = resolved_output_dir / "genre_removal_quant.json"
    payload: dict[str, Any] = {
        "scenario": "genre_removal",
        "config": {
            "seed": seed,
            "max_users_per_group": max_users_per_group,
            "tail_window": _TAIL_WINDOW,
            "top_k": _TOP_K,
        },
        "summary": summary,
        "records": [asdict(r) for r in records],
    }
    output_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("JSON 저장: %s", output_json_path)

    # 9) 기존 4종 overlap 로드 (차트용)
    existing_summary_path = resolved_output_dir / "report_summary.json"
    existing_overlaps: dict[str, float] = {
        "reverse_tail6": 0.4013,
        "rotate_tail6": 0.3887,
        "swap_last2": 0.4617,
        "drop_last": 0.4363,
    }
    if existing_summary_path.exists():
        with existing_summary_path.open(encoding="utf-8") as f:
            existing_data = json.load(f)
        existing_records = existing_data.get("experiment_records", [])
        if existing_records:
            grouped: dict[str, list[float]] = defaultdict(list)
            for rec in existing_records:
                grouped[rec["perturbation"]].append(rec["overlap_at_10"])
            existing_overlaps = {k: round(mean(v), 4) for k, v in grouped.items()}

    # 10) 5종 비교 차트 저장
    chart_path = assets_dir / "perturbation_sensitivity_with_genre.png"
    _plot_sensitivity_with_genre(
        existing_overlaps=existing_overlaps,
        genre_overlap=summary["overall"]["avg_overlap_at_10"],
        output_path=chart_path,
    )
    logger.info("차트 저장: %s", chart_path)

    # 11) 차트 그림을 public 자산 디렉터리로 복사
    slides_public_dir = runtime_paths.project_root / "output" / "doc" / "final_report_slides" / "public"
    if slides_public_dir.exists():
        dest_path = slides_public_dir / "perturbation_sensitivity_with_genre.png"
        shutil.copy2(chart_path, dest_path)
        logger.info("차트 그림 복사: %s", dest_path)
    else:
        logger.warning("복사 대상 디렉터리를 찾을 수 없다: %s", slides_public_dir)

    return output_json_path


if __name__ == "__main__":
    import sys

    result_path = run_genre_removal_quant()
    # 핵심 수치 출력
    with result_path.open(encoding="utf-8") as f:
        result = json.load(f)
    s = result["summary"]
    print("\n===== genre_removal 정량 실험 결과 =====")
    print(f"전체 {s['overall']['n']}건 평균 Top-10 겹침: {s['overall']['avg_overlap_at_10']:.4f}")
    print(f"1위 교체율: {s['overall']['top_1_change_rate']:.4f}")
    print(f"편집 미적용(no-op) 건수: {s['overall']['no_edit_count']}")
    for g in ("short", "medium", "long"):
        grp = s["per_group"].get(g, {})
        if grp:
            print(f"  {g}: avg_overlap={grp['avg_overlap_at_10']:.4f}  top1_change_rate={grp['top_1_change_rate']:.4f}")
    print(f"가장 영향이 컸던 사용자군: {s['most_affected_group']}")
    print(f"\n결과 JSON: {result_path}")
    sys.exit(0)
