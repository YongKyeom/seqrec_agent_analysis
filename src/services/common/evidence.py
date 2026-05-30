"""추천 변화 근거(evidence)를 만드는 모듈.

original/edited attention heatmap 비교 이미지를 렌더링하고, before/after
score·rank 변화 표를 계산해 설명 계층이 쓸 근거로 제공한다.
"""

from __future__ import annotations

import base64
import io
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import PowerNorm
from matplotlib.patches import Rectangle

from src.services.common.contracts import AttentionHeatmap, GatewayCompareResponse, InferenceCompareResponse


def _configure_korean_font() -> None:
    """한글 라벨이 깨지지 않도록 matplotlib 폰트를 한국어 가능 폰트로 설정한다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        matplotlib 전역 rcParams를 수정한다.
    """
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font_name in (
        "Apple SD Gothic Neo",
        "AppleGothic",
        "Nanum Gothic",
        "Noto Sans CJK KR",
        "Noto Sans Gothic",
        "Arial Unicode MS",
    ):
        if font_name in available_fonts:
            plt.rcParams["font.family"] = font_name
            break
    plt.rcParams["axes.unicode_minus"] = False


@dataclass(frozen=True)
class AttentionVisualization:
    """attention 비교 시각화 산출물.

    Args:
        original_labels: 원본 attention 축 라벨.
        edited_labels: 수정 후 attention 축 라벨.
        original_focus: 원본 최종 단계 top attention focus 문자열 목록.
        edited_focus: 수정 후 최종 단계 top attention focus 문자열 목록.
        focus_shift_summary: focus 이동에 대한 짧은 해석 문장.
        image_bytes: PNG 이미지 바이트.
        mime_type: 이미지 MIME 타입.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    original_labels: list[str]
    edited_labels: list[str]
    original_focus: list[str]
    edited_focus: list[str]
    focus_shift_summary: str
    image_bytes: bytes
    mime_type: str = "image/png"

    def to_data_url(self) -> str:
        """PNG 바이트를 data URL 문자열로 변환한다.

        Args:
            없음.

        Returns:
            str: `data:image/png;base64,...` 형식 문자열.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        encoded = base64.b64encode(self.image_bytes).decode("utf-8")
        return f"data:{self.mime_type};base64,{encoded}"

    def save(self, output_path: Path) -> None:
        """시각화 이미지를 파일로 저장한다.

        Args:
            output_path: 저장할 PNG 경로.

        Returns:
            None.

        Raises:
            OSError: 파일 쓰기에 실패하면 발생할 수 있다.

        Side Effects:
            부모 디렉터리를 만들고 이미지를 저장한다.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(self.image_bytes)


@dataclass(frozen=True)
class ScoreDeltaRecord:
    """추천 score/rank 변화 단일 행.

    Args:
        internal_item_id: 내부 item id.
        title: 대표 제목.
        before_rank: 수정 전 순위.
        after_rank: 수정 후 순위.
        before_score: 수정 전 점수.
        after_score: 수정 후 점수.
        score_delta: `after_score - before_score`.
        movement: 순위 변화 유형.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    internal_item_id: int
    title: str
    before_rank: int | None
    after_rank: int | None
    before_score: float | None
    after_score: float | None
    score_delta: float | None
    movement: str


def _short_title(title: str, *, max_length: int = 18) -> str:
    """축 라벨 표시용 짧은 제목을 만든다.

    Args:
        title: 원본 제목.
        max_length: 최대 길이.

    Returns:
        str: 잘린 제목.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    if len(title) <= max_length:
        return title
    return f"{title[: max_length - 1]}…"


def _extract_attention_focus(labels: list[str], weights: list[list[float]], *, top_n: int = 3) -> list[str]:
    """마지막 query row 기준 attention focus를 추린다.

    Args:
        labels: attention 축 라벨 목록.
        weights: attention weight 행렬.
        top_n: 반환할 상위 개수.

    Returns:
        list[str]: `제목 (가중치)` 형식 focus 목록.

    Raises:
        ValueError: attention 행렬이 비어 있으면 발생한다.

    Side Effects:
        없음.
    """
    if not weights or not weights[-1]:
        raise ValueError("attention weights가 비어 있습니다.")

    final_row = np.asarray(weights[-1], dtype=float)
    sorted_indices = np.argsort(final_row)[::-1][:top_n]
    return [f"{labels[index]} ({final_row[index]:.3f})" for index in sorted_indices]


def _build_focus_shift_summary(original_focus: list[str], edited_focus: list[str]) -> str:
    """원본과 수정 후 attention focus 이동을 해석한다.

    Args:
        original_focus: 원본 최종 단계 focus 목록.
        edited_focus: 수정 후 최종 단계 focus 목록.

    Returns:
        str: attention 이동 해석 문장.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    original_titles = [entry.split(" (", maxsplit=1)[0] for entry in original_focus]
    edited_titles = [entry.split(" (", maxsplit=1)[0] for entry in edited_focus]
    shared_titles = [title for title in original_titles if title in edited_titles]

    if shared_titles:
        return (
            f"attention 중심은 일부 유지됐지만 최종 focus는 {original_titles[0]} 쪽에서 "
            f"{edited_titles[0]} 쪽으로 이동했다. 공통 focus는 {', '.join(shared_titles)}였다."
        )

    return (
        f"attention 중심이 {original_titles[0]} 계열 문맥에서 "
        f"{edited_titles[0]} 계열 문맥으로 거의 완전히 재배치됐다."
    )


def _resolve_labels(
    attention: AttentionHeatmap,
    *,
    title_resolver: Callable[[int], str],
) -> list[str]:
    """attention heatmap의 item id를 제목 라벨로 변환한다.

    Args:
        attention: attention heatmap 모델.
        title_resolver: item id를 제목으로 바꾸는 함수.

    Returns:
        list[str]: 라벨 목록.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return [title_resolver(item_id) for item_id in attention.item_ids]


def _render_attention_compare_png(
    *,
    original_attention: AttentionHeatmap,
    edited_attention: AttentionHeatmap,
    original_labels: list[str],
    edited_labels: list[str],
) -> bytes:
    """원본/수정 후 attention heatmap 비교 PNG를 메모리에 렌더링한다.

    Args:
        original_attention: 원본 attention heatmap.
        edited_attention: 수정 후 attention heatmap.
        original_labels: 원본 attention 라벨.
        edited_labels: 수정 후 attention 라벨.

    Returns:
        bytes: PNG 이미지 바이트.

    Raises:
        없음.

    Side Effects:
        matplotlib figure를 생성하고 닫는다.
    """
    plt.style.use("seaborn-v0_8-white")
    _configure_korean_font()
    figure = plt.figure(figsize=(16, 9), constrained_layout=True)
    grid = figure.add_gridspec(2, 2, height_ratios=[3.2, 1.4])
    axes = np.array(
        [
            [figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1])],
            [figure.add_subplot(grid[1, 0]), figure.add_subplot(grid[1, 1])],
        ]
    )
    heatmap_values = [
        np.asarray(original_attention.weights, dtype=float),
        np.asarray(edited_attention.weights, dtype=float),
    ]
    label_groups = [original_labels, edited_labels]
    panel_titles = ["원본 시퀀스 Attention", "편집 시퀀스 Attention"]
    image_artist = None
    focus_indices_groups = [
        np.argsort(np.asarray(original_attention.weights[-1], dtype=float))[::-1][:3].tolist(),
        np.argsort(np.asarray(edited_attention.weights[-1], dtype=float))[::-1][:3].tolist(),
    ]

    for axis, bar_axis, matrix, labels, panel_title, focus_indices in zip(
        axes[0],
        axes[1],
        heatmap_values,
        label_groups,
        panel_titles,
        focus_indices_groups,
        strict=True,
    ):
        vmax = max(float(np.percentile(matrix, 95)), 1e-6)
        image_artist = axis.imshow(
            matrix,
            cmap="YlOrRd",
            norm=PowerNorm(gamma=0.55, vmin=0.0, vmax=vmax),
            interpolation="nearest",
            aspect="auto",
        )
        compact_labels = [_short_title(label) for label in labels]
        tick_step = max(1, len(compact_labels) // 8)
        tick_positions = list(range(0, len(compact_labels), tick_step))
        if tick_positions[-1] != len(compact_labels) - 1:
            tick_positions.append(len(compact_labels) - 1)
        tick_labels = [compact_labels[index] for index in tick_positions]
        axis.set_xticks(tick_positions, tick_labels, rotation=45, ha="right", fontsize=11)
        axis.set_yticks(tick_positions, tick_labels, fontsize=11)
        axis.set_title(panel_title, fontsize=18, fontweight="bold")
        axis.set_xlabel("Key 위치", fontsize=16)
        axis.set_ylabel("Query 위치", fontsize=16)
        axis.axhline(len(labels) - 1, color="#222222", linewidth=1.1, alpha=0.55)

        # 마지막 query row에서 중요한 상위 3개 focus cell을 직접 강조해 가독성을 높인다.
        for color, focus_index in zip(["#F6C90E", "#FF6F61", "#9AE66E"], focus_indices, strict=False):
            axis.axvline(focus_index, color=color, linewidth=1.1, linestyle="--", alpha=0.95)
            axis.add_patch(
                Rectangle(
                    (focus_index - 0.5, len(labels) - 1.5),
                    1.0,
                    1.0,
                    fill=False,
                    edgecolor=color,
                    linewidth=2.0,
                )
            )

        final_row = matrix[-1]
        top_indices = np.argsort(final_row)[::-1][:5]
        top_scores = final_row[top_indices]
        top_titles = [_short_title(labels[index], max_length=26) for index in top_indices]
        bar_colors = ["#D55E00", "#E69F00", "#F0E442", "#56B4E9", "#0072B2"][: len(top_indices)]

        bar_axis.barh(range(len(top_indices)), top_scores[::-1], color=bar_colors[::-1], edgecolor="white")
        bar_axis.set_yticks(range(len(top_indices)), top_titles[::-1], fontsize=12)
        bar_axis.set_xlabel("Attention 가중치", fontsize=14)
        bar_axis.set_title("마지막 단계 상위 집중도", fontsize=16, fontweight="bold")
        bar_axis.tick_params(axis="x", labelsize=11)
        bar_axis.grid(axis="x", linestyle="--", alpha=0.25)
        for bar_index, score in enumerate(top_scores[::-1]):
            bar_axis.text(
                float(score) + max(vmax * 0.02, 0.005),
                bar_index,
                f"{score:.3f}",
                va="center",
                fontsize=11,
                color="#222222",
            )

    if image_artist is not None:
        color_bar = figure.colorbar(image_artist, ax=axes[0], fraction=0.046, pad=0.04)
        color_bar.set_label("Attention 가중치", fontsize=14)
        color_bar.ax.tick_params(labelsize=11)

    figure.suptitle(
        "마지막 추천 단계의 Attention 이동",
        fontsize=22,
        fontweight="bold",
    )
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=220, facecolor="white")
    plt.close(figure)
    buffer.seek(0)
    return buffer.read()


def build_attention_visualization(
    compare_payload: InferenceCompareResponse | GatewayCompareResponse,
    *,
    title_resolver: Callable[[int], str],
) -> AttentionVisualization:
    """compare payload에서 attention 비교 시각화를 구성한다.

    Args:
        compare_payload: compare 응답 모델.
        title_resolver: item id를 제목으로 바꾸는 함수.

    Returns:
        AttentionVisualization: 이미지, focus, 해석을 담은 시각화 산출물.

    Raises:
        KeyError: 원본/수정 후 attention이 모두 없으면 발생한다.
        ValueError: attention 행렬이 비어 있으면 발생한다.

    Side Effects:
        matplotlib 렌더링을 수행한다.
    """
    attention_by_source = {attention.source: attention for attention in compare_payload.attentions}
    original_attention = attention_by_source["original"]
    edited_attention = attention_by_source["edited"]

    original_labels = _resolve_labels(original_attention, title_resolver=title_resolver)
    edited_labels = _resolve_labels(edited_attention, title_resolver=title_resolver)
    original_focus = _extract_attention_focus(original_labels, original_attention.weights)
    edited_focus = _extract_attention_focus(edited_labels, edited_attention.weights)
    focus_shift_summary = _build_focus_shift_summary(original_focus, edited_focus)
    image_bytes = _render_attention_compare_png(
        original_attention=original_attention,
        edited_attention=edited_attention,
        original_labels=original_labels,
        edited_labels=edited_labels,
    )
    return AttentionVisualization(
        original_labels=original_labels,
        edited_labels=edited_labels,
        original_focus=original_focus,
        edited_focus=edited_focus,
        focus_shift_summary=focus_shift_summary,
        image_bytes=image_bytes,
    )


def build_score_delta_records(
    compare_payload: InferenceCompareResponse | GatewayCompareResponse,
    *,
    title_resolver: Callable[[int], str],
    limit: int = 10,
) -> list[ScoreDeltaRecord]:
    """before/after 추천의 score/rank 변화 표를 만든다.

    Args:
        compare_payload: compare 응답 모델.
        title_resolver: item id를 제목으로 바꾸는 함수.
        limit: 최대 반환 개수.

    Returns:
        list[ScoreDeltaRecord]: score 변화가 큰 순서의 요약 행 목록.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    before_scores = {
        item.internal_item_id: item.score
        for item in compare_payload.before_recommendations
    }
    after_scores = {
        item.internal_item_id: item.score
        for item in compare_payload.after_recommendations
    }
    before_ranks = {
        item.internal_item_id: item.rank
        for item in compare_payload.before_recommendations
    }
    after_ranks = {
        item.internal_item_id: item.rank
        for item in compare_payload.after_recommendations
    }
    movement_by_item = {
        item.internal_item_id: item.movement
        for item in compare_payload.rank_changes
    }

    candidate_item_ids = list(dict.fromkeys([*before_scores.keys(), *after_scores.keys()]))
    records: list[ScoreDeltaRecord] = []
    for item_id in candidate_item_ids:
        before_score = before_scores.get(item_id)
        after_score = after_scores.get(item_id)
        score_delta = None
        if before_score is not None and after_score is not None:
            score_delta = round(float(after_score - before_score), 6)

        records.append(
            ScoreDeltaRecord(
                internal_item_id=item_id,
                title=title_resolver(item_id),
                before_rank=before_ranks.get(item_id),
                after_rank=after_ranks.get(item_id),
                before_score=before_score,
                after_score=after_score,
                score_delta=score_delta,
                movement=movement_by_item.get(item_id, "same"),
            )
        )

    sorted_records = sorted(
        records,
        key=lambda record: (
            -(abs(record.score_delta) if record.score_delta is not None else 0.0),
            record.after_rank or 10**6,
            record.before_rank or 10**6,
            record.internal_item_id,
        ),
    )
    return sorted_records[:limit]
