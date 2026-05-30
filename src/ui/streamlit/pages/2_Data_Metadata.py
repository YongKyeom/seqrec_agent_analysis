"""Data & Metadata 페이지.

MovieLens 100K 데이터와 metadata 계층의 원천·가공 경로·coverage 현황을 정리하고,
Gateway title-search로 검색 입력 품질을 점검하는 화면이다. coverage 리포트는
runtime 경로에서 읽어 채워진 비율과 fallback 사례를 함께 보여준다.
"""

from __future__ import annotations

import json
import os

import streamlit as st

from src.services.common import RuntimePaths, build_runtime_paths
from src.ui.streamlit.client import GatewayClientError, get_gateway_client
from src.ui.streamlit.components import (
    apply_demo_theme,
    render_feature_cards,
    render_inline_note,
    render_metric_cards,
    render_page_hero,
    render_section_caption,
    render_title_search_cards,
)


def _load_metadata_coverage() -> dict[str, object]:
    """로컬 metadata coverage 리포트를 읽는다.

    Args:
        없음.

    Returns:
        dict[str, object]: coverage payload. 파일이 없으면 빈 사전을 반환한다.

    Raises:
        없음.

    Side Effects:
        coverage JSON 파일을 읽을 수 있다.
    """
    dataset_name = os.getenv("SEQREC_DATASET", "ml-100k")
    coverage_path = build_runtime_paths(dataset_name=dataset_name).metadata_coverage_path
    if not coverage_path.exists():
        return {}
    return json.loads(coverage_path.read_text(encoding="utf-8"))


def _runtime_paths() -> RuntimePaths:
    """현재 데이터셋 기준 runtime 경로 묶음을 반환한다.

    Args:
        없음.

    Returns:
        RuntimePaths: 메타데이터 관련 경로 묶음.

    Raises:
        없음.

    Side Effects:
        환경 변수를 읽는다.
    """
    dataset_name = os.getenv("SEQREC_DATASET", "ml-100k")
    return build_runtime_paths(dataset_name=dataset_name)


def main() -> None:
    """Data & Metadata 페이지를 렌더링한다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Gateway title-search 호출을 수행할 수 있다.
    """
    st.set_page_config(page_title="Data & Metadata", layout="wide")
    apply_demo_theme()

    render_page_hero(
        title="Data & Metadata",
        eyebrow="Catalog Layer",
        description="SASRec 입력은 interaction sequence로 유지하고, title-search와 설명용 metadata는 별도 계층으로 분리해 관리한다.",
        badges=["MovieLens Base", "TMDb Optional", "Fallback Safe"],
    )

    runtime_paths = _runtime_paths()
    coverage_payload = _load_metadata_coverage()
    catalog_relpath = runtime_paths.movie_catalog_path.relative_to(runtime_paths.project_root)
    title_index_relpath = runtime_paths.title_search_index_path.relative_to(runtime_paths.project_root)
    coverage_relpath = runtime_paths.metadata_coverage_path.relative_to(runtime_paths.project_root)
    summary = coverage_payload.get("summary", {}) if coverage_payload else {}
    status_counts = coverage_payload.get("tmdb_status_counts", {}) if coverage_payload else {}
    fallback_examples = coverage_payload.get("fallback_examples", []) if coverage_payload else []

    render_metric_cards(
        [
            {
                "label": "ratings",
                "value": "100,000",
                "help": "MovieLens 100K raw interaction 수",
            },
            {
                "label": "users / items",
                "value": "943 / 1,682",
                "help": "MovieLens 100K 기본 사용자와 영화 수",
            },
            {
                "label": "기본 메타",
                "value": "u.item",
                "help": "MovieLens 기본 메타가 canonical catalog의 기준이 된다",
            },
            {
                "label": "검색 인덱스",
                "value": "title_search_index",
                "help": "custom compare에서 제목 검색과 시퀀스 입력을 돕는다",
            },
            {
                "label": "TMDb 캐시",
                "value": "TMDb Raw Cache",
                "help": "외부 provider 호출을 재사용하고 실패 시 fallback 근거를 남긴다",
            },
            {
                "label": "Fallback",
                "value": "MovieLens Safe",
                "help": "키 누락, 매칭 실패, 요청 오류가 있어도 파이프라인이 멈추지 않는다",
            },
        ]
    )

    st.markdown("## 데이터 개요")
    st.markdown(
        """
        | 항목 | 설명 |
        | --- | --- |
        | MovieLens 100K | GroupLens가 공개한 영화 평점 데이터셋이다. 이 프로젝트에서는 `u.data`와 `u.item`을 사용한다. |
        | interaction | 학습 입력은 `(user, movie, rating, timestamp)` 순서의 시청/평가 이력이다. |
        | metadata | 제목, 연도, 장르는 `u.item`이 기본값이고, 포스터와 overview는 TMDb를 선택적으로 결합한다. |
        | 모델 입력 | SASRec은 movie id sequence만 사용한다. metadata는 검색, 카드, Agent 설명 계층에서만 사용한다. |
        """
    )

    st.markdown("## 원천과 가공 경로")
    st.markdown(
        f"""
        | 구분 | 실제 원천 | 저장 위치 | 현재 역할 |
        | --- | --- | --- | --- |
        | Raw zip | MovieLens 100K zip | `data/raw/ml-100k/` | `u.data`, `u.item` 보관 |
        | Canonical catalog | `u.item` + internal id map | `{catalog_relpath}` | 영화 기준표 |
        | Title index | catalog 기반 정규화 검색 인덱스 | `{title_index_relpath}` | title search 입력 |
        | Coverage report | metadata pipeline 요약 | `{coverage_relpath}` | enrichment/fallback 상태 점검 |
        | TMDb cache | 외부 API raw 응답 | `data/cache/metadata/tmdb/` | poster, overview 재사용 |
        """
    )

    render_feature_cards(
        [
            {
                "kicker": "모델 입력",
                "title": "학습과 추론은 interaction sequence만 사용한다",
                "body": "SASRec 자체는 영화 id 시퀀스로만 추천을 계산한다. metadata는 모델 입력으로 넣지 않는다.",
                "footer": "추천 성능과 설명 계층의 책임을 분리하기 위한 설계다.",
            },
            {
                "kicker": "설명 자산",
                "title": "metadata는 검색·카드·Agent 설명에 쓰인다",
                "body": "제목, 장르, 포스터, 개요를 붙여 추천 결과를 사람이 읽을 수 있는 형태로 바꾼다.",
                "footer": "Demo 화면에서 보이는 영화 카드가 이 계층을 사용한다.",
            },
            {
                "kicker": "Fallback",
                "title": "TMDb가 없어도 MovieLens 기본 메타는 유지된다",
                "body": "외부 API 키가 없거나 매칭이 실패해도 title search와 설명 파이프라인이 끊기지 않는다.",
                "footer": "화면 표시에 같은 fallback 규칙을 사용한다.",
            },
        ]
    )

    if summary:
        render_section_caption("현재 metadata coverage")
        render_metric_cards(
            [
                {
                    "label": "전체 item",
                    "value": str(int(summary.get("total_items", 0))),
                    "help": "catalog에 포함된 전체 item 수",
                },
                {
                    "label": "TMDb 결합",
                    "value": str(int(summary.get("tmdb_enriched_items", 0))),
                    "help": "TMDb enrichment가 붙은 item 수",
                },
                {
                    "label": "포스터 비율",
                    "value": f"{float(summary.get('poster_coverage', 0.0)):.1%}",
                    "help": "poster_url이 채워진 비율",
                },
                {
                    "label": "개요 비율",
                    "value": f"{float(summary.get('overview_coverage', 0.0)):.1%}",
                    "help": "overview가 채워진 비율",
                },
            ]
        )

    if status_counts:
        st.markdown("## Provider 상태")
        st.dataframe(
            [{"status": key, "count": value} for key, value in status_counts.items()],
            width="stretch",
            hide_index=True,
        )

    st.markdown("## Metadata가 실제로 쓰이는 지점")
    st.markdown(
        """
        | 지점 | metadata 사용 방식 | 화면에서 보이는 형태 |
        | --- | --- | --- |
        | Title Search | canonical title, year, genres, poster, overview | 검색 결과 카드 |
        | Compare Dashboard | recommendation metadata join | 추천 포스터 카드, 장르 변화 |
        | Agent | title, genres, overview, release year | 변화 요약, 아이템 설명 |
        | Preset Library | case 설명과 대표 영화 카드 | preset 사례 해설 |
        """
    )

    st.markdown("## 어떤 정보가 어디서 왔는가")
    st.dataframe(
        [
            {
                "field": "canonical_title / release_year / genres",
                "source": "MovieLens `u.item`",
                "fallback": "항상 유지",
                "used_by": "search, recommendation cards, Agent",
            },
            {
                "field": "poster_url",
                "source": "TMDb optional provider",
                "fallback": "없으면 포스터 placeholder",
                "used_by": "search cards, recommendation gallery, report images",
            },
            {
                "field": "overview",
                "source": "TMDb optional provider",
                "fallback": "없으면 개요 없음 표시",
                "used_by": "search, item explanation, report examples",
            },
            {
                "field": "tmdb_status",
                "source": "metadata pipeline coverage",
                "fallback": "MovieLens base로 계속 서비스",
                "used_by": "coverage report, fallback 사례 점검",
            },
        ],
        width="stretch",
        hide_index=True,
    )

    st.markdown("## Title Search Demo")
    render_section_caption("Gateway title-search 결과를 바로 확인해 custom compare 입력 품질을 점검한다.")
    query = st.text_input("검색어", value="toy story")
    if st.button("검색 실행", type="primary"):
        client = get_gateway_client()
        try:
            response = client.search_titles(query, limit=10)
            if response.total == 0:
                st.warning("검색 결과가 없다. 다른 제목이나 연도 키워드로 다시 시도해 달라.")
            else:
                st.success(f"검색 결과 {response.total}건")
                for item in response.items:
                    render_title_search_cards([item])
        except GatewayClientError as error:
            st.error(str(error))

    render_inline_note(
        "TMDb 키가 없거나 응답이 실패해도 catalog와 title-search는 MovieLens 기본 메타만으로 계속 동작한다."
    )

    if fallback_examples:
        st.markdown("## Fallback 사례")
        render_section_caption("아래 예시는 외부 provider 결합이 실패했더라도 MovieLens 기본 메타로 계속 서비스 가능한 항목들이다.")
        st.dataframe(
            [
                {
                    "title": item["canonical_title"],
                    "movie_id": item["movielens_movie_id"],
                    "status": item["tmdb_status"],
                }
                for item in fallback_examples[:10]
            ],
            width="stretch",
            hide_index=True,
        )


if __name__ == "__main__":
    main()
