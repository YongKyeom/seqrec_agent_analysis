"""Architecture Overview 페이지.

SASRec, metadata, Gateway, Agent, UI가 학습부터 화면까지 어떻게 연결되는지
카드와 graphviz 도식으로 보여주는 화면이다. 하단에서 Gateway health를 조회해
현재 runtime 상태도 함께 표시한다.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.ui.streamlit.client import GatewayClientError, get_gateway_client
from src.ui.streamlit.components import (
    apply_demo_theme,
    render_feature_cards,
    render_inline_note,
    render_metric_cards,
    render_page_hero,
    render_section_caption,
)


def _project_root() -> Path:
    """프로젝트 루트를 반환한다.

    Args:
        없음.

    Returns:
        Path: 프로젝트 루트 경로.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return Path(__file__).resolve().parents[4]


def main() -> None:
    """Architecture Overview 페이지를 렌더링한다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Gateway health 호출을 수행할 수 있다.
    """
    st.set_page_config(page_title="Architecture Overview", layout="wide")
    apply_demo_theme()

    render_page_hero(
        title="Architecture Overview",
        eyebrow="System Boundaries",
        description="SASRec이 추천과 attention을 계산하고, metadata 계층이 영화 정보를 붙이며, Agent가 그 근거를 자연어로 정리하는 구조다.",
        badges=["Training / Serving Split", "Gateway-first", "create_agent + LangGraph"],
    )

    render_metric_cards(
        [
            {
                "label": "training",
                "value": "SASRec",
                "help": "MovieLens 100K 학습, 평가, checkpoint, inference bundle 생성",
            },
            {
                "label": "metadata",
                "value": "MovieLens + TMDb",
                "help": "catalog, title-search, optional enrichment, fallback 유지",
            },
            {
                "label": "runtime",
                "value": "Gateway / Inference / Agent",
                "help": "UI는 Gateway만 호출하고, 나머지 책임은 서비스 계층이 나눠 맡는다",
            },
            {
                "label": "agent",
                "value": "create_agent",
                "help": "middleware와 LangGraph router를 거쳐 구조화 응답을 만든다",
            },
        ]
    )

    st.markdown("## SASRec 구성")
    render_section_caption("이 프로젝트에서 실제로 사용하는 SASRec의 입력과 출력")
    architecture_image_path = _project_root() / "docs" / "assets" / "readme" / "sasrec_architecture.png"
    if architecture_image_path.exists():
        st.image(str(architecture_image_path), caption="SASRec architecture overview", width="stretch")
    render_feature_cards(
        [
            {
                "kicker": "Input",
                "title": "영화 id 시퀀스와 positional embedding",
                "body": (
                    "사용자 시퀀스를 좌측 패딩해 길이를 맞춘 뒤, "
                    "item embedding과 positional embedding을 더해 block으로 보낸다."
                ),
                "footer": "학습과 추론 모두 같은 padding 규칙을 사용한다.",
            },
            {
                "kicker": "Encoder",
                "title": "causal self-attention block",
                "body": "미래 토큰을 보지 않는 마스크를 걸고, 현재 추천 시점에서 어떤 과거 영화가 중요한지 attention weight로 계산한다.",
                "footer": "이 weight가 attention map의 원천이다.",
            },
            {
                "kicker": "Output",
                "title": "마지막 non-padding state로 다음 아이템 점수 계산",
                "body": "최종 hidden state와 모든 item embedding의 dot product로 추천 점수를 구한다. Top-K는 이 점수 순서로 정해진다.",
                "footer": "attention은 설명용 보조 근거이고, 추천 순위 자체는 score가 결정한다.",
            },
        ]
    )

    render_inline_note(
        "attention map을 함께 보는 이유는, 추천 결과가 바뀌었을 때 모델이 어떤 과거 영화에 더 주목했는지를 "
        "score 변화와 나란히 확인하기 위해서다."
    )

    st.markdown("## 시스템 구성도")
    render_section_caption("학습 산출물, metadata, runtime, UI가 연결되는 흐름")
    st.graphviz_chart(
        """
        digraph SeqRecSystem {
          rankdir=LR;
          node [shape=box, style="rounded,filled", fillcolor="#FBF5EB", color="#6E5B4B", fontname="Helvetica"];
          raw [label="MovieLens 100K Raw\\nu.data / u.item"];
          train [label="Training Pipeline\\ncanonical sequence + SASRec"];
          metadata [label="Metadata Pipeline\\nMovieLens base + TMDb optional"];
          bundle [label="Artifacts\\ncheckpoint / inference bundle"];
          catalog [label="Catalog Assets\\nmovie_catalog / title index"];
          inference [label="Inference Service\\nTop-K + attention"];
          gateway [label="Gateway Service\\njoin metadata + preset lookup"];
          agent [label="Agent Service\\nsummary / rerank / explain"];
          ui [label="Streamlit UI\\ncustom / preset / metadata pages"];

          raw -> train;
          raw -> metadata;
          train -> bundle;
          metadata -> catalog;
          bundle -> inference;
          catalog -> gateway;
          inference -> gateway;
          gateway -> agent;
          gateway -> ui;
          agent -> ui;
        }
        """,
        use_container_width=True,
    )

    st.markdown("## Agent 흐름")
    render_section_caption("Agent는 모델 결과를 다시 계산하지 않고, 이미 만든 compare evidence를 읽어 설명과 재정렬 제안을 만든다.")
    st.graphviz_chart(
        """
        digraph AgentFlow {
          rankdir=LR;
          node [shape=box, style="rounded,filled", fillcolor="#F8F1E3", color="#6E5B4B", fontname="Helvetica"];
          compare [label="compare payload\\nTop-K / score / attention / metadata"];
          router [label="Intent Router\\nsummarize / rerank / explain"];
          summary [label="Summary Agent\\n변화 설명"];
          rerank [label="Rerank Agent\\n후보 순서 편집"];
          explain [label="Explain Agent\\n선택 영화 설명"];
          ui [label="Streamlit UI"];

          compare -> router;
          router -> summary;
          router -> rerank;
          router -> explain;
          summary -> ui;
          rerank -> ui;
          explain -> ui;
        }
        """,
        use_container_width=True,
    )

    st.markdown(
        """
        | 단계 | 입력 | 출력 | 핵심 책임 |
        | --- | --- | --- | --- |
        | Training | canonical sequence | checkpoint, metrics, inference bundle | SASRec 학습과 평가 |
        | Metadata | `u.item`, TMDb optional provider | catalog, title index, coverage report | 영화 설명 자산 정리 |
        | Inference | 원본/수정 시퀀스 | before/after Top-K, attention | 추천 계산 전용 계층 |
        | Gateway | inference 결과 + catalog | UI용 compare payload | metadata 결합, preset 조회 |
        | Agent | compare payload | 변화 요약, rerank, item explanation | 설명 응답 생성 |
        | Streamlit UI | gateway 응답 | 카드, 표, heatmap, follow-up flow | 화면 구성 |
        """
    )

    st.markdown("## 무엇을 어디서 계산하는가")
    render_feature_cards(
        [
            {
                "kicker": "SASRec",
                "title": "추천 순위와 attention",
                "body": "원본/수정 시퀀스를 각각 넣어 before·after Top-K, rank change, attention heatmap을 계산한다.",
                "footer": "모델 계층의 핵심 산출물이다.",
            },
            {
                "kicker": "Metadata",
                "title": "영화 카드와 검색 입력",
                "body": "MovieLens 기본 메타와 TMDb optional 수집 결과를 합쳐 제목, 장르, 개요, 포스터를 붙인다.",
                "footer": "검색 결과와 추천 카드가 이 계층을 쓴다.",
            },
            {
                "kicker": "Gateway",
                "title": "UI용 compare payload 조립",
                "body": "모델 결과에 metadata를 결합하고, custom/preset 화면이 바로 쓸 수 있는 응답 형식으로 정리한다.",
                "footer": "UI는 Gateway만 호출한다.",
            },
            {
                "kicker": "Agent",
                "title": "추천 변화 설명",
                "body": "점수 변화, 순위 이동, metadata, attention 요약을 함께 읽어 변화 해석과 후속 답변을 만든다.",
                "footer": "모델 계산을 다시 하지 않고 설명만 담당한다.",
            },
        ]
    )

    st.markdown("## Runtime Status")
    client = get_gateway_client()
    try:
        health = client.health()
        st.success(f"Gateway status: {health.status} / {health.detail}")
    except GatewayClientError as error:
        st.error(str(error))


if __name__ == "__main__":
    main()
