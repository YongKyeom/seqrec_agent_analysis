"""데모 화면 공통 테마와 레이아웃 컴포넌트.

전역 CSS 테마를 주입하고, hero 블록·지표 카드·설명 카드·캡션·안내 노트처럼
여러 페이지가 함께 쓰는 표시용 블록을 그린다.
"""

from __future__ import annotations

import html

import streamlit as st


def apply_demo_theme() -> None:
    """데모 전용 Streamlit CSS 테마를 주입한다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        Streamlit 전역 CSS를 삽입한다.
    """
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

        .stApp, [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at top left, rgba(232, 193, 112, 0.24), transparent 36%),
                linear-gradient(180deg, #f8f2e7 0%, #f3ead9 54%, #efe5d4 100%);
            color: #193127;
            font-family: "IBM Plex Sans KR", "Apple SD Gothic Neo", sans-serif;
        }

        .stApp [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(17, 44, 37, 0.98) 0%, rgba(32, 62, 50, 0.96) 100%);
            color: #f8f2e7;
        }

        .stApp [data-testid="stSidebar"] * {
            color: #f8f2e7;
        }

        .block-container {
            max-width: 1420px;
            padding-top: 1.9rem;
            padding-bottom: 3.2rem;
        }

        .seqrec-hero {
            padding: 1.8rem 2rem;
            border-radius: 26px;
            background:
                linear-gradient(135deg, rgba(18, 49, 40, 0.98), rgba(54, 80, 61, 0.94) 45%, rgba(133, 79, 41, 0.94) 100%);
            color: #f8f2e7;
            box-shadow: 0 26px 50px rgba(25, 49, 39, 0.16);
            border: 1px solid rgba(248, 242, 231, 0.16);
            margin-bottom: 1.1rem;
        }

        .seqrec-eyebrow {
            font-family: "IBM Plex Mono", monospace;
            letter-spacing: 0.18em;
            font-size: 0.76rem;
            text-transform: uppercase;
            opacity: 0.8;
            margin-bottom: 0.85rem;
        }

        .seqrec-title {
            font-size: 2.2rem;
            line-height: 1.08;
            font-weight: 700;
            margin-bottom: 0.7rem;
        }

        .seqrec-description {
            max-width: 920px;
            font-size: 1.02rem;
            line-height: 1.7;
            opacity: 0.92;
        }

        .seqrec-badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 1rem;
        }

        .seqrec-badge {
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: 0.35rem 0.8rem;
            background: rgba(248, 242, 231, 0.12);
            border: 1px solid rgba(248, 242, 231, 0.18);
            font-size: 0.84rem;
        }

        .seqrec-metric-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 0.8rem;
            margin: 1rem 0 1.35rem;
        }

        .seqrec-metric-card {
            padding: 1rem 1rem 0.95rem;
            border-radius: 20px;
            background: rgba(255, 250, 243, 0.88);
            border: 1px solid rgba(91, 111, 94, 0.16);
            box-shadow: 0 16px 30px rgba(32, 50, 41, 0.06);
        }

        .seqrec-metric-label {
            font-family: "IBM Plex Mono", monospace;
            font-size: 0.72rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #5a6a60;
            margin-bottom: 0.38rem;
        }

        .seqrec-metric-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #153126;
            margin-bottom: 0.18rem;
        }

        .seqrec-metric-help {
            font-size: 0.88rem;
            color: #5b675f;
            line-height: 1.5;
        }

        .seqrec-section-caption {
            font-family: "IBM Plex Mono", monospace;
            letter-spacing: 0.12em;
            font-size: 0.72rem;
            text-transform: uppercase;
            color: #7b624e;
            margin-top: 0.1rem;
            margin-bottom: 0.75rem;
        }

        .seqrec-inline-note {
            padding: 0.9rem 1rem;
            border-left: 4px solid #b36b38;
            background: rgba(255, 250, 243, 0.9);
            border-radius: 0 16px 16px 0;
            color: #31443a;
            margin: 0.6rem 0 1rem;
        }

        .seqrec-feature-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 0.9rem;
            margin: 0.7rem 0 1.35rem;
        }

        .seqrec-feature-card {
            padding: 1.05rem 1.1rem;
            border-radius: 22px;
            background: rgba(255, 250, 243, 0.93);
            border: 1px solid rgba(92, 109, 97, 0.15);
            box-shadow: 0 16px 28px rgba(25, 49, 39, 0.06);
        }

        .seqrec-feature-kicker {
            font-family: "IBM Plex Mono", monospace;
            letter-spacing: 0.12em;
            font-size: 0.7rem;
            text-transform: uppercase;
            color: #776252;
            margin-bottom: 0.45rem;
        }

        .seqrec-feature-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #173126;
            margin-bottom: 0.35rem;
        }

        .seqrec-feature-body {
            font-size: 0.92rem;
            line-height: 1.6;
            color: #415148;
        }

        .seqrec-feature-footer {
            margin-top: 0.55rem;
            font-size: 0.85rem;
            color: #81552f;
            line-height: 1.5;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_hero(
    *,
    title: str,
    description: str,
    eyebrow: str,
    badges: list[str] | None = None,
) -> None:
    """페이지 상단 hero 블록을 렌더링한다.

    Args:
        title: 메인 제목.
        description: 설명 문장.
        eyebrow: 상단 카테고리 라벨.
        badges: 보조 상태 배지 문자열 목록.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        HTML 기반 hero 블록을 출력한다.
    """
    badge_html = ""
    if badges:
        badge_html = "<div class='seqrec-badge-row'>" + "".join(
            f"<span class='seqrec-badge'>{html.escape(badge)}</span>" for badge in badges
        ) + "</div>"

    st.markdown(
        (
            "<section class='seqrec-hero'>"
            f"<div class='seqrec-eyebrow'>{html.escape(eyebrow)}</div>"
            f"<div class='seqrec-title'>{html.escape(title)}</div>"
            f"<div class='seqrec-description'>{html.escape(description)}</div>"
            f"{badge_html}"
            "</section>"
        ),
        unsafe_allow_html=True,
    )


def render_metric_cards(cards: list[dict[str, str]]) -> None:
    """짧은 핵심 지표 카드를 그린다.

    Args:
        cards: `label`, `value`, `help` 키를 갖는 카드 목록.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        HTML 기반 카드 그리드를 출력한다.
    """
    card_html = []
    for card in cards:
        card_html.append(
            "<div class='seqrec-metric-card'>"
            f"<div class='seqrec-metric-label'>{html.escape(card['label'])}</div>"
            f"<div class='seqrec-metric-value'>{html.escape(card['value'])}</div>"
            f"<div class='seqrec-metric-help'>{html.escape(card['help'])}</div>"
            "</div>"
        )

    st.markdown(
        "<div class='seqrec-metric-grid'>" + "".join(card_html) + "</div>",
        unsafe_allow_html=True,
    )


def render_feature_cards(cards: list[dict[str, str]]) -> None:
    """설명 중심 카드 그리드를 렌더링한다.

    Args:
        cards: `kicker`, `title`, `body`, `footer` 키를 갖는 카드 목록.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        HTML 기반 설명 카드 그리드를 출력한다.
    """
    card_html: list[str] = []
    for card in cards:
        kicker = html.escape(card.get("kicker", ""))
        title = html.escape(card.get("title", ""))
        body = html.escape(card.get("body", ""))
        footer = html.escape(card.get("footer", ""))
        footer_html = f"<div class='seqrec-feature-footer'>{footer}</div>" if footer else ""
        card_html.append(
            "<div class='seqrec-feature-card'>"
            f"<div class='seqrec-feature-kicker'>{kicker}</div>"
            f"<div class='seqrec-feature-title'>{title}</div>"
            f"<div class='seqrec-feature-body'>{body}</div>"
            f"{footer_html}"
            "</div>"
        )

    st.markdown(
        "<div class='seqrec-feature-grid'>" + "".join(card_html) + "</div>",
        unsafe_allow_html=True,
    )


def render_section_caption(caption: str) -> None:
    """섹션 상단의 작은 설명 캡션을 출력한다.

    Args:
        caption: 표시할 캡션 문자열.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        HTML 기반 캡션을 출력한다.
    """
    st.markdown(
        f"<div class='seqrec-section-caption'>{html.escape(caption)}</div>",
        unsafe_allow_html=True,
    )


def render_inline_note(note: str) -> None:
    """짧은 보조 설명 노트를 출력한다.

    Args:
        note: 표시할 노트 문장.

    Returns:
        None.

    Raises:
        없음.

    Side Effects:
        HTML 기반 안내 박스를 출력한다.
    """
    st.markdown(
        f"<div class='seqrec-inline-note'>{html.escape(note)}</div>",
        unsafe_allow_html=True,
    )
