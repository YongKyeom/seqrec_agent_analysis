"""metadata 패키지 공통 자료형과 제목 정규화 헬퍼.

MovieLens 원본 영화 레코드(`MovieLensMovie`)를 정의하고, 제목에서 연도 추출,
article 이동, 검색용 정규화·별칭 생성을 담당한다. catalog/index/providers가
공통으로 이 모듈의 정규화 규칙을 사용한다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime

# MovieLens 제목은 `Title, The` 형식이라 끝의 article을 분리해 앞으로 옮길 때 사용한다.
TRAILING_ARTICLE_PATTERN = re.compile(r"^(?P<body>.+),\s*(?P<article>The|A|An)$", re.IGNORECASE)
# 제목 끝 `(YYYY)` 표기에서 연도를 추출하거나 제거할 때 사용한다.
YEAR_PATTERN = re.compile(r"\((\d{4})\)\s*$")
# 정규화 단계에서 영숫자가 아닌 구간을 공백으로 치환할 때 사용한다.
NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class MovieLensMovie:
    """MovieLens 원본 영화 메타 레코드.

    Args:
        movielens_movie_id: MovieLens 원본 영화 ID.
        raw_title: 원본 제목 문자열.
        canonical_title: 연도 표기를 제거한 대표 제목.
        release_date: MovieLens release date.
        release_year: 추출된 연도.
        imdb_url: MovieLens가 제공한 IMDb URL.
        genres: 장르 목록.
        normalized_title: title-search 기준 대표 정규화 제목.
        title_aliases: 검색과 TMDb 매칭에 사용할 별칭 목록.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    movielens_movie_id: str
    raw_title: str
    canonical_title: str
    release_date: str | None
    release_year: int | None
    imdb_url: str | None
    genres: list[str]
    normalized_title: str
    title_aliases: list[str]


def utc_now_iso() -> str:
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


def extract_release_year(title: str, release_date: str | None = None) -> int | None:
    """제목 또는 release date에서 연도를 추출한다.

    Args:
        title: MovieLens 제목 문자열.
        release_date: MovieLens release date 문자열.

    Returns:
        int | None: 추출된 연도.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    # 제목 끝 `(YYYY)`를 우선 신뢰하고, 없을 때만 release date로 보조한다.
    title_match = YEAR_PATTERN.search(title)
    if title_match:
        return int(title_match.group(1))

    if release_date:
        date_match = re.search(r"(\d{4})$", release_date)
        if date_match:
            return int(date_match.group(1))
    return None


def strip_year_suffix(title: str) -> str:
    """제목 끝의 `(YYYY)` 표기를 제거한다.

    Args:
        title: 원본 제목 문자열.

    Returns:
        str: 연도 표기를 제거한 제목.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return YEAR_PATTERN.sub("", title).strip()


def move_trailing_article(title: str) -> str:
    """`Title, The` 형태를 `The Title`로 바꾼다.

    Args:
        title: 원본 제목 문자열.

    Returns:
        str: article 이동이 적용된 제목.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    match = TRAILING_ARTICLE_PATTERN.match(title.strip())
    if not match:
        return title.strip()
    return f"{match.group('article')} {match.group('body')}".strip()


def normalize_title(title: str) -> str:
    """title-search와 TMDb 매칭에 사용할 제목 정규화를 수행한다.

    Args:
        title: 정규화 대상 제목.

    Returns:
        str: 소문자, 특수문자 제거, 공백 정리된 제목.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    # `&`를 `and`로 펴서 `Tom & Jerry`와 `Tom and Jerry`가 같은 키로 매칭되게 한다.
    normalized = title.casefold().replace("&", " and ")
    normalized = NON_ALNUM_PATTERN.sub(" ", normalized)
    normalized = " ".join(normalized.split())
    return normalized


def build_title_aliases(raw_title: str) -> list[str]:
    """MovieLens 제목에서 검색용 별칭을 생성한다.

    Args:
        raw_title: MovieLens 원본 제목 문자열.

    Returns:
        list[str]: 중복 제거된 제목 별칭 목록.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    title_without_year = strip_year_suffix(raw_title)
    reordered = move_trailing_article(title_without_year)
    aliases = {
        title_without_year.strip(),
        reordered.strip(),
    }

    # 연도 이전 괄호 별칭을 별도로 뽑아 제목 매칭 후보를 늘린다.
    parenthetical_aliases = re.findall(r"\(([^)]+)\)", title_without_year)
    for alias in parenthetical_aliases:
        aliases.add(alias.strip())

    normalized_aliases = {normalize_title(alias) for alias in aliases if alias.strip()}
    return sorted(alias for alias in normalized_aliases if alias)
