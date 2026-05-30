"""title-search 인덱스 생성·저장 모듈.

catalog 레코드에서 정규화 제목·별칭·연도 조합으로 검색어 목록을 만들고,
JSON 인덱스로 저장한다. 화면과 Agent가 제목으로 영화를 찾을 때 사용한다.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.metadata.catalog.builder import CatalogRecord


def build_title_search_index(records: list[CatalogRecord]) -> dict[str, object]:
    """title-search용 정규화 인덱스를 생성한다.

    Args:
        records: 최종 catalog 레코드 목록.

    Returns:
        dict[str, object]: JSON 직렬화 가능한 title index payload.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    items = []
    for record in records:
        # 정규화 제목, 별칭, `제목 연도` 조합을 set으로 모아 중복을 제거하고 정렬한다.
        search_terms = sorted(
            {
                record.normalized_title,
                *record.title_aliases,
                # 연도가 있으면 `제목 연도` 검색어를 추가하고, 없으면 빈 문자열을 넣는다.
                f"{record.normalized_title} {record.release_year}" if record.release_year is not None else "",
            }
        )
        # 위에서 들어간 빈 문자열을 제거한다.
        search_terms = [term for term in search_terms if term]

        items.append(
            {
                "internal_item_id": record.internal_item_id,
                "movielens_movie_id": record.movielens_movie_id,
                "canonical_title": record.canonical_title,
                "raw_title": record.raw_title,
                "release_year": record.release_year,
                "genres": record.genres,
                "normalized_title": record.normalized_title,
                "title_aliases": record.title_aliases,
                "search_terms": search_terms,
            }
        )

    return {
        "version": 1,
        "items": items,
    }


def write_title_search_index(output_path: Path, payload: dict[str, object]) -> Path:
    """title-search 인덱스를 JSON으로 저장한다.

    Args:
        output_path: 출력 JSON 경로.
        payload: title index payload.

    Returns:
        Path: 저장 경로.

    Raises:
        OSError: 파일 쓰기가 실패할 때 발생한다.

    Side Effects:
        JSON 파일을 생성한다.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, ensure_ascii=False, indent=2, sort_keys=True)
    return output_path
