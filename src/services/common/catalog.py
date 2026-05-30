"""영화 metadata catalog와 title-search 인덱스를 읽는 모듈.

내부 item id 기준 catalog 레코드를 메모리에 적재하고, 정규화 제목 인덱스로
제목 후보를 점수 순으로 검색한다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from src.metadata.common import normalize_title
from src.services.common.contracts import TitleSearchItem


@dataclass(frozen=True)
class MovieCatalogRecord:
    """metadata catalog 단일 레코드.

    Args:
        internal_item_id: 내부 item id.
        movielens_movie_id: MovieLens 원본 movie id.
        canonical_title: 대표 제목.
        raw_title: 원본 제목.
        release_year: 개봉 연도.
        genres: 장르 목록.
        poster_url: 포스터 URL.
        overview: 줄거리.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    internal_item_id: int
    movielens_movie_id: str
    canonical_title: str
    raw_title: str
    release_year: int | None
    genres: list[str]
    poster_url: str | None
    overview: str | None


class CatalogStore:
    """metadata catalog와 title-search 인덱스를 읽는 저장소."""

    def __init__(self, *, catalog_path: Path, title_index_path: Path) -> None:
        """CatalogStore를 초기화한다.

        Args:
            catalog_path: 최종 catalog JSONL 경로.
            title_index_path: title-search index JSON 경로.

        Returns:
            None.

        Raises:
            FileNotFoundError: 입력 파일이 없을 때 발생한다.
            json.JSONDecodeError: JSON 파싱이 실패할 때 발생한다.

        Side Effects:
            metadata 파일을 읽어 메모리에 적재한다.
        """
        self.catalog_path = catalog_path
        self.title_index_path = title_index_path
        self.records_by_item_id = self._load_catalog(catalog_path)
        self.title_index = self._load_title_index(title_index_path)

    def _load_catalog(self, path: Path) -> dict[int, MovieCatalogRecord]:
        """catalog JSONL을 읽어 내부 item id 기준 사전을 만든다.

        Args:
            path: catalog JSONL 경로.

        Returns:
            dict[int, MovieCatalogRecord]: 내부 item id 기준 catalog 사전.

        Raises:
            FileNotFoundError: 파일이 없을 때 발생한다.
            json.JSONDecodeError: JSONL 파싱이 실패할 때 발생한다.

        Side Effects:
            파일을 읽는다.
        """
        records: dict[int, MovieCatalogRecord] = {}
        with path.open("r", encoding="utf-8") as file_obj:
            for line in file_obj:
                payload = json.loads(line)
                record = MovieCatalogRecord(
                    internal_item_id=int(payload["internal_item_id"]),
                    movielens_movie_id=str(payload["movielens_movie_id"]),
                    canonical_title=str(payload["canonical_title"]),
                    raw_title=str(payload["raw_title"]),
                    release_year=payload["release_year"],
                    genres=list(payload["genres"]),
                    poster_url=payload.get("poster_url"),
                    overview=payload.get("overview"),
                )
                records[record.internal_item_id] = record
        return records

    def _load_title_index(self, path: Path) -> list[dict[str, object]]:
        """title-search index JSON을 읽는다.

        Args:
            path: title-search index 경로.

        Returns:
            list[dict[str, object]]: 검색 인덱스 아이템 목록.

        Raises:
            FileNotFoundError: 파일이 없을 때 발생한다.
            json.JSONDecodeError: JSON 파싱이 실패할 때 발생한다.

        Side Effects:
            파일을 읽는다.
        """
        payload = json.loads(path.read_text(encoding="utf-8"))
        return list(payload["items"])

    def get_record(self, internal_item_id: int) -> MovieCatalogRecord:
        """단일 catalog 레코드를 반환한다.

        Args:
            internal_item_id: 내부 item id.

        Returns:
            MovieCatalogRecord: 대응되는 catalog 레코드.

        Raises:
            KeyError: item id가 없을 때 발생한다.

        Side Effects:
            없음.
        """
        return self.records_by_item_id[internal_item_id]

    def search_titles(self, query: str, *, limit: int = 10) -> list[TitleSearchItem]:
        """정규화 title-search 인덱스에서 제목 후보를 찾는다.

        Args:
            query: 검색 질의.
            limit: 반환 개수 상한.

        Returns:
            list[TitleSearchItem]: 점수 순 검색 결과.

        Raises:
            없음.

        Side Effects:
            없음.
        """
        normalized_query = normalize_title(query)
        if not normalized_query:
            return []

        query_tokens = set(normalized_query.split())
        scored_items: list[tuple[float, TitleSearchItem]] = []

        for item in self.title_index:
            internal_item_id = int(item["internal_item_id"])
            record = self.records_by_item_id.get(internal_item_id)
            normalized_title = str(item["normalized_title"])
            search_terms = {str(term) for term in item["search_terms"]}
            title_aliases = {str(alias) for alias in item["title_aliases"]}
            normalized_candidates = {normalized_title, *search_terms, *title_aliases}

            score = 0.0
            if normalized_query == normalized_title:
                score += 100.0
            if normalized_query in title_aliases:
                score += 95.0
            if normalized_query in search_terms:
                score += 90.0
            if any(normalized_query in candidate for candidate in normalized_candidates):
                score += 60.0

            candidate_tokens = set(normalized_title.split())
            if query_tokens and candidate_tokens:
                score += 20.0 * (len(query_tokens.intersection(candidate_tokens)) / len(query_tokens.union(candidate_tokens)))

            if score <= 0:
                continue

            scored_items.append(
                (
                    score,
                    TitleSearchItem(
                        internal_item_id=internal_item_id,
                        movielens_movie_id=str(item["movielens_movie_id"]),
                        canonical_title=str(item["canonical_title"]),
                        raw_title=str(item["raw_title"]),
                        release_year=item["release_year"],
                        genres=list(item["genres"]),
                        poster_url=record.poster_url if record is not None else None,
                        overview=record.overview if record is not None else None,
                        score=round(score, 4),
                    ),
                )
            )

        scored_items.sort(
            key=lambda pair: (
                -pair[0],
                pair[1].release_year or 0,
                pair[1].canonical_title,
            )
        )
        return [item for _, item in scored_items[:limit]]


@lru_cache(maxsize=4)
def load_catalog_store(catalog_path: str, title_index_path: str) -> CatalogStore:
    """CatalogStore singleton을 로드한다.

    Args:
        catalog_path: catalog JSONL 경로 문자열.
        title_index_path: title-search index JSON 경로 문자열.

    Returns:
        CatalogStore: 로드된 catalog 저장소.

    Raises:
        FileNotFoundError: 입력 파일이 없을 때 발생한다.
        json.JSONDecodeError: 입력 파싱이 실패할 때 발생한다.

    Side Effects:
        metadata 파일을 읽는다.
    """
    return CatalogStore(
        catalog_path=Path(catalog_path),
        title_index_path=Path(title_index_path),
    )
