"""MovieLens catalog 파싱·병합·저장 모듈.

`u.item` 파싱, id_maps 로드, MovieLens 메타와 TMDb payload 병합, CSV/JSONL 저장을
담당한다. internal item id 기준으로 정렬된 최종 catalog 레코드를 만든다.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.metadata.common import (
    MovieLensMovie,
    build_title_aliases,
    extract_release_year,
    move_trailing_article,
    normalize_title,
    strip_year_suffix,
)

# `u.item`의 마지막 19개 0/1 플래그 열과 같은 순서로 둬 zip으로 장르명에 대응시킨다.
GENRE_NAMES = [
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]


@dataclass(frozen=True)
class CatalogRecord:
    """런타임 최종 catalog 레코드.

    Args:
        internal_item_id: 내부 item id.
        movielens_movie_id: MovieLens 원본 movie id.
        canonical_title: 대표 제목.
        raw_title: MovieLens 원본 제목.
        release_year: 개봉 연도.
        release_date: MovieLens 개봉일 문자열.
        imdb_url: MovieLens가 제공한 IMDb URL.
        genres: 장르 목록.
        normalized_title: 검색용 대표 정규화 제목.
        title_aliases: 검색과 매칭에 사용할 정규화 별칭.
        poster_url: TMDb 포스터 URL 또는 None.
        overview: TMDb 줄거리 또는 None.
        external_provider_id: 외부 provider id 또는 None.
        metadata_source_flags: source/fallback 상태 플래그.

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
    release_date: str | None
    imdb_url: str | None
    genres: list[str]
    normalized_title: str
    title_aliases: list[str]
    poster_url: str | None
    overview: str | None
    external_provider_id: int | None
    metadata_source_flags: dict[str, Any]


def load_id_maps(id_maps_path: Path) -> dict[str, Any]:
    """학습 산출물의 ID 매핑 JSON을 로드한다.

    Args:
        id_maps_path: `id_maps.json` 경로.

    Returns:
        dict[str, Any]: 파싱된 ID 매핑.

    Raises:
        FileNotFoundError: 파일이 없을 때 발생한다.
        json.JSONDecodeError: JSON 파싱이 실패할 때 발생한다.

    Side Effects:
        파일을 읽는다.
    """
    with id_maps_path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def parse_movielens_movies(items_path: Path) -> dict[str, MovieLensMovie]:
    """`u.item`에서 MovieLens 기본 영화 메타를 파싱한다.

    Args:
        items_path: `u.item` 경로.

    Returns:
        dict[str, MovieLensMovie]: MovieLens movie id 기준 레코드 사전.

    Raises:
        ValueError: `u.item` 포맷이 예상과 다를 때 발생한다.

    Side Effects:
        파일을 읽는다.
    """
    movies: dict[str, MovieLensMovie] = {}
    with items_path.open("r", encoding="latin-1") as file_obj:
        reader = csv.reader(file_obj, delimiter="|")
        for row in reader:
            if len(row) < 24:
                raise ValueError(f"MovieLens u.item 포맷이 예상과 다릅니다: {row}")

            movielens_movie_id = row[0]
            raw_title = row[1].strip()
            release_date = row[2].strip() or None
            # row[3]은 video release date라 사용하지 않고 row[4]의 IMDb URL만 읽는다.
            imdb_url = row[4].strip() or None
            canonical_title = move_trailing_article(strip_year_suffix(raw_title))
            release_year = extract_release_year(raw_title, release_date)
            # row[5:]의 0/1 플래그를 GENRE_NAMES와 짝지어 1인 장르만 모은다.
            genres = [name for name, flag in zip(GENRE_NAMES, row[5:], strict=True) if flag == "1"]
            title_aliases = build_title_aliases(raw_title)
            normalized_title = normalize_title(canonical_title)

            movies[movielens_movie_id] = MovieLensMovie(
                movielens_movie_id=movielens_movie_id,
                raw_title=raw_title,
                canonical_title=canonical_title,
                release_date=release_date,
                release_year=release_year,
                imdb_url=imdb_url,
                genres=genres,
                normalized_title=normalized_title,
                title_aliases=title_aliases,
            )
    return movies


def write_movies_base_csv(output_path: Path, movies: dict[str, MovieLensMovie], *, item_index_to_raw: dict[str, str]) -> Path:
    """MovieLens 기본 카탈로그를 CSV로 저장한다.

    Args:
        output_path: 출력 CSV 경로.
        movies: MovieLens movie id 기준 레코드 사전.
        item_index_to_raw: internal item id -> MovieLens movie id 매핑.

    Returns:
        Path: 저장된 CSV 경로.

    Raises:
        OSError: 파일 쓰기가 실패할 때 발생한다.

    Side Effects:
        CSV 파일을 생성한다.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "internal_item_id",
        "movielens_movie_id",
        "raw_title",
        "canonical_title",
        "release_year",
        "release_date",
        "imdb_url",
        "genres",
        "normalized_title",
        "title_aliases",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        for internal_item_id in sorted(item_index_to_raw, key=lambda value: int(value)):
            movielens_movie_id = item_index_to_raw[internal_item_id]
            movie = movies[movielens_movie_id]
            writer.writerow(
                {
                    "internal_item_id": int(internal_item_id),
                    "movielens_movie_id": movielens_movie_id,
                    "raw_title": movie.raw_title,
                    "canonical_title": movie.canonical_title,
                    "release_year": movie.release_year,
                    "release_date": movie.release_date,
                    "imdb_url": movie.imdb_url,
                    "genres": "|".join(movie.genres),
                    "normalized_title": movie.normalized_title,
                    "title_aliases": "|".join(movie.title_aliases),
                }
            )
    return output_path


def build_catalog_records(
    *,
    movies: dict[str, MovieLensMovie],
    item_index_to_raw: dict[str, str],
    tmdb_payloads: dict[str, dict[str, Any]],
) -> list[CatalogRecord]:
    """MovieLens 기본 메타와 optional TMDb 결과를 병합한다.

    Args:
        movies: MovieLens movie id 기준 메타 사전.
        item_index_to_raw: internal item id -> MovieLens movie id 매핑.
        tmdb_payloads: MovieLens movie id 기준 TMDb payload 사전.

    Returns:
        list[CatalogRecord]: internal item id 순서의 최종 catalog 레코드.

    Raises:
        KeyError: 매핑에 없는 MovieLens movie id를 참조할 때 발생한다.

    Side Effects:
        없음.
    """
    records: list[CatalogRecord] = []
    # 문자열 키를 정수로 변환해 internal item id 오름차순으로 정렬한다.
    for internal_item_id_str in sorted(item_index_to_raw, key=lambda value: int(value)):
        movielens_movie_id = item_index_to_raw[internal_item_id_str]
        movie = movies[movielens_movie_id]
        tmdb_payload = tmdb_payloads.get(movielens_movie_id, {})
        matched_result = tmdb_payload.get("matched_result")
        tmdb_status = tmdb_payload.get("status", "not_requested")
        # matched_result가 있을 때만 TMDb enrichment로 간주한다.
        tmdb_used = bool(matched_result)

        poster_url = None
        overview = None
        external_provider_id = None
        # TMDb 매칭이 있으면 포스터 URL을 조립하고 줄거리·외부 id를 채운다.
        if matched_result:
            poster_path = matched_result.get("poster_path")
            if poster_path:
                # TMDb poster_path는 상대 경로라 w500 base URL을 앞에 붙여 절대 URL로 만든다.
                poster_url = f"https://image.tmdb.org/t/p/w500{poster_path}"
            overview = matched_result.get("overview") or None
            external_provider_id = matched_result.get("id")

        records.append(
            CatalogRecord(
                internal_item_id=int(internal_item_id_str),
                movielens_movie_id=movielens_movie_id,
                canonical_title=movie.canonical_title,
                raw_title=movie.raw_title,
                release_year=movie.release_year,
                release_date=movie.release_date,
                imdb_url=movie.imdb_url,
                genres=movie.genres,
                normalized_title=movie.normalized_title,
                title_aliases=movie.title_aliases,
                poster_url=poster_url,
                overview=overview,
                external_provider_id=external_provider_id,
                metadata_source_flags={
                    "movielens": True,
                    "movielens_only": not tmdb_used,
                    "tmdb": tmdb_used,
                    "tmdb_status": tmdb_status,
                    "fallback": not tmdb_used,
                    "tmdb_cache_path": tmdb_payload.get("cache_path"),
                },
            )
        )
    return records


def write_movie_catalog_jsonl(output_path: Path, records: list[CatalogRecord]) -> Path:
    """최종 런타임 catalog를 JSONL로 저장한다.

    Args:
        output_path: 출력 JSONL 경로.
        records: 최종 catalog 레코드 목록.

    Returns:
        Path: 저장된 JSONL 경로.

    Raises:
        OSError: 파일 쓰기가 실패할 때 발생한다.

    Side Effects:
        JSONL 파일을 생성한다.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file_obj:
        for record in records:
            file_obj.write(json.dumps(asdict(record), ensure_ascii=False))
            file_obj.write("\n")
    return output_path
