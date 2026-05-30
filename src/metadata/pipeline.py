"""metadata 산출물 생성 파이프라인.

MovieLens 기본 메타 파싱, optional TMDb enrichment, catalog/title index/coverage
report 생성을 한 흐름으로 묶는다. 산출물 경로 계산과 실행 결과 요약을 함께 제공한다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.metadata.catalog.builder import (
    CatalogRecord,
    build_catalog_records,
    load_id_maps,
    parse_movielens_movies,
    write_movie_catalog_jsonl,
    write_movies_base_csv,
)
from src.metadata.common import utc_now_iso
from src.metadata.index.title_search import build_title_search_index, write_title_search_index
from src.metadata.providers.tmdb import TMDbProvider
from src.utils.logger import get_logger


@dataclass(frozen=True)
class MetadataArtifactPaths:
    """메타데이터 산출물 경로 묶음.

    Args:
        movies_base_csv_path: MovieLens 기본 catalog CSV 경로.
        movie_catalog_jsonl_path: 최종 catalog JSONL 경로.
        title_search_index_path: title-search index JSON 경로.
        metadata_coverage_path: coverage report JSON 경로.
        tmdb_cache_root: TMDb raw 응답 캐시 루트.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    movies_base_csv_path: Path
    movie_catalog_jsonl_path: Path
    title_search_index_path: Path
    metadata_coverage_path: Path
    tmdb_cache_root: Path


@dataclass(frozen=True)
class MetadataBuildResult:
    """메타데이터 파이프라인 실행 결과.

    Args:
        artifact_paths: 산출물 경로 묶음.
        total_items: 전체 catalog 아이템 수.
        tmdb_enriched_items: TMDb enrichment 성공 아이템 수.
        fallback_items: MovieLens fallback 아이템 수.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    artifact_paths: MetadataArtifactPaths
    total_items: int
    tmdb_enriched_items: int
    fallback_items: int


def build_metadata_artifact_paths(*, project_root: Path, dataset_name: str) -> MetadataArtifactPaths:
    """메타데이터 산출물 경로를 계산한다.

    Args:
        project_root: 프로젝트 루트.
        dataset_name: 데이터셋 이름.

    Returns:
        MetadataArtifactPaths: 경로 묶음.

    Raises:
        OSError: 디렉터리 생성이 실패할 때 발생한다.

    Side Effects:
        산출물 디렉터리를 생성한다.
    """
    metadata_root = project_root / "data" / "metadata" / dataset_name
    processed_root = project_root / "data" / "processed" / dataset_name
    cache_root = project_root / "data" / "cache" / "metadata" / "tmdb"
    metadata_root.mkdir(parents=True, exist_ok=True)
    processed_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    return MetadataArtifactPaths(
        movies_base_csv_path=metadata_root / "movies_base.csv",
        movie_catalog_jsonl_path=processed_root / "movie_catalog.jsonl",
        title_search_index_path=processed_root / "title_search_index.json",
        metadata_coverage_path=processed_root / "metadata_coverage.json",
        tmdb_cache_root=cache_root,
    )


def _write_coverage_report(
    output_path: Path,
    *,
    dataset_name: str,
    records: list[CatalogRecord],
    provider_available: bool,
) -> Path:
    """메타데이터 coverage report를 저장한다.

    Args:
        output_path: 출력 JSON 경로.
        dataset_name: 데이터셋 이름.
        records: 최종 catalog 레코드 목록.
        provider_available: TMDb 자격 증명 존재 여부.

    Returns:
        Path: 저장 경로.

    Raises:
        OSError: 파일 쓰기가 실패할 때 발생한다.

    Side Effects:
        JSON 파일을 생성한다.
    """
    total_items = len(records)
    tmdb_enriched = [record for record in records if record.metadata_source_flags["tmdb"]]
    fallback_items = [record for record in records if not record.metadata_source_flags["tmdb"]]

    status_counts: dict[str, int] = {}
    for record in records:
        status = str(record.metadata_source_flags.get("tmdb_status", "unknown"))
        status_counts[status] = status_counts.get(status, 0) + 1

    payload: dict[str, Any] = {
        "dataset": dataset_name,
        "created_at": utc_now_iso(),
        "provider": {
            "tmdb_available": provider_available,
        },
        "summary": {
            "total_items": total_items,
            "tmdb_enriched_items": len(tmdb_enriched),
            "fallback_items": len(fallback_items),
            # total_items가 0이면 분모가 0이라 0.0으로 안전하게 처리한다.
            "poster_coverage": len([record for record in records if record.poster_url]) / total_items if total_items else 0.0,
            "overview_coverage": len([record for record in records if record.overview]) / total_items if total_items else 0.0,
        },
        "tmdb_status_counts": status_counts,
        "fallback_examples": [
            {
                "internal_item_id": record.internal_item_id,
                "movielens_movie_id": record.movielens_movie_id,
                "canonical_title": record.canonical_title,
                "tmdb_status": record.metadata_source_flags["tmdb_status"],
                "movielens_only": record.metadata_source_flags["movielens_only"],
            }
            for record in fallback_items[:20]
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, ensure_ascii=False, indent=2, sort_keys=True)
    return output_path


def build_metadata_pipeline(
    *,
    project_root: Path,
    dataset_name: str,
    items_path: Path,
    id_maps_path: Path,
    env_path: Path | None = None,
) -> MetadataBuildResult:
    """MovieLens 기본 메타와 optional TMDb 정보를 결합해 metadata 산출물을 생성한다.

    Args:
        project_root: 프로젝트 루트.
        dataset_name: 데이터셋 이름.
        items_path: MovieLens `u.item` 경로.
        id_maps_path: training pipeline이 생성한 `id_maps.json` 경로.
        env_path: `.env` 경로. None이면 기본 검색 경로를 사용한다.

    Returns:
        MetadataBuildResult: 메타데이터 산출물 생성 결과.

    Raises:
        Exception: 파싱, 캐시, 파일 저장 중 발생한 예외를 그대로 전달한다.

    Side Effects:
        CSV, JSONL, JSON, 캐시 파일을 생성한다.
    """
    artifact_paths = build_metadata_artifact_paths(project_root=project_root, dataset_name=dataset_name)
    log_dir = project_root / "log" / "metadata"
    logger = get_logger(name=f"metadata_pipeline_{dataset_name}", log_dir=log_dir)

    try:
        # 1. 학습 산출물의 ID 매핑과 MovieLens 기본 메타를 읽어 base catalog를 만든다.
        id_maps = load_id_maps(id_maps_path)
        item_index_to_raw = id_maps["item_index_to_raw"]
        movies = parse_movielens_movies(items_path)
        write_movies_base_csv(
            artifact_paths.movies_base_csv_path,
            movies,
            item_index_to_raw=item_index_to_raw,
        )

        # 2. TMDb provider를 만들고 학습에 쓰인 item만 골라 optional enrichment를 시도한다.
        provider = TMDbProvider.from_env(
            cache_root=artifact_paths.tmdb_cache_root,
            env_path=env_path,
            log_dir=log_dir,
        )
        # item_index_to_raw.values()로 한정해 학습 vocabulary에 포함된 영화만 조회한다.
        tmdb_payloads = {
            movielens_movie_id: provider.fetch_movie_metadata(movies[movielens_movie_id])
            for movielens_movie_id in item_index_to_raw.values()
        }
        # 3. base 메타와 TMDb 결과를 병합해 catalog/title index/coverage report를 저장한다.
        records = build_catalog_records(
            movies=movies,
            item_index_to_raw=item_index_to_raw,
            tmdb_payloads=tmdb_payloads,
        )
        write_movie_catalog_jsonl(artifact_paths.movie_catalog_jsonl_path, records)
        title_index_payload = build_title_search_index(records)
        write_title_search_index(artifact_paths.title_search_index_path, title_index_payload)
        _write_coverage_report(
            artifact_paths.metadata_coverage_path,
            dataset_name=dataset_name,
            records=records,
            provider_available=provider.has_credentials(),
        )

        tmdb_enriched_items = len([record for record in records if record.metadata_source_flags["tmdb"]])
        fallback_items = len(records) - tmdb_enriched_items
        logger.info(
            "메타데이터 파이프라인 완료: total=%d tmdb_enriched=%d fallback=%d catalog=%s",
            len(records),
            tmdb_enriched_items,
            fallback_items,
            artifact_paths.movie_catalog_jsonl_path,
        )
        return MetadataBuildResult(
            artifact_paths=artifact_paths,
            total_items=len(records),
            tmdb_enriched_items=tmdb_enriched_items,
            fallback_items=fallback_items,
        )
    except Exception:
        logger.exception("메타데이터 파이프라인 실행 중 오류가 발생했습니다.", exc_info=True)
        raise
