"""영화 metadata 파이프라인 테스트.

TMDb 키가 없을 때 MovieLens fallback만으로 catalog, title 검색 index, coverage 산출물이
끝까지 생성되고 source flag가 fallback으로 표시되는지 검증한다.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from src.metadata.pipeline import build_metadata_pipeline


def _build_u_item_row(
    movie_id: str,
    title: str,
    release_date: str,
    imdb_url: str,
    *,
    genre_indices: list[int],
) -> str:
    """MovieLens `u.item` 형식의 한 줄을 만든다.

    Args:
        movie_id: MovieLens 영화 id.
        title: 원본 제목 문자열.
        release_date: 개봉일 문자열.
        imdb_url: IMDb URL.
        genre_indices: 1로 표시할 장르 플래그 인덱스 목록.

    Returns:
        str: 파이프(`|`)로 구분한 `u.item` 한 줄.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    genre_flags = ["0"] * 19
    for genre_index in genre_indices:
        genre_flags[genre_index] = "1"

    columns = [
        movie_id,
        title,
        release_date,
        "",
        imdb_url,
        *genre_flags,
    ]
    return "|".join(columns)


def _write_test_inputs(project_root: Path) -> tuple[Path, Path]:
    """metadata 파이프라인 입력 파일(`u.item`, id_maps)을 임시로 만든다.

    Args:
        project_root: 임시 프로젝트 루트 경로.

    Returns:
        tuple[Path, Path]: 생성한 `u.item` 경로와 id_maps 경로.

    Raises:
        없음.

    Side Effects:
        임시 디렉터리에 입력 파일을 기록한다.
    """
    items_path = project_root / "data" / "raw" / "ml-100k" / "u.item"
    items_path.parent.mkdir(parents=True, exist_ok=True)
    items_path.write_text(
        "\n".join(
            [
                _build_u_item_row(
                    "1",
                    "Toy Story (1995)",
                    "01-Jan-1995",
                    "http://example.com/toy-story",
                    genre_indices=[1, 2, 3],
                ),
                _build_u_item_row(
                    "2",
                    "Postman, The (1997)",
                    "25-Dec-1997",
                    "http://example.com/postman",
                    genre_indices=[6, 8],
                ),
            ]
        ),
        encoding="latin-1",
    )

    id_maps_path = project_root / "result" / "ml-100k" / "sasrec" / "artifacts" / "id_maps.json"
    id_maps_path.parent.mkdir(parents=True, exist_ok=True)
    id_maps_path.write_text(
        json.dumps(
            {
                "dataset": "ml-100k",
                "item_index_to_raw": {
                    "1": "1",
                    "2": "2",
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return items_path, id_maps_path


def test_metadata_pipeline_builds_catalog_index_and_coverage_with_movielens_fallback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """TMDb 키 없이 fallback 경로로 metadata 산출물 전체가 만들어지는지 검증한다.

    기대 결과: 두 영화 모두 fallback으로 처리되고 catalog·title index·coverage가
    MovieLens 정보만으로 채워지며 TMDb cache는 비어 있다.

    Args:
        tmp_path: pytest 임시 디렉터리.
        monkeypatch: pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: 산출물 내용이 기대와 다를 때 발생한다.

    Side Effects:
        TMDb 관련 환경변수를 제거하고 임시 디렉터리에 입력·산출물 파일을 만든다.
    """
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    monkeypatch.delenv("TMDB_BEARER_TOKEN", raising=False)
    items_path, id_maps_path = _write_test_inputs(tmp_path)

    result = build_metadata_pipeline(
        project_root=tmp_path,
        dataset_name="ml-100k",
        items_path=items_path,
        id_maps_path=id_maps_path,
        env_path=tmp_path / ".missing.env",
    )

    assert result.total_items == 2
    assert result.tmdb_enriched_items == 0
    assert result.fallback_items == 2

    with result.artifact_paths.movies_base_csv_path.open("r", encoding="utf-8", newline="") as file_obj:
        base_rows = list(csv.DictReader(file_obj))
    assert [row["canonical_title"] for row in base_rows] == ["Toy Story", "The Postman"]

    catalog_lines = result.artifact_paths.movie_catalog_jsonl_path.read_text(encoding="utf-8").splitlines()
    catalog_records = [json.loads(line) for line in catalog_lines]
    assert [record["canonical_title"] for record in catalog_records] == ["Toy Story", "The Postman"]
    assert all(record["metadata_source_flags"]["tmdb"] is False for record in catalog_records)
    assert all(record["metadata_source_flags"]["movielens_only"] is True for record in catalog_records)
    assert all(record["metadata_source_flags"]["tmdb_status"] == "no_api_key" for record in catalog_records)

    title_index = json.loads(result.artifact_paths.title_search_index_path.read_text(encoding="utf-8"))
    assert title_index["version"] == 1
    assert title_index["items"][1]["normalized_title"] == "the postman"
    assert "the postman 1997" in title_index["items"][1]["search_terms"]

    coverage = json.loads(result.artifact_paths.metadata_coverage_path.read_text(encoding="utf-8"))
    assert coverage["provider"]["tmdb_available"] is False
    assert coverage["summary"]["total_items"] == 2
    assert coverage["summary"]["fallback_items"] == 2
    assert coverage["tmdb_status_counts"]["no_api_key"] == 2

    cache_files = list(result.artifact_paths.tmdb_cache_root.glob("*.json"))
    assert cache_files == []
