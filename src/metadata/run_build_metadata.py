"""metadata 파이프라인 CLI 진입점.

기본 입력 경로(u.item, id_maps.json, .env)를 인자로 받아 build_metadata_pipeline을
실행한다. `python -m src.metadata.run_build_metadata`로 호출한다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.metadata.pipeline import build_metadata_pipeline


def parse_args() -> argparse.Namespace:
    """메타데이터 파이프라인 CLI 인자를 파싱한다.

    Args:
        없음.

    Returns:
        argparse.Namespace: 파싱된 CLI 인자.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    project_root = Path(__file__).resolve().parents[2]
    default_env_path = project_root / ".env"

    parser = argparse.ArgumentParser(description="MovieLens metadata catalog와 title index를 생성한다.")
    parser.add_argument("--dataset-name", default="ml-100k", help="대상 데이터셋 이름.")
    parser.add_argument(
        "--items-path",
        type=Path,
        default=project_root / "data" / "raw" / "ml-100k" / "u.item",
        help="MovieLens u.item 경로.",
    )
    parser.add_argument(
        "--id-maps-path",
        type=Path,
        default=project_root / "result" / "ml-100k" / "sasrec" / "artifacts" / "id_maps.json",
        help="학습 산출물 id_maps.json 경로.",
    )
    parser.add_argument(
        "--env-path",
        type=Path,
        default=default_env_path if default_env_path.exists() else None,
        help="TMDb 자격 증명을 읽을 .env 경로. 없으면 기본 검색 경로를 사용한다.",
    )
    return parser.parse_args()


def main() -> None:
    """메타데이터 파이프라인을 실행한다.

    Args:
        없음.

    Returns:
        None.

    Raises:
        Exception: metadata pipeline 내부 예외를 그대로 전달한다.

    Side Effects:
        metadata 산출물 파일과 캐시를 생성한다.
    """
    # 1. CLI 인자를 읽고 기본 입력 경로를 확정한다.
    args = parse_args()
    project_root = Path(__file__).resolve().parents[2]

    # 2. MovieLens 기본 메타와 optional TMDb를 결합해 산출물을 만든다.
    build_metadata_pipeline(
        project_root=project_root,
        dataset_name=args.dataset_name,
        items_path=args.items_path,
        id_maps_path=args.id_maps_path,
        env_path=args.env_path,
    )


if __name__ == "__main__":
    # 3. CLI 진입점에서 메타데이터 파이프라인을 끝까지 실행한다.
    main()
