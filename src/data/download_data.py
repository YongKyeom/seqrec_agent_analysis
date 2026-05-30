"""추천 데이터셋을 내려받아 시퀀스 파일로 변환하는 CLI 모듈.

MovieLens 계열과 Amazon 리뷰 계열을 다운로드하고 사용자별 시간순 시퀀스를 만든다.
이 프로젝트의 기본 실행 경로는 MovieLens 100K이며, 다른 데이터셋은 보조용이다.
"""

from __future__ import annotations

import argparse
import ast
import csv
import gzip
import json
import logging
import ssl
import sys
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.logger import get_logger  # noqa: E402


@dataclass(frozen=True)
class RawInteraction:
    """원본 상호작용 레코드.

    Args:
        user_id: 원본 사용자 ID.
        item_id: 원본 아이템 ID.
        rating: 평점. 없으면 None.
        timestamp: unix timestamp(초 단위).

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    user_id: str
    item_id: str
    rating: float | None
    timestamp: int


@dataclass(frozen=True)
class DatasetSpec:
    """다운로드 대상 데이터셋 명세.

    Args:
        name: 데이터셋 이름.
        url: 다운로드 URL.
        archive_inner_path: 압축 파일 내부 경로. 압축이 아니면 None.
        parser: 원본 파일을 RawInteraction으로 바꾸는 파서 함수.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    name: str
    url: str
    archive_inner_path: str | None
    parser: Callable[[Path], Iterable[RawInteraction]]


# NOTE: Amazon 리뷰 원본급(per-category) 데이터는 아래 경로(productGraph categoryFiles)에서 제공된다.
# - https://snap.stanford.edu/data/amazon/productGraph/
# 파일은 1줄 1리뷰 형태의 (loose) json이며, *.json.gz 로 제공된다.
AMAZON_BASE_URL = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles"
AMAZON_CATEGORY_FILES_FULL: dict[str, str] = {
    "baby": "reviews_Baby.json.gz",
    "beauty": "reviews_Beauty.json.gz",
    "sports": "reviews_Sports_and_Outdoors.json.gz",
    "toys": "reviews_Toys_and_Games.json.gz",
}
AMAZON_CATEGORY_FILES_FIVE_CORE: dict[str, str] = {
    "baby": "reviews_Baby_5.json.gz",
    "beauty": "reviews_Beauty_5.json.gz",
    "sports": "reviews_Sports_and_Outdoors_5.json.gz",
    "toys": "reviews_Toys_and_Games_5.json.gz",
}


# Amazon 다운로드 변형(variant) 정의
# - five_core: k-core(=5)로 필터된 subset (파일명 *_5.json.gz)
# - full: 원본 리뷰 전체 (파일명 *.json.gz)
# - ratings_only: 레거시 옵션명(과거 코드와의 호환). 실제로는 full과 동일하게 동작한다.
AMAZON_VARIANT_ALIASES: dict[str, str] = {
    "five_core": "five_core",
    "full": "full",
    "ratings_only": "full",
}

AMAZON_VARIANT_TO_FILES: dict[str, dict[str, str]] = {
    "five_core": AMAZON_CATEGORY_FILES_FIVE_CORE,
    "full": AMAZON_CATEGORY_FILES_FULL,
}


def _normalize_amazon_variant(value: str) -> str:
    """Amazon variant 값을 표준 키로 정규화한다.

    Args:
        value: CLI에서 받은 variant 문자열.

    Returns:
        str: 정규화된 variant 키.

    Raises:
        ValueError: 지원하지 않는 variant일 때 발생한다.

    Side Effects:
        없음.
    """
    key = value.strip().lower()
    if key not in AMAZON_VARIANT_ALIASES:
        raise ValueError(f"지원하지 않는 amazon_variant입니다: {value}")
    return AMAZON_VARIANT_ALIASES[key]


def _resolve_dataset_spec(dataset_name: str, base_spec: DatasetSpec, *, amazon_variant: str) -> DatasetSpec:
    """dataset_name에 맞는 DatasetSpec을 반환한다.

    Amazon 카테고리(baby/beauty/sports/toys)는 `--amazon-variant`에 따라 파일이 달라진다.
    MovieLens는 base_spec을 그대로 사용한다.

    Args:
        dataset_name: 데이터셋 이름.
        base_spec: 기본 DatasetSpec.
        amazon_variant: Amazon 다운로드 버전 문자열.

    Returns:
        DatasetSpec: 해석된 데이터셋 명세.

    Raises:
        ValueError: 지원하지 않는 amazon_variant일 때 발생한다.

    Side Effects:
        없음.
    """
    if dataset_name not in AMAZON_CATEGORY_FILES_FIVE_CORE:
        return base_spec

    variant = _normalize_amazon_variant(amazon_variant)
    filename = AMAZON_VARIANT_TO_FILES[variant][dataset_name]

    return DatasetSpec(
        name=dataset_name,
        url=f"{AMAZON_BASE_URL}/{filename}",
        archive_inner_path=None,
        parser=lambda path, _name=dataset_name: _iter_amazon_five_core_interactions(path, dataset_name=_name),
    )


def _iter_amazon_interactions(path: Path, *, dataset_name: str) -> Iterator[RawInteraction]:
    """(레거시) Amazon CSV를 파싱한다.

    이 함수는 과거 UCSD Amazon v2 `categoryFilesSmall` 계열(CSV)을 처리하던 코드다.
    현재 기본 다운로드 소스는 SNAP `productGraph/categoryFiles`의 `reviews_*.json.gz`이므로,
    본 프로젝트의 기본 실행 경로에서는 사용하지 않는다.

    파일 포맷은 `item_id,user_id,rating,unixTime` 순서를 따른다(1행 1레코드).

    Args:
        path (Path): CSV 파일 경로.
        dataset_name (str): 데이터셋 이름(로깅/검증용).

    Yields:
        RawInteraction: 상호작용 레코드.

    Raises:
        ValueError: CSV 포맷이 예상과 다를 때 발생한다.

    Side Effects:
        파일을 읽는다.
    """
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 4:
                raise ValueError(f"{dataset_name} CSV 포맷이 예상과 다릅니다: {row}")
            item_id, user_id, rating_str, timestamp_str = row[0], row[1], row[2], row[3]
            yield RawInteraction(
                user_id=user_id,
                item_id=item_id,
                rating=float(rating_str),
                timestamp=int(float(timestamp_str)),
            )


def _iter_amazon_five_core_interactions(path: Path, *, dataset_name: str) -> Iterator[RawInteraction]:
    """Amazon productGraph categoryFiles의 리뷰(json.gz) 파일을 파싱한다.

    파일은 1줄 1json이며, 대표적으로 아래 키를 포함한다.
    - reviewerID: 사용자 ID
    - asin: 아이템 ID
    - overall: 평점(없을 수 있음)
    - unixReviewTime: unix timestamp(초 단위)

    Args:
        path (Path): json.gz 파일 경로.
        dataset_name (str): 데이터셋 이름(로깅/검증용).

    Yields:
        RawInteraction: 상호작용 레코드.

    Raises:
        ValueError: 필수 키가 없거나 포맷이 예상과 다를 때 발생한다.

    Side Effects:
        파일을 읽는다.
    """
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # NOTE: SNAP productGraph의 리뷰 파일은 엄밀한 JSON이 아닐 수 있어 literal_eval fallback을 둔다.
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                row = ast.literal_eval(line)
            user_id = row.get("reviewerID")
            item_id = row.get("asin")
            timestamp = row.get("unixReviewTime")
            if user_id is None or item_id is None or timestamp is None:
                raise ValueError(f"{dataset_name} 리뷰 포맷이 예상과 다릅니다: {row}")
            rating = row.get("overall")
            yield RawInteraction(
                user_id=str(user_id),
                item_id=str(item_id),
                rating=float(rating) if rating is not None else None,
                timestamp=int(timestamp),
            )


def _iter_movielens_100k_interactions(path: Path) -> Iterator[RawInteraction]:
    """MovieLens 100K(u.data) 포맷을 파싱한다.

    Args:
        path (Path): 원본 u.data 파일 경로.

    Yields:
        RawInteraction: 상호작용 레코드.

    Raises:
        ValueError: 포맷이 예상과 다를 때 발생한다.

    Side Effects:
        파일을 읽는다.
    """
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 4:
                raise ValueError(f"ML-100K 포맷이 예상과 다릅니다: {row}")
            user_id, item_id, rating_str, timestamp_str = row[0], row[1], row[2], row[3]
            yield RawInteraction(
                user_id=user_id,
                item_id=item_id,
                rating=float(rating_str),
                timestamp=int(float(timestamp_str)),
            )


def _iter_movielens_1m_interactions(path: Path) -> Iterator[RawInteraction]:
    """MovieLens 1M(ratings.dat) 포맷을 파싱한다.

    Args:
        path (Path): 원본 ratings.dat 파일 경로.

    Yields:
        RawInteraction: 상호작용 레코드.

    Raises:
        ValueError: 포맷이 예상과 다를 때 발생한다.

    Side Effects:
        파일을 읽는다.
    """
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("::")
            if len(parts) < 4:
                raise ValueError(f"ML-1M 포맷이 예상과 다릅니다: {line}")
            user_id, item_id, rating_str, timestamp_str = parts[0], parts[1], parts[2], parts[3]
            yield RawInteraction(
                user_id=user_id,
                item_id=item_id,
                rating=float(rating_str),
                timestamp=int(float(timestamp_str)),
            )


def _iter_movielens_20m_interactions(path: Path) -> Iterator[RawInteraction]:
    """MovieLens 20M(ratings.csv) 포맷을 파싱한다.

    Args:
        path (Path): 원본 ratings.csv 파일 경로.

    Yields:
        RawInteraction: 상호작용 레코드.

    Raises:
        ValueError: 포맷이 예상과 다를 때 발생한다.

    Side Effects:
        파일을 읽는다.
    """
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            user_id = row.get("userId")
            item_id = row.get("movieId")
            rating_str = row.get("rating")
            timestamp_str = row.get("timestamp")
            if user_id is None or item_id is None or rating_str is None or timestamp_str is None:
                raise ValueError(f"ML-20M 포맷이 예상과 다릅니다: {row}")
            yield RawInteraction(
                user_id=user_id,
                item_id=item_id,
                rating=float(rating_str),
                timestamp=int(float(timestamp_str)),
            )


DATASET_SPECS: dict[str, DatasetSpec] = {
    name: DatasetSpec(
        name=name,
        url=f"{AMAZON_BASE_URL}/{filename}",
        archive_inner_path=None,
        parser=lambda path, _name=name: _iter_amazon_five_core_interactions(path, dataset_name=_name),
    )
    for name, filename in AMAZON_CATEGORY_FILES_FIVE_CORE.items()
}
DATASET_SPECS.update(
    {
        "ml-100k": DatasetSpec(
            name="ml-100k",
            url="https://files.grouplens.org/datasets/movielens/ml-100k.zip",
            archive_inner_path="ml-100k/u.data",
            parser=_iter_movielens_100k_interactions,
        ),
        "ml-1m": DatasetSpec(
            name="ml-1m",
            url="https://files.grouplens.org/datasets/movielens/ml-1m.zip",
            archive_inner_path="ml-1m/ratings.dat",
            parser=_iter_movielens_1m_interactions,
        ),
        "ml-20m": DatasetSpec(
            name="ml-20m",
            url="https://files.grouplens.org/datasets/movielens/ml-20m.zip",
            archive_inner_path="ml-20m/ratings.csv",
            parser=_iter_movielens_20m_interactions,
        ),
    }
)


def _build_ssl_context(*, insecure: bool) -> ssl.SSLContext | None:
    """SSL 검증 설정을 생성한다.

    Args:
        insecure (bool): True면 인증서 검증을 비활성화한다.

    Returns:
        Optional[ssl.SSLContext]: 생성된 SSL 컨텍스트. 비활성화하지 않으면 None.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    if not insecure:
        return None
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


def _download_file(
    url: str,
    dest_path: Path,
    *,
    insecure: bool,
    overwrite: bool,
    logger: logging.Logger,
) -> None:
    """파일을 다운로드한다.

    Args:
        url (str): 다운로드 URL.
        dest_path (Path): 저장 경로.
        insecure (bool): True면 SSL 인증서 검증을 비활성화한다.
        overwrite (bool): True면 기존 파일을 덮어쓴다.
        logger (logging.Logger): 로깅 객체.

    Returns:
        None.

    Raises:
        urllib.error.URLError: 네트워크 오류가 발생했을 때.
        OSError: 파일 쓰기 실패 시 발생한다.

    Side Effects:
        네트워크 요청 및 파일 쓰기를 수행한다.
    """
    if dest_path.exists() and not overwrite:
        logger.info("이미 파일이 있어 다운로드를 건너뜁니다: %s", dest_path)
        return

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "diffseqrec-downloader"})
    context = _build_ssl_context(insecure=insecure)

    logger.info("다운로드 시작: %s", url)
    with urllib.request.urlopen(request, context=context) as response, dest_path.open("wb") as out:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    logger.info("다운로드 완료: %s", dest_path)


def _extract_zip_member(
    archive_path: Path,
    member_path: str,
    *,
    output_path: Path,
    overwrite: bool,
    logger: logging.Logger,
) -> Path:
    """zip 파일에서 지정한 멤버를 추출한다.

    Args:
        archive_path (Path): zip 파일 경로.
        member_path (str): zip 내부 대상 경로.
        output_path (Path): 추출 파일 저장 경로.
        overwrite (bool): True면 기존 파일을 덮어쓴다.
        logger (logging.Logger): 로깅 객체.

    Returns:
        Path: 추출된 파일 경로.

    Raises:
        ValueError: zip 내부에 지정한 경로가 없을 때 발생한다.
        zipfile.BadZipFile: zip 파일이 손상된 경우 발생한다.
        OSError: 파일 쓰기 실패 시 발생한다.

    Side Effects:
        파일 시스템에 추출 파일을 생성한다.
    """
    if output_path.exists() and not overwrite:
        logger.info("이미 압축 해제된 파일이 있어 건너뜁니다: %s", output_path)
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as zf:
        if member_path not in zf.namelist():
            raise ValueError(f"zip 내부 경로를 찾을 수 없습니다: {member_path}")
        with zf.open(member_path) as src, output_path.open("wb") as dst:
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
    logger.info("압축 해제 완료: %s", output_path)
    return output_path


def _collect_user_events(
    interactions: Iterable[RawInteraction],
    *,
    min_rating: float | None,
) -> tuple[dict[int, list[tuple[int, int, int]]], int, int, int]:
    """상호작용을 사용자별 이벤트로 정리한다.

    Args:
        interactions (Iterable[RawInteraction]): 상호작용 스트림.
        min_rating (Optional[float]): 최소 평점 필터(없으면 미사용).

    Returns:
        tuple[Dict[int, list[tuple[int, int, int]]], int, int, int]:
            사용자별 (timestamp, order, item_id) 목록과 (user 수, item 수, 상호작용 수).

    Raises:
        없음.

    Side Effects:
        없음.
    """
    user_map: dict[str, int] = {}
    item_map: dict[str, int] = {}
    user_events: dict[int, list[tuple[int, int, int]]] = {}
    total = 0
    order_idx = 0

    for interaction in interactions:
        if min_rating is not None and interaction.rating is not None and interaction.rating < min_rating:
            order_idx += 1
            continue
        user_idx = user_map.setdefault(interaction.user_id, len(user_map) + 1)
        item_idx = item_map.setdefault(interaction.item_id, len(item_map) + 1)
        user_events.setdefault(user_idx, []).append((interaction.timestamp, order_idx, item_idx))
        total += 1
        order_idx += 1

    return user_events, len(user_map), len(item_map), total


def _write_sequences(
    user_events: dict[int, list[tuple[int, int, int]]],
    output_path: Path,
    *,
    include_timestamp: bool,
) -> None:
    """정렬된 시퀀스를 파일로 저장한다.

    Args:
        user_events (Dict[int, list[tuple[int, int, int]]]): 사용자별 이벤트.
        output_path (Path): 저장 경로.
        include_timestamp (bool): True면 timestamp를 함께 기록한다.

    Returns:
        None.

    Raises:
        OSError: 파일 쓰기가 실패할 때 발생한다.

    Side Effects:
        파일 시스템에 결과 파일을 생성한다.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for user_id in sorted(user_events.keys()):
            events = sorted(user_events[user_id], key=lambda x: (x[0], x[1]))
            for timestamp, _, item_id in events:
                if include_timestamp:
                    f.write(f"{user_id} {item_id} {timestamp}\n")
                else:
                    f.write(f"{user_id} {item_id}\n")


def _prepare_dataset(
    spec: DatasetSpec,
    *,
    output_dir: Path,
    raw_dir: Path,
    min_rating: float | None,
    include_timestamp: bool,
    insecure: bool,
    overwrite: bool,
    logger: logging.Logger,
) -> Path:
    """데이터셋을 다운로드하고 시퀀스 파일로 변환한다.

    Args:
        spec (DatasetSpec): 데이터셋 명세.
        output_dir (Path): 출력 디렉터리.
        raw_dir (Path): 원본 다운로드 디렉터리.
        min_rating (Optional[float]): 최소 평점 필터.
        include_timestamp (bool): True면 timestamp를 함께 기록한다.
        insecure (bool): True면 SSL 인증서 검증을 비활성화한다.
        overwrite (bool): True면 기존 파일을 덮어쓴다.
        logger (logging.Logger): 로깅 객체.

    Returns:
        Path: 생성된 txt 파일 경로.

    Raises:
        Exception: 다운로드/파싱/저장 중 발생한 예외를 그대로 전달한다.

    Side Effects:
        네트워크 요청 및 파일 쓰기를 수행한다.
    """
    raw_filename = spec.url.split("/")[-1]
    raw_path = raw_dir / spec.name / raw_filename
    _download_file(
        spec.url,
        raw_path,
        insecure=insecure,
        overwrite=overwrite,
        logger=logger,
    )

    if spec.archive_inner_path:
        extracted_path = raw_dir / spec.name / Path(spec.archive_inner_path).name
        data_path = _extract_zip_member(
            raw_path,
            spec.archive_inner_path,
            output_path=extracted_path,
            overwrite=overwrite,
            logger=logger,
        )
    else:
        data_path = raw_path

    # 1) 데이터 파싱 및 사용자 이벤트 구성
    user_events, num_users, num_items, total = _collect_user_events(
        spec.parser(data_path),
        min_rating=min_rating,
    )

    # 2) 사용자별 타임스탬프 정렬 후 저장
    output_path = output_dir / f"{spec.name}.txt"
    _write_sequences(user_events, output_path, include_timestamp=include_timestamp)

    logger.info(
        "변환 완료: %s (users=%d, items=%d, interactions=%d)",
        output_path,
        num_users,
        num_items,
        total,
    )
    return output_path


def _parse_args(args: Sequence[str]) -> argparse.Namespace:
    """CLI 인자를 파싱한다.

    Args:
        args (Sequence[str]): CLI 인자 목록.

    Returns:
        argparse.Namespace: 파싱된 인자 객체.

    Raises:
        SystemExit: 인자 검증이 실패하면 argparse가 발생시킨다.

    Side Effects:
        없음.
    """

    def _parse_min_rating(value: str) -> float | None:
        """
        --min-rating 값을 Optional[float]로 변환한다.

        Args:
            value (str): CLI에서 입력된 문자열 값.

        Returns:
            Optional[float]: 변환된 최소 평점 값. 'none'류 입력이면 None.

        Raises:
            ValueError: 숫자로 변환할 수 없는 값이 들어온 경우.

        Side Effects:
            없음.
        """
        lowered = value.strip().lower()
        if lowered in {"none", "null", "false", ""}:
            return None
        return float(value)

    parser = argparse.ArgumentParser(description="추천 데이터셋 다운로드/전처리 스크립트")
    # NOTE: --dataset choices는 DATASET_SPECS의 key로 결정된다.
    parser.add_argument(
        "--dataset",
        nargs="+",
        required=True,
        choices=sorted(DATASET_SPECS.keys()),
        help="다운로드할 데이터셋 이름",
    )
    parser.add_argument(
        "--amazon-variant",
        type=str,
        default="five_core",
        choices=["five_core", "full", "ratings_only"],
        help=(
            "Amazon(baby/beauty/sports/toys) 다운로드 버전. "
            "five_core는 SNAP(productGraph) k-core(=5) 리뷰(json.gz, *_5.json.gz), "
            "full은 원본 전체 리뷰(json.gz, *.json.gz)이며, "
            "ratings_only는 레거시 옵션명으로 full과 동일하게 동작한다."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data"), help="결과 txt 저장 경로")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="원본 다운로드 경로")
    parser.add_argument(
        "--min-rating",
        type=_parse_min_rating,
        default=None,
        help="최소 평점 필터(기본 미사용). 예: 4.0이면 rating >= 4.0만 남긴다. 비활성화하려면 'none'을 입력한다.",
    )
    parser.add_argument("--omit-timestamp", action="store_true", help="timestamp 없이 user item만 저장")
    parser.add_argument("--overwrite", action="store_true", help="이미 존재하는 파일을 덮어쓴다")
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="SSL 인증서 검증을 비활성화한다(로컬 인증서 문제 대응용)",
    )
    return parser.parse_args(args)


def main(args: Sequence[str]) -> None:
    """CLI 진입 함수.

    Args:
        args (Sequence[str]): CLI 인자 목록.

    Returns:
        None.

    Raises:
        Exception: 다운로드/전처리 중 발생한 예외를 그대로 전달한다.

    Side Effects:
        네트워크 요청 및 파일 쓰기를 수행한다.
    """
    logger = get_logger(name="download_data", log_dir=Path("log") / "download")
    config = _parse_args(args)

    try:
        include_timestamp = not config.omit_timestamp
        for dataset_name in config.dataset:
            base_spec = DATASET_SPECS[dataset_name]
            spec = _resolve_dataset_spec(dataset_name, base_spec, amazon_variant=config.amazon_variant)
            _prepare_dataset(
                spec,
                output_dir=config.output_dir,
                raw_dir=config.raw_dir,
                min_rating=config.min_rating,
                include_timestamp=include_timestamp,
                insecure=config.insecure,
                overwrite=config.overwrite,
                logger=logger,
            )
    except Exception:
        logger.exception("데이터셋 다운로드/전처리 중 오류 발생", exc_info=True)
        raise


if __name__ == "__main__":
    # 1) CLI 인자 파싱
    # 2) 데이터셋 다운로드/전처리 수행
    main(sys.argv[1:])
