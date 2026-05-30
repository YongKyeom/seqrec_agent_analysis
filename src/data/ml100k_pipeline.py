"""MovieLens 100K 원본을 학습용 canonical 시퀀스로 정규화하는 모듈.

zip 다운로드와 추출, 사용자·아이템 인덱스 재부여, 시간순 시퀀스 정렬을 담당한다.
학습과 분석 코드가 공유하는 시퀀스 데이터의 기준 파일을 만든다.
"""

from __future__ import annotations

import csv
import ssl
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from src.utils.logger import get_logger

MOVIELENS_100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
MOVIELENS_100K_ARCHIVE_NAME = "ml-100k.zip"
MOVIELENS_100K_INTERACTION_MEMBER = "ml-100k/u.data"
MOVIELENS_100K_ITEM_MEMBER = "ml-100k/u.item"


@dataclass(frozen=True)
class InteractionRecord:
    """MovieLens 100K 원본 상호작용 레코드.

    Args:
        raw_user_id: 원본 사용자 ID.
        raw_item_id: 원본 아이템 ID.
        rating: 명시적 평점.
        timestamp: Unix timestamp.
        source_order: 동일 timestamp에서 원본 순서를 보존하기 위한 인덱스.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    raw_user_id: str
    raw_item_id: str
    rating: float
    timestamp: int
    source_order: int


@dataclass(frozen=True)
class UserSequence:
    """정규화 후 사용자별 시퀀스 정보.

    Args:
        user_index: 모델 학습에 사용하는 사용자 인덱스.
        raw_user_id: MovieLens 원본 사용자 ID.
        item_indices: 시간순 아이템 인덱스 시퀀스.
        raw_item_ids: 시간순 원본 아이템 ID 시퀀스.
        timestamps: 시간순 timestamp 시퀀스.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    user_index: int
    raw_user_id: str
    item_indices: list[int]
    raw_item_ids: list[str]
    timestamps: list[int]


@dataclass(frozen=True)
class PreparedML100KDataset:
    """학습 직전에 사용할 MovieLens 100K 정규화 결과.

    Args:
        canonical_path: canonical interaction sequence 파일 경로.
        raw_archive_path: 다운로드한 zip 경로.
        raw_interactions_path: 추출한 `u.data` 경로.
        raw_items_path: 추출한 `u.item` 경로.
        user_sequences: 사용자별 정규화 시퀀스.
        raw_user_to_index: 원본 사용자 ID -> 모델 인덱스 매핑.
        user_index_to_raw: 모델 사용자 인덱스 -> 원본 ID 매핑.
        raw_item_to_index: 원본 아이템 ID -> 모델 인덱스 매핑.
        item_index_to_raw: 모델 아이템 인덱스 -> 원본 ID 매핑.
        stats: 정규화 요약 통계.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    canonical_path: Path
    raw_archive_path: Path
    raw_interactions_path: Path
    raw_items_path: Path
    user_sequences: dict[int, UserSequence]
    raw_user_to_index: dict[str, int]
    user_index_to_raw: dict[int, str]
    raw_item_to_index: dict[str, int]
    item_index_to_raw: dict[int, str]
    stats: dict[str, int | str]


def _build_ssl_context(*, insecure: bool) -> ssl.SSLContext | None:
    """SSL 컨텍스트를 생성한다.

    Args:
        insecure: True면 인증서 검증을 비활성화한다.

    Returns:
        ssl.SSLContext | None: 비활성화 설정이 필요할 때만 컨텍스트를 반환한다.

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


def _download_binary(url: str, destination: Path, *, overwrite: bool, insecure: bool) -> Path:
    """바이너리 파일을 다운로드한다.

    Args:
        url: 다운로드 URL.
        destination: 저장 경로.
        overwrite: True면 기존 파일을 덮어쓴다.
        insecure: True면 SSL 인증서 검증을 비활성화한다.

    Returns:
        Path: 저장된 파일 경로.

    Raises:
        urllib.error.URLError: 네트워크 다운로드가 실패할 때 발생한다.
        OSError: 파일 쓰기가 실패할 때 발생한다.

    Side Effects:
        네트워크 요청과 파일 쓰기를 수행한다.
    """
    if destination.exists() and not overwrite:
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "seqrec-agent-analysis"})
    context = _build_ssl_context(insecure=insecure)

    with urllib.request.urlopen(request, context=context) as response, destination.open("wb") as file_obj:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            file_obj.write(chunk)

    return destination


def _extract_zip_member(archive_path: Path, member_path: str, destination: Path, *, overwrite: bool) -> Path:
    """zip 내부 멤버를 추출한다.

    Args:
        archive_path: zip 파일 경로.
        member_path: zip 내부 대상 경로.
        destination: 추출 결과 저장 경로.
        overwrite: True면 기존 파일을 덮어쓴다.

    Returns:
        Path: 추출된 파일 경로.

    Raises:
        ValueError: zip 내부 대상 경로가 없을 때 발생한다.
        zipfile.BadZipFile: zip 파일이 손상됐을 때 발생한다.
        OSError: 파일 쓰기가 실패할 때 발생한다.

    Side Effects:
        파일 시스템에 추출 파일을 생성한다.
    """
    if destination.exists() and not overwrite:
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as zip_file:
        if member_path not in zip_file.namelist():
            raise ValueError(f"zip 내부 경로를 찾을 수 없습니다: {member_path}")

        with zip_file.open(member_path) as source, destination.open("wb") as output:
            while True:
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)

    return destination


def ensure_ml100k_raw_files(
    *,
    raw_root: Path,
    overwrite: bool = False,
    insecure: bool = False,
) -> tuple[Path, Path, Path]:
    """MovieLens 100K 원본 파일을 준비한다.

    Args:
        raw_root: 원본 파일을 둘 루트 디렉터리.
        overwrite: True면 다운로드 및 추출 파일을 덮어쓴다.
        insecure: True면 SSL 인증서 검증을 비활성화한다.

    Returns:
        tuple[Path, Path, Path]: `(zip, u.data, u.item)` 경로를 반환한다.

    Raises:
        urllib.error.URLError: 다운로드가 실패할 때 발생한다.
        zipfile.BadZipFile: 압축 해제가 실패할 때 발생한다.
        OSError: 파일 쓰기가 실패할 때 발생한다.

    Side Effects:
        네트워크 요청과 파일 생성을 수행한다.
    """
    dataset_root = raw_root / "ml-100k"
    archive_path = dataset_root / MOVIELENS_100K_ARCHIVE_NAME
    interactions_path = dataset_root / "u.data"
    items_path = dataset_root / "u.item"

    _download_binary(
        MOVIELENS_100K_URL,
        archive_path,
        overwrite=overwrite,
        insecure=insecure,
    )
    _extract_zip_member(
        archive_path,
        MOVIELENS_100K_INTERACTION_MEMBER,
        interactions_path,
        overwrite=overwrite,
    )
    _extract_zip_member(
        archive_path,
        MOVIELENS_100K_ITEM_MEMBER,
        items_path,
        overwrite=overwrite,
    )
    return archive_path, interactions_path, items_path


def _iter_interactions(interactions_path: Path) -> Iterator[InteractionRecord]:
    """`u.data` 파일을 순회한다.

    Args:
        interactions_path: `u.data` 경로.

    Returns:
        Iterator[InteractionRecord]: 원본 상호작용 이터레이터.

    Raises:
        ValueError: 행 포맷이 예상과 다를 때 발생한다.

    Side Effects:
        파일을 읽는다.
    """
    with interactions_path.open("r", encoding="utf-8") as file_obj:
        reader = csv.reader(file_obj, delimiter="\t")
        for source_order, row in enumerate(reader):
            if len(row) != 4:
                raise ValueError(f"MovieLens 100K 상호작용 포맷이 예상과 다릅니다: {row}")
            raw_user_id, raw_item_id, rating_str, timestamp_str = row
            yield InteractionRecord(
                raw_user_id=raw_user_id,
                raw_item_id=raw_item_id,
                rating=float(rating_str),
                timestamp=int(timestamp_str),
                source_order=source_order,
            )


def _build_user_sequences(
    interactions: list[InteractionRecord],
) -> tuple[dict[int, UserSequence], dict[str, int], dict[int, str], dict[str, int], dict[int, str]]:
    """정규화된 사용자 시퀀스와 ID 매핑을 생성한다.

    Args:
        interactions: raw canonical 기준 상호작용 목록.

    Returns:
        tuple[dict[int, UserSequence], dict[str, int], dict[int, str], dict[str, int], dict[int, str]]:
            사용자 시퀀스와 사용자/아이템 양방향 매핑을 반환한다.

    Raises:
        ValueError: 사용자 시퀀스 생성 결과가 비어 있을 때 발생한다.

    Side Effects:
        없음.
    """
    raw_user_to_index: dict[str, int] = {}
    raw_item_to_index: dict[str, int] = {}
    user_index_to_raw: dict[int, str] = {}
    item_index_to_raw: dict[int, str] = {}
    grouped_events: dict[int, list[tuple[int, int, int, str]]] = defaultdict(list)

    # official 실험 환경과 동일하게 user/item 인덱스는 "파일 첫 등장 순서"로 부여한다.
    for record in interactions:
        user_index = raw_user_to_index.setdefault(record.raw_user_id, len(raw_user_to_index) + 1)
        item_index = raw_item_to_index.setdefault(record.raw_item_id, len(raw_item_to_index) + 1)
        user_index_to_raw[user_index] = record.raw_user_id
        item_index_to_raw[item_index] = record.raw_item_id
        grouped_events[user_index].append((record.timestamp, record.source_order, item_index, record.raw_item_id))

    user_sequences = {
        user_index: UserSequence(
            user_index=user_index,
            raw_user_id=user_index_to_raw[user_index],
            item_indices=[event[2] for event in sorted(grouped_events[user_index], key=lambda value: (value[0], value[1]))],
            raw_item_ids=[event[3] for event in sorted(grouped_events[user_index], key=lambda value: (value[0], value[1]))],
            timestamps=[event[0] for event in sorted(grouped_events[user_index], key=lambda value: (value[0], value[1]))],
        )
        for user_index in sorted(grouped_events)
    }

    if not user_sequences:
        raise ValueError("정규화된 사용자 시퀀스가 비어 있습니다.")

    return user_sequences, raw_user_to_index, user_index_to_raw, raw_item_to_index, item_index_to_raw


def _write_canonical_sequence(path: Path, user_sequences: dict[int, UserSequence]) -> Path:
    """canonical interaction sequence 파일을 저장한다.

    Args:
        path: 출력 파일 경로.
        user_sequences: 사용자별 정규화 시퀀스.

    Returns:
        Path: 저장된 canonical 파일 경로.

    Raises:
        OSError: 파일 쓰기가 실패할 때 발생한다.

    Side Effects:
        파일 시스템에 canonical sequence 파일을 생성한다.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file_obj:
        for user_index in sorted(user_sequences):
            sequence = user_sequences[user_index]
            for item_index, timestamp in zip(sequence.item_indices, sequence.timestamps, strict=True):
                file_obj.write(f"{user_index} {item_index} {timestamp}\n")

    return path


def prepare_ml100k_dataset(
    *,
    canonical_path: Path,
    raw_root: Path,
    min_user_interactions: int,
    min_item_interactions: int,
    overwrite: bool = False,
    insecure: bool = False,
    log_dir: Path | None = None,
) -> PreparedML100KDataset:
    """MovieLens 100K를 raw canonical sequence로 정규화한다.

    Args:
        canonical_path: canonical interaction sequence 파일 경로.
        raw_root: 원본 zip 및 추출 파일 경로.
        min_user_interactions: 학습 단계에서 사용할 사용자 최소 상호작용 수 메타데이터.
        min_item_interactions: 학습 단계에서 사용할 아이템 최소 상호작용 수 메타데이터.
        overwrite: True면 기존 다운로드/추출/출력 파일을 덮어쓴다.
        insecure: True면 SSL 인증서 검증을 비활성화한다.
        log_dir: 로그 파일 저장 디렉터리.

    Returns:
        PreparedML100KDataset: 정규화 결과와 ID 매핑을 반환한다.

    Raises:
        Exception: 다운로드, 파싱, 정규화, 저장 중 발생한 예외를 그대로 전달한다.

    Side Effects:
        네트워크 요청과 파일 생성을 수행한다.
    """
    logger = get_logger(name="ml100k_pipeline", log_dir=log_dir)

    try:
        archive_path, interactions_path, items_path = ensure_ml100k_raw_files(
            raw_root=raw_root,
            overwrite=overwrite,
            insecure=insecure,
        )

        # 원본 상호작용 전체를 시간순 raw canonical로 정규화한다.
        raw_interactions = list(_iter_interactions(interactions_path))

        # raw canonical 기준 user/item 매핑을 보존하고, 학습용 k-core는 split 단계로 미룬다.
        user_sequences, raw_user_to_index, user_index_to_raw, raw_item_to_index, item_index_to_raw = _build_user_sequences(
            raw_interactions
        )
        _write_canonical_sequence(canonical_path, user_sequences)

        total_interactions = sum(len(sequence.item_indices) for sequence in user_sequences.values())
        stats: dict[str, int | str] = {
            "dataset": "ml-100k",
            "num_users": len(user_sequences),
            "num_items": len(item_index_to_raw),
            "num_interactions": total_interactions,
            "requested_min_user_interactions": min_user_interactions,
            "requested_min_item_interactions": min_item_interactions,
        }
        logger.info(
            "MovieLens 100K raw canonical 생성 완료: users=%d items=%d interactions=%d canonical=%s",
            stats["num_users"],
            stats["num_items"],
            stats["num_interactions"],
            canonical_path,
        )

        return PreparedML100KDataset(
            canonical_path=canonical_path,
            raw_archive_path=archive_path,
            raw_interactions_path=interactions_path,
            raw_items_path=items_path,
            user_sequences=user_sequences,
            raw_user_to_index=raw_user_to_index,
            user_index_to_raw=user_index_to_raw,
            raw_item_to_index=raw_item_to_index,
            item_index_to_raw=item_index_to_raw,
            stats=stats,
        )
    except Exception:
        logger.exception("MovieLens 100K 정규화 중 오류가 발생했습니다.", exc_info=True)
        raise
