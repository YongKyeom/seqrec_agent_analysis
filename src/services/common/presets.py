"""preset manifest와 case 파일을 읽는 모듈.

family별 preset case 존재 여부를 요약하고, 단일 preset case payload를 읽어
미리 정의한 사례 시퀀스를 제공한다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class PresetCatalogSummary:
    """preset catalog 요약 정보.

    Args:
        dataset: 데이터셋 이름.
        status: 현재 preset 준비 상태.
        families: family 요약 목록.
        candidate_users: 대표 사용자 후보 목록.
        available_cases: 실제로 읽을 수 있는 preset case 요약 목록.

    Returns:
        없음.

    Raises:
        없음.

    Side Effects:
        없음.
    """

    dataset: str
    status: str
    families: list[dict[str, object]]
    candidate_users: list[dict[str, object]]
    available_cases: list[dict[str, object]] = field(default_factory=list)


class PresetStore:
    """preset manifest와 case 디렉터리를 읽는 저장소."""

    def __init__(self, manifest_path: Path) -> None:
        """PresetStore를 초기화한다.

        Args:
            manifest_path: preset manifest JSON 경로.

        Returns:
            None.

        Raises:
            FileNotFoundError: 파일이 없을 때 발생한다.
            json.JSONDecodeError: JSON 파싱이 실패할 때 발생한다.

        Side Effects:
            manifest 파일을 읽는다.
        """
        self.manifest_path = manifest_path
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    def summarize(self) -> PresetCatalogSummary:
        """현재 preset catalog 상태를 요약한다.

        Args:
            없음.

        Returns:
            PresetCatalogSummary: family별 case 존재 여부를 포함한 요약.

        Raises:
            없음.

        Side Effects:
            preset 디렉터리를 읽는다.
        """
        families: list[dict[str, object]] = []
        available_cases: list[dict[str, object]] = []
        for family in self.manifest.get("families", []):
            family_path = Path(str(family["path"]))
            case_files = sorted(family_path.glob("**/*.json"))
            family_case_summaries: list[dict[str, object]] = []
            for case_file in case_files:
                case_payload = json.loads(case_file.read_text(encoding="utf-8"))
                case_summary = {
                    "preset_id": str(
                        case_payload.get(
                            "preset_id",
                            case_file.relative_to(self.manifest_path.parent).with_suffix("").as_posix(),
                        )
                    ),
                    "family_id": str(case_payload.get("family_id", family["family_id"])),
                    "case_id": str(case_payload.get("case_id", case_file.stem)),
                    "case_title": str(case_payload.get("case_title", case_file.stem)),
                    "summary": str(case_payload.get("summary", "preset case 요약이 없습니다.")),
                    "preset_user_id": str(case_payload.get("preset_user_id", case_file.parent.name)),
                    "raw_user_id": str(case_payload.get("raw_user_id", "-")),
                    "user_group": str(case_payload.get("user_group", "unknown")),
                    "focus_genre": case_payload.get("focus_genre"),
                    "tags": list(case_payload.get("analysis_tags", [])),
                }
                family_case_summaries.append(case_summary)
                available_cases.append(case_summary)
            families.append(
                {
                    "family_id": family["family_id"],
                    "description": family["description"],
                    "case_schema_version": family["case_schema_version"],
                    "available_case_count": len(case_files),
                    "available": bool(case_files),
                    "available_cases": family_case_summaries,
                }
            )

        return PresetCatalogSummary(
            dataset=str(self.manifest["dataset"]),
            status=str(self.manifest.get("status", "unknown")),
            families=families,
            candidate_users=list(self.manifest.get("candidate_users", [])),
            available_cases=available_cases,
        )

    def load_preset_case(self, preset_id: str) -> dict[str, object] | None:
        """단일 preset case 파일을 읽는다.

        Args:
            preset_id: `family/user/case` 형식 preset 식별자.

        Returns:
            dict[str, object] | None: case JSON이 있으면 payload, 없으면 None.

        Raises:
            json.JSONDecodeError: JSON 파싱이 실패할 때 발생한다.

        Side Effects:
            case 파일을 읽을 수 있다.
        """
        preset_path = self.manifest_path.parent / f"{preset_id}.json"
        if not preset_path.exists():
            return None
        return json.loads(preset_path.read_text(encoding="utf-8"))


@lru_cache(maxsize=2)
def load_preset_store(manifest_path: str) -> PresetStore:
    """PresetStore singleton을 로드한다.

    Args:
        manifest_path: manifest JSON 경로 문자열.

    Returns:
        PresetStore: 로드된 preset 저장소.

    Raises:
        FileNotFoundError: manifest 파일이 없을 때 발생한다.
        json.JSONDecodeError: manifest 파싱이 실패할 때 발생한다.

    Side Effects:
        manifest 파일을 읽는다.
    """
    return PresetStore(Path(manifest_path))
