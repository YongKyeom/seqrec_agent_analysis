"""SASRec 학습 파이프라인 CLI 진입점.

설정 YAML과 CLI 인자를 읽어 디바이스를 정하고 학습 파이프라인을 실행한다.
`python -m src.training.run_train_sasrec` 형태로 호출한다.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import torch

from src.training.config import load_data_settings, load_sasrec_settings
from src.training.pipeline import run_training_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_CONFIG = PROJECT_ROOT / "config" / "dataset" / "ml-100k" / "data_settings.yaml"
DEFAULT_MODEL_CONFIG = PROJECT_ROOT / "config" / "dataset" / "ml-100k" / "sasrec_settings.yaml"
DEFAULT_RESULT_ROOT = PROJECT_ROOT / "result"
DEFAULT_ANALYSIS_ROOT = PROJECT_ROOT / "result" / "analysis" / "presets"


def _resolve_device(device_name: str) -> torch.device:
    """실행 디바이스를 결정한다.

    Args:
        device_name: `auto`, `cpu`, `cuda`, `mps` 중 하나.

    Returns:
        torch.device: 선택된 디바이스.

    Raises:
        ValueError: 지원하지 않는 디바이스 문자열일 때 발생한다.

    Side Effects:
        없음.
    """
    normalized = device_name.lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if normalized == "cuda":
        return torch.device("cuda")
    if normalized == "cpu":
        return torch.device("cpu")
    if normalized == "mps":
        return torch.device("mps")
    raise ValueError(f"지원하지 않는 device입니다: {device_name}")


def _parse_args(args: Sequence[str]) -> argparse.Namespace:
    """CLI 인자를 파싱한다.

    Args:
        args: 원시 CLI 인자.

    Returns:
        argparse.Namespace: 파싱된 인자 객체.

    Raises:
        SystemExit: argparse 검증이 실패할 때 발생한다.

    Side Effects:
        없음.
    """
    parser = argparse.ArgumentParser(description="MovieLens 100K SASRec 학습/평가 파이프라인")
    parser.add_argument("--data-config", type=Path, default=DEFAULT_DATA_CONFIG, help="data_settings.yaml 경로")
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG, help="sasrec_settings.yaml 경로")
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT, help="result 루트 경로")
    parser.add_argument(
        "--analysis-root",
        type=Path,
        default=DEFAULT_ANALYSIS_ROOT,
        help="preset manifest를 저장할 result/analysis/presets 경로",
    )
    parser.add_argument("--seed", type=int, default=2026, help="재현성 시드")
    parser.add_argument("--device", type=str, default="auto", help="실행 디바이스(auto/cpu/cuda/mps)")
    parser.add_argument("--overwrite-data", action="store_true", help="canonical/raw 파일을 다시 생성한다")
    parser.add_argument("--insecure-download", action="store_true", help="다운로드 SSL 검증을 비활성화한다")
    parser.add_argument("--num-epochs", type=int, default=None, help="YAML epoch 수를 덮어쓴다")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader worker 수를 덮어쓴다")
    parser.add_argument("--preset-candidate-count", type=int, default=9, help="preset manifest 대표 사용자 수")
    return parser.parse_args(args)


def main(args: Sequence[str] | None = None) -> None:
    """CLI 진입점이다.

    Args:
        args: CLI 인자 목록. None이면 argparse 기본 동작을 사용한다.

    Returns:
        None.

    Raises:
        Exception: 학습 파이프라인 실행 중 발생한 예외를 그대로 전달한다.

    Side Effects:
        데이터 다운로드와 학습 실행, 산출물 저장을 수행한다.
    """
    parsed = _parse_args(args if args is not None else sys.argv[1:])
    data_settings = load_data_settings(parsed.data_config)
    sasrec_settings = load_sasrec_settings(parsed.model_config)

    run_training_pipeline(
        data_settings=data_settings,
        sasrec_settings=sasrec_settings,
        data_config_path=parsed.data_config,
        model_config_path=parsed.model_config,
        project_root=PROJECT_ROOT,
        result_root=parsed.result_root,
        analysis_root=parsed.analysis_root,
        seed=parsed.seed,
        device=_resolve_device(parsed.device),
        overwrite_data=parsed.overwrite_data,
        insecure_download=parsed.insecure_download,
        num_epochs_override=parsed.num_epochs,
        num_workers_override=parsed.num_workers,
        preset_candidate_count=parsed.preset_candidate_count,
    )


if __name__ == "__main__":
    main()
