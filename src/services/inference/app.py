"""Inference FastAPI 앱.

학습된 SASRec bundle을 로드해 단일 시퀀스 추천과 원본/수정 시퀀스 비교 엔드포인트를 제공한다.
환경변수로 데이터셋과 디바이스를 정하고, 서비스/로거를 singleton으로 캐시한다.
"""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException

from src.services.common import (
    HealthResponse,
    InferenceCompareRequest,
    InferenceCompareResponse,
    InferenceRecommendRequest,
    InferenceRecommendResponse,
    build_runtime_paths,
    load_bundle_runtime,
)
from src.services.inference.service import InferenceService
from src.utils.logger import get_logger


def _get_dataset_name() -> str:
    """Inference API 대상 데이터셋 이름을 반환한다.

    Args:
        없음.

    Returns:
        str: 대상 데이터셋 이름.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return os.getenv("SEQREC_DATASET", "ml-100k")


def _get_device_name() -> str:
    """Inference API 디바이스 설정을 반환한다.

    Args:
        없음.

    Returns:
        str: 디바이스 문자열.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    return os.getenv("SEQREC_SERVICE_DEVICE", "auto")


@lru_cache(maxsize=1)
def get_inference_service() -> InferenceService:
    """InferenceService singleton을 반환한다.

    Args:
        없음.

    Returns:
        InferenceService: 로드된 inference 서비스.

    Raises:
        FileNotFoundError: bundle 경로가 없을 때 발생한다.
        RuntimeError: 체크포인트 로딩이 실패할 때 발생한다.

    Side Effects:
        모델과 설정을 메모리에 적재한다.
    """
    dataset_name = _get_dataset_name()
    runtime_paths = build_runtime_paths(dataset_name=dataset_name)
    bundle_runtime = load_bundle_runtime(
        str(runtime_paths.inference_bundle_dir),
        device_name=_get_device_name(),
        checkpoint_path=runtime_paths.checkpoint_path,
    )
    return InferenceService(bundle_runtime=bundle_runtime)


@lru_cache(maxsize=1)
def get_logger_instance():
    """Inference API logger singleton을 반환한다.

    Args:
        없음.

    Returns:
        logging.Logger: inference API 로거.

    Raises:
        없음.

    Side Effects:
        로그 파일 핸들러를 초기화할 수 있다.
    """
    runtime_paths = build_runtime_paths(dataset_name=_get_dataset_name())
    return get_logger(
        name=f"inference_api_{runtime_paths.dataset_name}",
        log_dir=runtime_paths.project_root / "log" / "inference",
    )


app = FastAPI(title="SeqRec Inference API", version="0.1.0")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """헬스 체크 엔드포인트.

    GET `/health`. bundle을 로드해두기 위해 singleton을 한 번 깨운 뒤 상태를 반환한다.

    Args:
        없음.

    Returns:
        HealthResponse: 서비스 상태 응답(상태 코드 200).

    Raises:
        없음.

    Side Effects:
        bundle이 아직 로드 전이면 모델을 메모리에 적재한다.
    """
    service = get_inference_service()
    return HealthResponse(
        service="inference",
        status="ok",
        detail=f"bundle_loaded dataset={service.bundle_runtime.data_settings.dataset}",
    )


@app.post("/recommend", response_model=InferenceRecommendResponse)
def recommend(request: InferenceRecommendRequest) -> InferenceRecommendResponse:
    """단일 시퀀스 추천 엔드포인트.

    POST `/recommend`로 들어온 `InferenceRecommendRequest`를 받아 `InferenceRecommendResponse`를 반환한다.
    `get_inference_service()` singleton에서 모델을 꺼내 추론한다.

    Args:
        request: recommend 요청 모델.

    Returns:
        InferenceRecommendResponse: 추천 결과(상태 코드 200).

    Raises:
        HTTPException: 입력 검증 실패는 422, 그 밖의 추론 오류는 500으로 변환한다.

    Side Effects:
        로그를 기록할 수 있다.
    """
    logger = get_logger_instance()
    try:
        return get_inference_service().recommend(request)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception:
        logger.exception("Inference recommend 실행 중 오류가 발생했습니다.", exc_info=True)
        raise HTTPException(status_code=500, detail="Inference recommend 실행 중 오류가 발생했습니다.") from None


@app.post("/compare", response_model=InferenceCompareResponse)
def compare(request: InferenceCompareRequest) -> InferenceCompareResponse:
    """원본/수정 시퀀스 비교 엔드포인트.

    POST `/compare`로 들어온 `InferenceCompareRequest`를 받아 `InferenceCompareResponse`를 반환한다.
    `get_inference_service()` singleton에서 모델을 꺼내 두 시퀀스를 추론한다.

    Args:
        request: compare 요청 모델.

    Returns:
        InferenceCompareResponse: 비교 결과(상태 코드 200).

    Raises:
        HTTPException: 입력 검증 실패는 422, 그 밖의 추론 오류는 500으로 변환한다.

    Side Effects:
        로그를 기록할 수 있다.
    """
    logger = get_logger_instance()
    try:
        return get_inference_service().compare(request)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception:
        logger.exception("Inference compare 실행 중 오류가 발생했습니다.", exc_info=True)
        raise HTTPException(status_code=500, detail="Inference compare 실행 중 오류가 발생했습니다.") from None
