from functools import lru_cache
import os
from pathlib import Path

from pydantic import BaseModel


class Settings(BaseModel):
    api_base_url: str
    request_timeout_seconds: float
    default_store_id: str
    cors_origins: list[str]
    gemini_api_key: str | None
    gemini_model: str
    # 기본 모델이 503/429로 계속 실패할 때 한 번 더 시도하는 모델(비우면 사용 안 함)
    gemini_fallback_model: str | None
    embedding_model: str
    # 임베딩 전용 API 키(무료 티어). 있으면 임베딩은 Vertex 대신 이 키로 부른다
    # (Vertex 임베딩은 분당 5회 제한이라, 챗봇 답은 Vertex·임베딩만 API 키로 분리).
    embed_api_key: str | None
    embed_api_model: str
    vertex_project: str | None
    vertex_location: str
    auth_required: bool
    firebase_project_id: str | None
    firebase_credentials_path: Path | None
    internal_api_key: str | None
    kakao_skill_token: str | None
    store_directory_raw: str | None
    session_ttl_seconds: float
    sgis_consumer_key: str | None
    sgis_consumer_secret: str | None
    vision_scene_url: str
    scene_request_timeout_seconds: float

    @property
    def use_vertex(self) -> bool:
        """Vertex AI를 쓸지 여부. 프로젝트가 지정돼 있으면 Vertex, 아니면 API 키."""
        return bool(self.vertex_project)


@lru_cache
def get_settings() -> Settings:
    base_url = os.getenv("AICC_API_BASE_URL", "http://localhost:8000")
    cors_origins = [
        origin.strip()
        for origin in os.getenv("AICC_CORS_ORIGINS", "http://localhost:5173").split(",")
        if origin.strip()
    ]
    use_vertex = bool(os.getenv("AICC_VERTEX_PROJECT"))
    default_model = "gemini-2.5-flash" if use_vertex else "gemini-flash-lite-latest"
    firebase_credentials = os.getenv("FIREBASE_CREDENTIALS")
    return Settings(
        api_base_url=base_url.rstrip("/"),
        request_timeout_seconds=float(os.getenv("AICC_REQUEST_TIMEOUT_SECONDS", "5")),
        default_store_id=os.getenv("AICC_DEFAULT_STORE_ID", "store-001"),
        cors_origins=cors_origins,
        gemini_api_key=os.getenv("GOOGLE_API_KEY"),
        gemini_model=os.getenv("AICC_GEMINI_MODEL", default_model),
        gemini_fallback_model=(
            os.getenv("AICC_GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite").strip() or None
        ),
        embedding_model=os.getenv("AICC_EMBEDDING_MODEL", "text-multilingual-embedding-002"),
        embed_api_key=os.getenv("AICC_EMBED_API_KEY"),
        embed_api_model=os.getenv("AICC_EMBED_API_MODEL", "gemini-embedding-001"),
        vertex_project=os.getenv("AICC_VERTEX_PROJECT"),
        vertex_location=os.getenv("AICC_VERTEX_LOCATION", "us-central1"),
        auth_required=os.getenv("AUTH_REQUIRED", "false").lower()
        in {"1", "true", "yes", "on"},
        firebase_project_id=os.getenv("FIREBASE_PROJECT_ID"),
        firebase_credentials_path=(
            Path(firebase_credentials) if firebase_credentials else None
        ),
        internal_api_key=os.getenv("INTERNAL_API_KEY"),
        # 카카오 스킬 웹훅은 손님용이라 firebase 로그인이 없다. 대신 공유 토큰으로
        # 아무나 못 부르게 막는다. 비워두면(개발 편의) 토큰 검사를 건너뛴다.
        kakao_skill_token=os.getenv("AICC_KAKAO_SKILL_TOKEN") or None,
        # 공용 채널이 안내할 매장 목록(JSON). 여러 매장이면 손님이 대화에서 고른다.
        store_directory_raw=os.getenv("AICC_STORE_DIRECTORY") or None,
        # 유저별 선택 매장을 기억하는 시간(초). 기본 30분.
        session_ttl_seconds=float(os.getenv("AICC_SESSION_TTL_SECONDS", "1800")),
        sgis_consumer_key=os.getenv("AICC_SGIS_CONSUMER_KEY"),
        sgis_consumer_secret=os.getenv("AICC_SGIS_CONSUMER_SECRET"),
        vision_scene_url=os.getenv(
            "AICC_VISION_SCENE_URL",
            "http://host.docker.internal:8200/internal/scene-suggestions",
        ),
        scene_request_timeout_seconds=float(
            os.getenv("AICC_SCENE_REQUEST_TIMEOUT_SECONDS", "120")
        ),
    )
