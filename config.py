from __future__ import annotations
 
from pydantic_settings import BaseSettings, SettingsConfigDict
 
 
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
 
    # Redis
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_password: str = ""
    redis_db: int = 0
 
    # LiteLLM proxy
    litellm_proxy_url: str = "http://localhost:4000"
    litellm_master_key: str = "sk-gateway-dev"
 
    # HITL
    hitl_timeout_seconds: int = 300
    hitl_high_risk_tools: list[str] = [
        "db_write",
        "db_delete",
        "send_email",
        "execute_code",
        "file_write",
        "api_post",
    ]
 
    # Dispatcher thresholds
    complexity_simple_threshold: float = 0.35
    complexity_complex_threshold: float = 0.70
 
    # Loop detection
    loop_window_size: int = 5          # last N responses to examine
    loop_ngram_size: int = 4           # n-gram token size for hashing
    loop_similarity_threshold: float = 0.80
 
    # Queue
    queue_poll_interval_ms: int = 50
    max_queue_size: int = 10_000
 
 
settings = Settings()