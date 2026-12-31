import os

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "PodMemory"
    debug: bool = False
    openrouter_api_key: str = os.environ.get("OPENROUTER_API_KEY", "")
    groq_api_key: str = os.environ.get("GROQ_API_KEY", "")
    llm_model: str = "nvidia/nemotron-3-nano-30b-a3b:free"

    apiaifree_only: bool = False
    vireonix_enabled: bool = False
    groq_analysis_enabled: bool = False
    groq_analysis_key: str = Field(default="", repr=False, exclude=True)

    @property
    def groq_analysis_available(self) -> bool:
        return self.groq_analysis_enabled and bool(self.groq_analysis_key.strip())

    model_config = {"env_prefix": "PM_"}


settings = Settings()
