import os

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "PodMemory"
    debug: bool = False
    openrouter_api_key: str = os.environ.get("OPENROUTER_API_KEY", "")
    groq_api_key: str = os.environ.get("GROQ_API_KEY", "")
    llm_model: str = "nvidia/nemotron-3-nano-30b-a3b:free"

    vireonix_enabled: bool = False
    groq_analysis_enabled: bool = False
    groq_analysis_key: str = Field(default="", repr=False, exclude=True)

    llm7_enabled: bool = False
    llm7_token: str = Field(default="", repr=False, exclude=True)
    llm7_models: str = ""

    @property
    def groq_analysis_available(self) -> bool:
        return self.groq_analysis_enabled and bool(self.groq_analysis_key.strip())

    @property
    def llm7_allowed_models(self) -> list[str]:
        if not (self.llm7_enabled and self.llm7_token.strip()):
            return []
        return [m.strip() for m in self.llm7_models.split(",") if m.strip()]

    model_config = {"env_prefix": "PM_"}


settings = Settings()
