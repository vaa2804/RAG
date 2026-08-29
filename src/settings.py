from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

# Определяем путь к текущему файлу и директории
current_file = Path(__file__).resolve()
current_dir = current_file.parent
env_path = current_dir.parent / ".env"  # Путь к файлу .env
print(current_file,current_dir,env_path)

class Settings(BaseSettings):
    LANGSMITH_TRACING: bool = True
    LANGSMITH_PROJECT: str = "RAG"
    PROXY_API_KEY: str
    LANGSMITH_ENDPOINT: str | None = None
    OPENROUTER_API_KEY: str
    LANGSMITH_API_KEY: str
    OPENAI_BASE_URL: str

    model_config = SettingsConfigDict(env_file=env_path, env_file_encoding="utf-8", extra = "ignore", )

settings = Settings()

if __name__ == "__main__":
    print(settings.model_dump())