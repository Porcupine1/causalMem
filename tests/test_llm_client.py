import os
import tempfile
from pathlib import Path

from causalmem.llm_client import CachedOpenAIClient


def test_cached_openai_client_reads_local_dotenv_without_export():
    original_key = os.environ.pop("OPENAI_API_KEY", None)
    original_cwd = Path.cwd()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            os.chdir(tmp_path)
            Path(".env").write_text("OPENAI_API_KEY='test-key'\n", encoding="utf-8")

            client = CachedOpenAIClient(cache_path=tmp_path / "cache.jsonl")

            assert client.api_key == "test-key"
    finally:
        os.chdir(original_cwd)
        if original_key is not None:
            os.environ["OPENAI_API_KEY"] = original_key
