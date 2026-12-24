import pytest

from rag_engine.ingestion.config import IngestionConfig


def test_reads_limits_from_the_environment():
    config = IngestionConfig.from_env({"RAGFORGE_MAX_FILE_MB": "2", "RAGFORGE_MAX_PAGES": "7"})
    assert config.max_file_bytes == 2 * 1024 * 1024
    assert config.max_pages == 7
    assert config.max_characters == IngestionConfig().max_characters


@pytest.mark.parametrize("value", ["0", "-1", "ten", "1.5", ""])
def test_rejects_unusable_limits_naming_the_variable(value):
    with pytest.raises(ValueError, match="RAGFORGE_MAX_FILE_MB"):
        IngestionConfig.from_env({"RAGFORGE_MAX_FILE_MB": value})
