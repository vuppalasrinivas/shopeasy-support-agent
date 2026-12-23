from app.config import Settings


def test_embedding_dim_follows_active_provider():
    s = Settings(_env_file=None, ollama_embedding_dim=768, voyage_embedding_dim=1024)
    assert s.embedding_dim == 768
    assert s.model_copy(update={"embedding_provider": "voyage"}).embedding_dim == 1024
