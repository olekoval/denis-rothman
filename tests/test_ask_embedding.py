from src.ch2.ask_embedding import EmbeddingAsk  # Шлях від кореня проекту


def test_semantic_search():
    sa = EmbeddingAsk()
    query = "Tell me about space exploration on the Moon and Mars."
    top_k = 3
    res = sa.semantic_search(query, top_k)
    
    assert isinstance(res['matches'], list)
    assert (len(res['matches']) <= top_k and len(res['matches']) > 0)
