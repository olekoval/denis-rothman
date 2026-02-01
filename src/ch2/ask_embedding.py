from src.ch2.base_gemini_pinecone import BaseGeminiPinecone

class EmbeddingAsk(BaseGeminiPinecone):
    def embedding_ask(self, texts):
        """
        Універсальний метод ембедінгу текста: приймає str або list[str]
        Працює для Google-моделі.
        """
        # 1. Перетворюємо рядок у список для однакової обробки, як у вашому прикладі
        if isinstance(texts, str):
            texts = [texts]
        
        # 2. Очищуємо кожен текст від переносів рядків
        texts = [t.replace("\n", " ") for t in texts]

        # 3. Отримуємо об'єкт  від моделі Google
        res = self.google_client.models.embed_content(
            model="text-embedding-004",
            contents=texts,
            config={'task_type': 'RETRIEVAL_QUERY'}
        )
        
        # 4. Повертаємо список ембедінгів (якщо на вході був список) 
        # або один масив (якщо на вході був один рядок)
        embeddings = [e.values for e in res.embeddings]
        
        return embeddings[0] if len(embeddings) == 1 else embeddings

    # Додаємо метод семантичного пошуку
    def semantic_search(self, query_text: str, top_k: int = 3):
        """
        Метод перетворює текст запиту на вектор і шукає схожі записи в Pinecone.
        Виконує семантичний пошук у Pinecone за текстовим запитом.
        """
        # Отримуємо вектор запиту
        query_vector = self.embedding_ask(query_text)
        
        # Виконуємо пошук у Pinecone
        results = self.index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
            include_values=True
        )
        return results['matches'] # список словників виду {'id':...,'score':...,
        # 'values':[...], 'metadata':{'text':...}}                        

if __name__ == "__main__":

    sa = EmbeddingAsk()
    query = "Tell me about space exploration on the Moon and Mars."
    result = sa.semantic_search(query, 3)
    print(result[0]['metadata']['text'])

##    first_match_text = result['matches'][0]['metadata']['text']
##
##    print("--- ОЧИЩЕНИЙ ВИВІД ---")
##    print(first_match_text)
##
##    print(f"--- РЕЗУЛЬТАТИ ПОШУКУ ДЛЯ: '{query}' ---")
##    
##    for i, match in enumerate(result['matches']):
##        print(f"\n[Збіг №{i}] (Score: {match['score']:.4f})")
##        print(f"ID: {match['id']}")
##        print(f"Текст: {match['metadata']['text'][:150]}...") # виводимо перші 150 символів














    
