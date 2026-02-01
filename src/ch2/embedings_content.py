from dotenv import load_dotenv
import os
from google import genai  # Новий імпорт
from pinecone import Pinecone

load_dotenv()

class ChankEmbeding:
    def __init__(self):    
        self.google_key = os.getenv("GOOGLE_API_KEY")
        self.pinecone_key = os.getenv("PINECONE_API_KEY")

        # Ініціалізації Google
        self.google_client = genai.Client(api_key=self.google_key)
        
        # Pinecone
        self.pc = Pinecone(api_key=self.pinecone_key)
        self.index = self.pc.Index(host="https://ch2-5luuakm.svc.aped-4627-b74a.pinecone.io")

    def chanking(self, content_path):
        with open(content_path, 'r', encoding='utf-8') as file:
            text = file.read()
        CHUNK_SIZE = 1000
        # Створення чанків
        return [text[i:i+CHUNK_SIZE] for i in range(0, len(text), CHUNK_SIZE)]

    def upload_to_pinecone(self, chunks):
        print(f"Обробка {len(chunks)} чанків...")
        
        all_vectors = []
        for i, chunk in enumerate(chunks):
            # Ембедінг
            res = self.google_client.models.embed_content(
                model="text-embedding-004",
                contents=chunk, # Один рядок тексту
                config={'task_type': 'RETRIEVAL_DOCUMENT'}
            )
            
            all_vectors.append({
                "id": f"id_{i}", 
                "values": res.embeddings[0].values, # Масив чисел
                "metadata": {"text": chunk} # Оригінальний текст
            })

        # --- Завантаження пакетами (Batching) ---
        batch_size = 100  # Відправляємо по 100 чанків за раз
        for i in range(0, len(all_vectors), batch_size):
            batch = all_vectors[i : i + batch_size]
            # Завантаження в Pinecon
            self.index.upsert(vectors=batch)
            print(f"Завантажено пакет: {i} - {i + len(batch)}")

        print("Всі дані успішно завантажені в Pinecone!")

# Запуск
if __name__ == "__main__":
    test = ChankEmbeding()
    list_chank = test.chanking("llm.txt")
    test.upload_to_pinecone(list_chank)
