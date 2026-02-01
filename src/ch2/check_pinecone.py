import os
from dotenv import load_dotenv
from pinecone import Pinecone

def check_db_status():
    load_dotenv()
    pinecone_key = os.getenv("PINECONE_API_KEY")
    host = "https://ch2-5luuakm.svc.aped-4627-b74a.pinecone.io"

    pc = Pinecone(api_key=pinecone_key)
    index = pc.Index(host=host)

    stats = index.describe_index_stats()
    total_vectors = stats['total_vector_count']
    dimension = stats['dimension']
    namespaces = stats.get('namespaces', {})

    print(f"✅ Статус: Підключено")
    print(f"📊 Загальна кількість векторів: {total_vectors}")
    print(f"📏 Розмірність (Dimension): {dimension}")
  
    if total_vectors > 0:
        print("\n🔎 Отримання зразка даних (перші 2 вектори):")
        # Оскільки ми знаємо формат id_0, id_1, можемо їх дістати напряму
        fetch_response = index.fetch(ids=["id_0", "id_1"])
        
        for v_id, data in fetch_response['vectors'].items():
            text_snippet = data['metadata'].get('text', 'Метадані відсутні')[:100]
            print(f"🔹 [{v_id}]: {text_snippet}...")
    else:
        print("\n⚠️ Індекс порожній. Датасет ще не завантажено.")

        
if __name__ == "__main__":
    check_db_status()
