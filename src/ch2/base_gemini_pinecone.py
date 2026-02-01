import os
from dotenv import load_dotenv
import google.genai as genai
from pinecone import Pinecone

load_dotenv()

class BaseGeminiPinecone:
    """Базовий клас для ініціалізації клієнтів"""
    def __init__(self, pinecone_index_host: str = None):
        # Отримуємо ключі один раз для всіх нащадків
        self.google_key = os.getenv("GOOGLE_API_KEY")
        self.pinecone_key = os.getenv("PINECONE_API_KEY")

        # Ініціалізація Google та Pinecone
        self.google_client = genai.Client(api_key=self.google_key)
        self.pc = Pinecone(api_key=self.pinecone_key)
        self.index = self.pc.Index(
            host=pinecone_index_host or "https://ch2-5luuakm.svc.aped-4627-b74a.pinecone.io"
            )
