from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from ask_emdedding import EmbeddingAsk # файл ch2\ask_embedding.py

app = FastAPI()
search_service = EmbeddingAsk() 

@app.get("/", response_class=HTMLResponse)
async def main_page():
    return """
    <html>
        <head><title>Gemini + Pinecone Search</title></head>
        <body>
            <h2>Семантичний пошук по базі даних</h2>
            <form action="/search" method="post">
                <input type="text" name="query" placeholder="Введіть запит (напр. про Марс)..." style="width:300px">
                <button type="submit">Знайти</button>
            </form>
        </body>
    </html>
    """

@app.post("/search")
async def search(query: str = Form(...)):
    # Викликаємо ваш новий метод
    raw_results = search_service.semantic_search(query)
    
    # Формуємо красиву відповідь
    response_html = f"<h3>Результати для: {query}</h3><ul>"
    for match in raw_results['matches']:
        text = match['metadata'].get('text', 'Текст не знайдено')
        score = round(match['score'], 4)
        response_html += f"<li><b>[Схожість: {score}]</b>: {text}</li>"
    response_html += "</ul><a href='/'>Назад</a>"
    
    return HTMLResponse(content=response_html)
