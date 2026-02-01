from src.ch2.ask_embedding import EmbeddingAsk
from src.ch2.base_gemini_pinecone import BaseGeminiPinecone


user_prompt = "Tell me about space exploration on the Moon and Mars."

sr = EmbeddingAsk()
match = sr.semantic_search(user_prompt, 1)
##top_score = match[0]['score']
top_text = match[0]['metadata']['text'].strip()

augmented_input=user_prompt + " " + top_text

gg = BaseGeminiPinecone()
client = gg.google_client

def call_gpt4_with_full_text(itext, model,
                             system_instruction,
                             temperature,
                             beginning_prompt):
    prompt = f"{beginning_prompt}:\n{itext}"
    
    try:
        response = client.models.generate_content(
            model=model,
            config={
                "system_instruction": system_instruction,
                "temperature": temperature,
            },
            contents=prompt,
        )
        return response.text
    except Exception as e:
        return f"Помилка при виклику API: {e}"


gimini_response = call_gpt4_with_full_text(
    augmented_input,
    beginning_prompt = "Please summarize or elaborate on the following content:\n",
    system_instruction = "You are a space exploration expert.",
    model = "gemini-2.5-flash",
    temperature = 0.1,)


print("RESPONSE:", gimini_response)
print("CONTEXT:", top_text)
