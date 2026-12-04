import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
            api_key=os.environ["GRAPHRAG_API_KEY"],
                base_url=os.environ["GRAPHRAG_API_BASE"],
                )

# 测试 LLM
response = client.chat.completions.create(
            model=os.environ["GRAPHRAG_CHAT_MODEL"],
                messages=[
                            {"role": "user", "content": "Reply with OK."}
                                ],
                    max_tokens=128,
                    )

print("LLM:", response.choices[0].message.content)

# 测试 Embedding
response = client.embeddings.create(
            model=os.environ["GRAPHRAG_EMBEDDING_MODEL"],
                input=["GraphRAG authorization consistency"],
                )

print("Embedding dimension:", len(response.data[0].embedding))
