import os
from typing import List, Dict, Any

from dotenv import load_dotenv
from openai import OpenAI
from pymilvus import MilvusClient

COLLECTION_NAME = "ai_diary2"
VECTOR_DIM = 1024


def get_embedding(client: OpenAI, text: str) -> List[float]:
    model_name = os.getenv("EMBEDDINGS_MODEL_NAME")
    if not model_name:
        raise ValueError("EMBEDDINGS_MODEL_NAME is not set")
    response = client.embeddings.create(
        model=model_name,
        input=text,
        dimensions=VECTOR_DIM,
    )
    return response.data[0].embedding


def main() -> None:
    load_dotenv()

    embedding_client = OpenAI(
        api_key=os.getenv("QWEN_API_KEY"),
        base_url=os.getenv("QWEN_BASE_URL2"),
    )
    milvus_client = MilvusClient(uri="http://localhost:19530")

    updated_content: Dict[str, Any] = {
        "id": "diary_001",
        "content": "It rained all day, and I felt stressed and lonely.",
        "date": "2026-01-10",
        "mood": "sad",
        "tags": ["life", "rain", "stress"],
    }
    updated_content["vector"] = get_embedding(embedding_client, updated_content["content"])

    result = milvus_client.upsert(
        collection_name=COLLECTION_NAME,
        data=[updated_content],
    )
    print(f"Updated rows: {result.get('upsert_count', 0)}")


if __name__ == "__main__":
    main()
