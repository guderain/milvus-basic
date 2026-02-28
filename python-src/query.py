import os
from typing import List

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from pymilvus import MilvusClient

COLLECTION_NAME = "ai_diary2"
VECTOR_DIM = 1024


def build_embeddings() -> OpenAIEmbeddings:
    model_name = os.getenv("EMBEDDINGS_MODEL_NAME")
    if not model_name:
        raise ValueError("EMBEDDINGS_MODEL_NAME is not set")
    return OpenAIEmbeddings(
        model=model_name,
        api_key=os.getenv("QWEN_API_KEY"),
        base_url=os.getenv("QWEN_BASE_URL2"),
        dimensions=VECTOR_DIM,
        tiktoken_enabled=False,
        check_embedding_ctx_length=False,
    )


def get_embedding(embeddings: OpenAIEmbeddings, text: str) -> List[float]:
    return embeddings.embed_query(text)


def main() -> None:
    load_dotenv()

    embeddings = build_embeddings()
    milvus_client = MilvusClient(uri="http://localhost:19530")

    query = "I want to read diary entries about outdoor activities."
    query_vector = get_embedding(embeddings, query)

    result = milvus_client.search(
        collection_name=COLLECTION_NAME,
        data=[query_vector],
        anns_field="vector",
        search_params={"metric_type": "COSINE", "params": {"nprobe": 10}},
        limit=2,
        output_fields=["id", "content", "date", "mood", "tags"],
    )

    hits = result[0] if result else []
    print(f"Found {len(hits)} results.")
    for idx, item in enumerate(hits, 1):
        entity = item.get("entity", {})
        print(f"{idx}. score={item.get('distance', 0):.4f}")
        print(f"   id={entity.get('id')}")
        print(f"   date={entity.get('date')}")
        print(f"   mood={entity.get('mood')}")
        print(f"   tags={entity.get('tags')}")
        print(f"   content={entity.get('content')}")


if __name__ == "__main__":
    main()
