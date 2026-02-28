import os
from typing import List, Dict, Any

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from pymilvus import MilvusClient, DataType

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
        # 禁用tiktoken，因为tiktoken会自动截断文本，导致向量长度不一致
        tiktoken_enabled=False,
        # 禁用检查上下文长度，因为检查上下文长度会导致向量长度不一致
        check_embedding_ctx_length=False,
    )


def get_embedding(embeddings: OpenAIEmbeddings, text: str) -> List[float]:
    return embeddings.embed_query(text)


def ensure_collection(client: MilvusClient) -> None:
    if client.has_collection(collection_name=COLLECTION_NAME):
        return

    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field(
        field_name="id",
        datatype=DataType.VARCHAR,
        max_length=50,
        is_primary=True,
    )
    schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=VECTOR_DIM)
    schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=5000)
    schema.add_field(field_name="date", datatype=DataType.VARCHAR, max_length=50)
    schema.add_field(field_name="mood", datatype=DataType.VARCHAR, max_length=50)
    schema.add_field(
        field_name="tags",
        datatype=DataType.ARRAY,
        element_type=DataType.VARCHAR,
        max_capacity=10,
        max_length=50,
    )

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="vector",
        index_type="IVF_FLAT",
        metric_type="COSINE",
        params={"nlist": 1024},
    )

    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
        index_params=index_params,
    )


def main() -> None:
    load_dotenv()

    embeddings = build_embeddings()
    milvus_client = MilvusClient(uri="http://localhost:19530")

    ensure_collection(milvus_client)
    milvus_client.load_collection(collection_name=COLLECTION_NAME)

    diary_entries: List[Dict[str, Any]] = [
        {
            "id": "diary_001",
            "content": "The weather was great today. I walked in the park and felt happy.",
            "date": "2026-01-10",
            "mood": "happy",
            "tags": ["life", "walk"],
        },
        {
            "id": "diary_002",
            "content": "Work was busy, but I finished an important milestone with my team.",
            "date": "2026-01-11",
            "mood": "excited",
            "tags": ["work", "milestone"],
        },
        {
            "id": "diary_003",
            "content": "I went hiking with friends this weekend. It was relaxing.",
            "date": "2026-01-12",
            "mood": "relaxed",
            "tags": ["outdoor", "friends"],
        },
        {
            "id": "diary_004",
            "content": "I studied Milvus today and found vector search very interesting.",
            "date": "2026-01-12",
            "mood": "curious",
            "tags": ["learning", "tech"],
        },
        {
            "id": "diary_005",
            "content": "I cooked dinner tonight and my family liked it.",
            "date": "2026-01-13",
            "mood": "proud",
            "tags": ["food", "family"],
        },
    ]

    print("Generating embeddings and inserting data...")
    payload: List[Dict[str, Any]] = []
    for row in diary_entries:
        payload.append({**row, "vector": get_embedding(embeddings, row["content"])})

    result = milvus_client.insert(collection_name=COLLECTION_NAME, data=payload)
    print(f"Inserted {result.get('insert_count', 0)} records.")


if __name__ == "__main__":
    main()
