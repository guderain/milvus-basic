import os
from typing import List, Dict, Any

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pymilvus import MilvusClient

COLLECTION_NAME = "ai_diary2"
VECTOR_DIM = 1024


def get_embedding(embeddings: OpenAIEmbeddings, text: str) -> List[float]:
    return embeddings.embed_query(text)


def retrieve_docs(
    milvus_client: MilvusClient,
    embeddings: OpenAIEmbeddings,
    query: str,
    top_k: int = 2,
) -> List[Dict[str, Any]]:
    query_vector = get_embedding(embeddings, query)
    result = milvus_client.search(
        collection_name=COLLECTION_NAME,
        data=[query_vector],
        anns_field="vector",
        search_params={"metric_type": "COSINE", "params": {"nprobe": 10}},
        limit=top_k,
        output_fields=["id", "content", "date", "mood", "tags"],
    )
    return result[0] if result else []


def rag_answer(query: str, top_k: int = 2) -> str:
    load_dotenv()

    embedding_model_name = os.getenv("EMBEDDINGS_MODEL_NAME")
    if not embedding_model_name:
        raise ValueError("EMBEDDINGS_MODEL_NAME is not set")

    embeddings = OpenAIEmbeddings(
        model=embedding_model_name,
        api_key=os.getenv("QWEN_API_KEY"),
        base_url=os.getenv("QWEN_BASE_URL2"),
        dimensions=VECTOR_DIM,
        tiktoken_enabled=False,
        check_embedding_ctx_length=False,
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.5,
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
    )

    milvus_client = MilvusClient(uri="http://localhost:19530")
    docs = retrieve_docs(milvus_client, embeddings, query, top_k)
    if not docs:
        return "抱歉，我暂时没有找到相关的日记内容。"

    context_rows = []
    for idx, item in enumerate(docs, 1):
        entity = item.get("entity", {})
        context_rows.append(
            "\n".join(
                [
                    f"[日记 {idx}]",
                    f"日期: {entity.get('date')}",
                    f"心情: {entity.get('mood')}",
                    f"标签: {entity.get('tags')}",
                    f"内容: {entity.get('content')}",
                ]
            )
        )
    context = "\n\n".join(context_rows)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是一个温暖、贴心的 AI 日记助手。你需要基于检索到的日记内容回答用户问题。",
            ),
            (
                "human",
                """请根据以下日记内容回答问题。

日记内容:
{context}

用户问题:
{question}

回答要求:
1. 如果日记中有相关信息，请给出具体、温和、有同理心的回答。
2. 可以综合多篇日记总结趋势。
3. 如果信息不足，请明确说明缺失信息。""",
            ),
        ]
    )

    chain = prompt | llm
    response = chain.invoke({"context": context, "question": query})
    content = response.content
    return content if isinstance(content, str) else str(content)


def main() -> None:
    answer = rag_answer("我最近做了什么让我感觉开心的事情？", top_k=2)
    print(answer)


if __name__ == "__main__":
    main()
