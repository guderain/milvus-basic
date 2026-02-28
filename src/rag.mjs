import "dotenv/config";
import { MilvusClient, MetricType } from "@zilliz/milvus2-sdk-node";
import { ChatOpenAI, OpenAIEmbeddings } from "@langchain/openai";

const COLLECTION_NAME = "ai_diary";
const VECTOR_DIM = 1024;

const model = new ChatOpenAI({
  temperature: 0.5,
  apiKey: process.env.OPENAI_API_KEY,
  configuration: {
    baseURL: process.env.OPENAI_BASE_URL,
  },
});

const embeddings = new OpenAIEmbeddings({
  model: process.env.EMBEDDINGS_MODEL_NAME,
  apiKey: process.env.QWEN_API_KEY,
  configuration: {
    baseURL: process.env.QWEN_BASE_URL2,
  },
  dimensions: VECTOR_DIM,
});

const client = new MilvusClient({
  address: "localhost:19530",
});

async function getEmbeddings(text) {
  const result = await embeddings.embedQuery(text);
  return result;
}

// 从milvus中检索相关文档
async function retrieveDocs(query, topK = 2) {
  try {
    // query的向量
    const queryVector = await getEmbeddings(query);

    // 执行搜索
    const searchResult = await client.search({
      collection_name: COLLECTION_NAME,
      vector: queryVector,
      limit: topK,
      metric_type: MetricType.COSINE,
      output_fields: ["id", "content", "date", "mood", "tags"],
    });

    return searchResult.results;
  } catch (error) {
    console.error("Error:", error.message);
    return [];
  }
}

// rag回答
async function ragAnswer(query, topK = 2) {
  try {
    console.log(`用户问题: ${query}`);
    console.log("=".repeat(30));

    // 1.检索
    const retrieveResult = await retrieveDocs(query, topK);
    if (retrieveResult.length === 0) {
      return "抱歉，我找不到相关的日记。";
    } // 2. 打印检索到的日记及相似度

    retrieveResult.forEach((diary, i) => {
      console.log(`\n[日记 ${i + 1}] 相似度: ${diary.score.toFixed(4)}`);
      console.log(`日期: ${diary.date}`);
      console.log(`心情: ${diary.mood}`);
      console.log(`标签: ${diary.tags?.join(", ")}`);
      console.log(`内容: ${diary.content}`);
    });

    // 3. 构建上下文
    const context = retrieveResult
      .map((diary, i) => {
        return `[日记 ${i + 1}]
             日期: ${diary.date}
             心情: ${diary.mood}
             标签: ${diary.tags?.join(", ")}
             内容: ${diary.content}`;
      })
      .join("\n\n"); // 4. 构建 prompt

    const prompt = `你是一个温暖贴心的 AI 日记助手。基于用户的日记内容回答问题，用亲切自然的语言。

请根据以下日记内容回答问题：
${context}

用户问题: ${query}

回答要求：
1. 如果日记中有相关信息，请结合日记内容给出详细、温暖的回答
2. 可以总结多篇日记的内容，找出共同点或趋势
3. 如果日记中没有相关信息，请温和地告知用户
4. 用第一人称"你"来称呼日记的作者
5. 回答要有同理心，让用户感到被理解和关心

AI 助手的回答:`;

    // 5. 生成回答
    const response = await model.invoke(prompt);
    return response.content;
  } catch (error) {
    console.error("回答问题时出错:", error.message);
    return "抱歉，处理您的问题时出现了错误。";
  }
}

async function main() {
    try {
        await client.connectPromise;

        await ragAnswer("我最近做了什么让我感到快乐的事情？", 2);
    } catch (error) {
        console.error("Error:", error.message);
    }
}

main();
