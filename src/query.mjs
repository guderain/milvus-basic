import "dotenv/config";
import { MilvusClient, MetricType } from "@zilliz/milvus2-sdk-node";
import { OpenAIEmbeddings } from "@langchain/openai";

const COLLECTION_NAME = "ai_diary";
const VECTOR_DIM = 1024;

const embeddings = new OpenAIEmbeddings({
  apiKey: process.env.QWEN_API_KEY,
  model: process.env.EMBEDDINGS_MODEL_NAME,
  configuration: {
    baseURL: process.env.QWEN_BASE_URL2,
  },
  dimensions: VECTOR_DIM,
});

const client = new MilvusClient({
  address: "localhost:19530",
});

async function getEmbeddings(text) {
  // embedQuery 将文本转换为向量
  const result = await embeddings.embedQuery(text);
  return result;
}

async function main() {
  try {
    console.log("connecting to Milvus...");
    await client.connectPromise;
    console.log("Connected to Milvus");

    // 向量搜索
    const query = "我想看看关于户外活动的日记";
    console.log(`Query: ${query}`);

    const queryVector = await getEmbeddings(query);
    const searchResult = await client.search({
      collection_name: COLLECTION_NAME,
      // 查询向量
      vector: queryVector,
      // limit: 2 表示返回2条结果
      limit: 2,
      // 余弦相似度 适合文本搜索，适合图像搜索的是欧氏距离即L2距离
      metric_type: MetricType.COSINE,
      // 输出字段
      output_fields: ["id", "content", "date", "mood", "tags"],
    });

    console.log(`Found ${searchResult.results.length} results:\n`);

    searchResult.results.forEach((item, index) => {
      console.log(`${index + 1}. [Score: ${item.score.toFixed(4)}]`);
      console.log(`   ID: ${item.id}`);
      console.log(`   Date: ${item.date}`);
      console.log(`   Mood: ${item.mood}`);
      console.log(`   Tags: ${item.tags?.join(", ")}`);
      console.log(`   Content: ${item.content}\n`);
    });
  } catch (error) {
    console.error("Error:", error.message);
  }
}

main();
