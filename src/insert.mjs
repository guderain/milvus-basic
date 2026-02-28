import "dotenv/config";
import { OpenAIEmbeddings } from "@langchain/openai";
import { MilvusClient, DataType, IndexType, MetricType } from "@zilliz/milvus2-sdk-node";

const COLLECTION_NAME = "ai_diary";
// 向量长度为1024，向量长度的意思是向量中包含的元素个数
const VECTOR_DIM = 1024;

const embeddings = new OpenAIEmbeddings({
  model: process.env.EMBEDDINGS_MODEL_NAME,
  apiKey: process.env.QWEN_API_KEY,
  configuration: {
//     baseURL: process.env.OPENAI_BASE_URL
       baseURL: process.env.QWEN_BASE_URL2,
  },
  dimensions: VECTOR_DIM,
});

const client = new MilvusClient({
  address: "localhost:19530",
});

// 获取文本的向量
async function getEmbeddings(text) {
  const embedding = await embeddings.embedQuery(text);
  return embedding;
}

async function main() {
  try {
    await client.connectPromise;
    console.log("Connected to Milvus");

    // 创建集合
    await client.createCollection({
      collection_name: COLLECTION_NAME,
      fields: [
        {
          name: "id",
          data_type: DataType.VarChar,
          max_length: 50,
          is_primary_key: true,
        },
        { name: "vector", data_type: DataType.FloatVector, dim: VECTOR_DIM },
        { name: "content", data_type: DataType.VarChar, max_length: 5000 },
        { name: "date", data_type: DataType.VarChar, max_length: 50 },
        { name: "mood", data_type: DataType.VarChar, max_length: 50 },
        {
          name: "tags",
          data_type: DataType.Array,
          element_type: DataType.VarChar,
          max_capacity: 10,
          max_length: 50,
        },
      ],
    });
    console.log("collection created successfully");

    // 创建索引，加速查询
    await client.createIndex({
      collection_name: COLLECTION_NAME,
      field_name: "vector",
      // IVF_FLAT 会先把向量分桶（nlist），查询时只搜部分桶，延迟更低。
      index_type: IndexType.IVF_FLAT,
      // 余弦相似度 适合文本搜索，适合图像搜索的是欧氏距离即L2距离
      metric_type: MetricType.COSINE,
      params: { nlist: 1024 },
    });
    console.log("index created successfully");

    // 加载集合
    await client.loadCollection({ collection_name: COLLECTION_NAME });
    console.log("collection loaded successfully");

    // 插入数据
    console.log("\nInserting diary entries...");
    const diaryContents = [
      {
        id: "diary_001",
        content:
          "今天天气很好，去公园散步了，心情愉快。看到了很多花开了，春天真美好。",
        date: "2026-01-10",
        mood: "happy",
        tags: ["生活", "散步"],
      },
      {
        id: "diary_002",
        content:
          "今天工作很忙，完成了一个重要的项目里程碑。团队合作很愉快，感觉很有成就感。",
        date: "2026-01-11",
        mood: "excited",
        tags: ["工作", "成就"],
      },
      {
        id: "diary_003",
        content:
          "周末和朋友去爬山，天气很好，心情也很放松。享受大自然的感觉真好。",
        date: "2026-01-12",
        mood: "relaxed",
        tags: ["户外", "朋友"],
      },
      {
        id: "diary_004",
        content:
          "今天学习了 Milvus 向量数据库，感觉很有意思。向量搜索技术真的很强大。",
        date: "2026-01-12",
        mood: "curious",
        tags: ["学习", "技术"],
      },
      {
        id: "diary_005",
        content:
          "晚上做了一顿丰盛的晚餐，尝试了新菜谱。家人都说很好吃，很有成就感。",
        date: "2026-01-13",
        mood: "proud",
        tags: ["美食", "家庭"],
      },
    ];

    console.log('generating embeddings...');
    const diaryData = await Promise.all(
        diaryContents.map(async (diary) => ({
            ...diary,
            vector: await getEmbeddings(diary.content),
        }))
    );

    const insertResult = await client.insert({
        collection_name: COLLECTION_NAME,
        data: diaryData,
    });

    console.log(`✓ Inserted ${insertResult.insert_cnt} records\n`);
  } catch (error) {
    console.error("Error:", error.message);
  }
}

main();
