import "dotenv/config";
import { MilvusClient } from '@zilliz/milvus2-sdk-node';

const COLLECTION_NAME = 'ai_diary';

const client = new MilvusClient({
  address: 'localhost:19530'
});

async function main() {
    try {
       await client.connectPromise;
       console.log("Connected to Milvus");

        // 删除单条数据
        console.log('del one diary entry...');

        const delId = 'diary_005';

        const result = await client.delete({
            collection_name: COLLECTION_NAME,
            filter: `id == '${delId}'`,
        });

        console.log(`✓ Deleted diary entry: ${delId}`);

        // 删除多条数据
        console.log('del multiple diary entries...');

        const delIds = ['diary_003', 'diary_002'];
        const idsStr = delIds.map(id => `"${id}"`).join(', ');

        const deleteResult = await client.delete({
            collection_name: COLLECTION_NAME,
            filter: `id in [${idsStr}]`,
        });

        console.log(`✓ Deleted ${deleteResult.delete_cnt} diary entries`);

        // 条件删除
        const condition = `mood == "sad"`;
        const conditionResult = await client.delete({
            collection_name: COLLECTION_NAME,
            filter: condition,
        });

        console.log(`✓ Deleted ${conditionResult.delete_cnt} record(s) with mood="sad"\n`);
        
    } catch (error) {
        console.error("Error:", error.message);
    }
}

main();