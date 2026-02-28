from pymilvus import MilvusClient

COLLECTION_NAME = "ai_diary2"


def main() -> None:
    client = MilvusClient(uri="http://localhost:19530")

    one_id = "diary_005"
    one_result = client.delete(
        collection_name=COLLECTION_NAME,
        filter=f"id == '{one_id}'",
    )
    print(f"Deleted one entry: {one_id} ({one_result.get('delete_count', 0)} row)")

    many_ids = ["diary_003", "diary_002"]
    ids_str = ", ".join(f"'{item}'" for item in many_ids)
    many_result = client.delete(
        collection_name=COLLECTION_NAME,
        filter=f"id in [{ids_str}]",
    )
    print(f"Deleted multiple entries: {many_result.get('delete_count', 0)} rows")

    condition_result = client.delete(
        collection_name=COLLECTION_NAME,
        filter='mood == "sad"',
    )
    print(f"Deleted by condition(mood == sad): {condition_result.get('delete_count', 0)} rows")


if __name__ == "__main__":
    main()
