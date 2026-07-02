import os
import chromadb

def print_all_collections():
    # 1. Point to your local database directory
    db_path = "/Users/hpffilms/Desktop/OOLKA_TAKE_3/chroma-data"
    
    if not os.path.exists(db_path):
        print(f"❌ Error: The directory '{db_path}' does not exist yet. Run your ingestion script first!")
        return

    print("🔌 Connecting to local ChromaDB...")
    chroma_client = chromadb.PersistentClient(path=db_path)
    
    # 2. Retrieve the list of all collections from the client
    collections = chroma_client.list_collections()
    
    # 3. Print out the names found
    if not collections:
        print("⚠️ Connected successfully, but found 0 collections inside this database.")
        return

    print(f"✅ Success! Found {len(collections)} collection(s):")
    print("------------------------------------------------")
    for i, col in enumerate(collections):
        # col.name gives you the exact string you need for your code
        print(f" [{i + 1}] Collection Name: {col.name}")
    print("------------------------------------------------")

if __name__ == "__main__":
    print_all_collections()