import chromadb

def verify_chroma_data():
    print("🔌 Connecting to local ChromaDB...")
    
    # 1. Connect to the same local folder where you saved the data
    chroma_client = chromadb.PersistentClient(path="/Users/hpffilms/Desktop/OOLKA_TAKE_3/chroma-data")
    
    # 2. Get your specific collection


    try:
        collection = chroma_client.get_collection(name="script_knowledge_base")
    except Exception as e:
        print("❌ Error: Collection not found. Did the ingestion script run successfully?")
        return

    # 3. Retrieve all the stored data (or you can limit it using limit=5)
    print("📥 Fetching data from the database...\n")
    results = collection.get(include=["documents", "metadatas"])
    
    # 4. Count and display the results
    total_chunks = len(results["ids"])
    print(f"✅ Found {total_chunks} total chunks in the database.\n")
    
    # 5. Print out the first 3 chunks to verify the text looks correct
    limit =  total_chunks
    for i in range(limit):
        print(f"--- Chunk {i + 1} (ID: {results['ids'][i]}) ---")
        
        # Print where the chunk came from if metadata is available
        if results["metadatas"][i] and "source" in results["metadatas"][i]:
            print(f"Source File: {results['metadatas'][i]['source']}")
            
        print(f"Content: {results['documents'][i]}\n")

if __name__ == "__main__":
    verify_chroma_data()