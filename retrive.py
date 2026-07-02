import os
import sys
from dotenv import load_dotenv
import chromadb
from langchain_chroma import Chroma
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

def run_semantic_search_test():
    # 1. Load API keys from the .env file
    load_dotenv()
    if not os.getenv("NVIDIA_API_KEY"):
        print("❌ Error: NVIDIA_API_KEY is missing from your .env file!")
        return

    # 2. Check if the database directory exists
    if not os.path.exists("/Users/hpffilms/Desktop/OOLKA_TAKE_3/chroma-data"):
        print("❌ Error: Local database directory './chroma-data' not found.")
        print("Please make sure you have run your 'ingest_data.py' script first.")
        return

    print("🤖 Initializing NVIDIA nv-embed-v1 model...")
    # 3. Initialize the identical embedding model used during ingestion
    embeddings = NVIDIAEmbeddings(model="nvidia/nv-embed-v1")
    
    print("💾 Connecting to local ChromaDB collection...")
    # 4. Point to the local directory where your vector data is stored
    chroma_client = chromadb.PersistentClient(path="/Users/hpffilms/Desktop/OOLKA_TAKE_3/chroma-data")
    vector_store = Chroma(
        client=chroma_client,
        collection_name="script_knowledge_base",
        embedding_function=embeddings,
    )

    print("\n--- Semantic Search Tester Ready ---")

    # 5. Define the prompt you want to test the database against
    test_prompt = "top scripts which commmunicates about credit score"
    
    print(f"🔍 Executing semantic search for: \"{test_prompt}\"")
    print("--------------------------------------------------")

    # 6. Perform similarity search (k=3 fetches the top 3 closest matching chunks)
    # You can also use similarity_search_with_score(test_prompt, k=3) if you want to see distance scores
    results = vector_store.similarity_search(test_prompt, k=10)

    # 7. Print out the retrieved chunks to inspect the data
    if not results:
        print("⚠️ No matching context chunks found in your database.")
        return

    print(f"✅ Retrieved {len(results)} matching chunks:\n")
    for i, doc in enumerate(results):
        print(f"=== [CHUNK {i + 1}] ===")
        # Print the source file path stored in the metadata during ingestion
        source_file = doc.metadata.get('source', 'Unknown Source')
        print(f"Source Document: {source_file}")
        print("Content:")
        print(doc.page_content)
        print("-" * 50 + "\n")

if __name__ == "__main__":
    run_semantic_search_test()