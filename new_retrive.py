import os
import sys
from dotenv import load_dotenv
import chromadb
from langchain_chroma import Chroma
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

def run_interactive_retriever():
    # 1. Load API keys from the .env file
    load_dotenv()
    if not os.getenv("NVIDIA_API_KEY"):
        print("❌ Error: NVIDIA_API_KEY is missing from your .env file!")
        return

    # 2. Check if the database folder actually exists
    db_path = "/Users/hpffilms/Desktop/OOLKA_TAKE_3/chroma-data"
    if not os.path.exists(db_path):
        print(f"❌ Error: Local database directory '{db_path}' not found.")
        print("Please ensure you have run your ingestion script first to create the database.")
        return

    print("🤖 Initializing NVIDIA nv-embed-v1 embedding model...")
    embeddings = NVIDIAEmbeddings(model="nvidia/nv-embed-v1")
    
    print("💾 Connecting to local ChromaDB collection...")
    chroma_client = chromadb.PersistentClient(path=db_path)
    vector_store = Chroma(
        client=chroma_client,
        collection_name="script_knowledge_base",
        embedding_function=embeddings,
    )

    print("\n==================================================")
    print("🚀 Semantic Search Retrieval Engine is Active!")
    print("Type your query below to see what chunks get retrieved.")
    print("Type 'exit' or 'quit' to stop the script.")
    print("==================================================\n")

    # 3. Enter an interactive loop to accept user prompts
    while True:
        try:
            user_prompt = input("🔍 Enter your search prompt: ").strip()
            
            # Check for exit commands
            if user_prompt.lower() in ['exit', 'quit', 'q']:
                print("\n👋 Exiting retrieval engine. Happy coding!")
                break
                
            if not user_prompt:
                continue

            print(f"\n🔎 Searching database for matches...")
            print("-" * 60)

            # 4. Perform the semantic similarity search
            # k=3 tells Chroma to fetch the top 3 most relevant text fragments
            results = vector_store.similarity_search(user_prompt, k=10)

            # 5. Display the matching results
            if not results:
                print("⚠️ No matching context chunks found in your vector store for this prompt.\n")
                continue

            print(f"✅ Retrieved {len(results)} matching chunks:\n")
            
            for i, doc in enumerate(results):
                print(f"--- [ MATCH {i + 1} ] ---")
                # Pull the source filename saved in the metadata during ingestion
                source_file = doc.metadata.get('source', 'Unknown Document Source')
                print(f"Source File: {source_file}")
                print("Content:")
                print(doc.page_content.strip())
                print("-" * 60 + "\n")
                
        except KeyboardInterrupt:
            # Clean exit on Ctrl+C
            print("\n\n👋 Exiting retrieval engine. Happy coding!")
            break
        except Exception as e:
            print(f"❌ An error occurred during search: {e}\n")

if __name__ == "__main__":
    run_interactive_retriever()