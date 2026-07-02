import os
from dotenv import load_dotenv
import chromadb
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

def run_directory_ingestion():
    # 1. Load API keys from the .env file
    load_dotenv()
    if not os.getenv("NVIDIA_API_KEY"):
        print("❌ Error: NVIDIA_API_KEY is missing from your .env file!")
        return

    # 2. Verify that the root data folder exists
    root_data_dir = "data"
    if not os.path.exists(root_data_dir):
        print(f"⚠️ Error: The root '{root_data_dir}/' directory does not exist. Please create it and add your 3 folders.")
        return

    print("🤖 Initializing NVIDIA nv-embed-v1 model...")
    embeddings = NVIDIAEmbeddings(model="nvidia/nv-embed-v1")
    
    print("💾 Connecting to local persistent vector database...")
    chroma_client = chromadb.PersistentClient(path="./chroma-data")
    vector_store = Chroma(
        client=chroma_client,
        collection_name="script_knowledge_base",
        embedding_function=embeddings,
    )
    CHROMA_DB_PATH = "/Users/hpffilms/Desktop/OOLKA_TAKE_3/chroma-data"
    COLLECTION_NAME = "script_knowledge_base"
    CSV_FILE_PATH ="/Users/hpffilms/Desktop/OOLKA_TAKE_3/DATA/PRODUCT/oolkapersonas - oolkapersonas.csv"
    print(f"📄 Loading CSV from: {CSV_FILE_PATH}")
    
    # 1. Load the CSV Data
    try:
        # CSVLoader converts each row of the CSV into a single text document
        # format: "ColumnA: ValueA\nColumnB: ValueB"
        loader = CSVLoader(file_path=CSV_FILE_PATH, encoding="utf-8")
        csv_documents = loader.load()
        print(f"✅ Loaded {len(csv_documents)} rows from the CSV.")
    except Exception as e:
        print(f"❌ Failed to load CSV: {e}")
        return

    # 2. Initialize NVIDIA Embeddings
    print("🧠 Booting NVIDIA Embedding Engine (nv-embed-v1)...")
    embeddings = NVIDIAEmbeddings(model="nvidia/nv-embed-v1")

    # 3. Connect to your existing ChromaDB
    print(f"💾 Connecting to local ChromaDB at {CHROMA_DB_PATH}...")
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    
    vector_store = Chroma(
        client=chroma_client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )

    # 4. Insert the new CSV documents into the existing database
    print("⏳ Embedding and ingesting data into vector store. This may take a moment...")
    vector_store.add_documents(csv_documents)
    
    print("🎉 Success! The CSV data has been permanently added to your RAG database.")

    print("📁 Scanning all subdirectories for .txt files...")
    # 3. Setup the DirectoryLoader to look recursively (**/*.txt) into all subfolders
    # We pass TextLoader as the loader_cls to handle the actual text reading with utf-8 encoding.
    loader = DirectoryLoader(
        root_data_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={'encoding': 'utf-8'}
    )
    
    try:
        documents = loader.load()
        print(f"📄 Found and loaded {len(documents)} text files across your directories.")
    except Exception as e:
        print(f"❌ Failed to load directory data. Error: {e}")
        return

    if not documents:
        print("⚠️ No .txt files were found. Make sure your files are placed within the subfolders inside 'data/'.")
        return

    # 4. Text splitting configuration
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )

    print("✂️ Splitting files into chunks...")
    processed_chunks = text_splitter.split_documents(documents)

    # 5. Embedding generation and storage
    if processed_chunks:
        print(f"🚀 Generating embeddings for {len(processed_chunks)} chunks and saving to disk...")
        vector_store.add_documents(documents=processed_chunks)
        print("✅ Success! Your directory data is embedded and saved locally in './chroma-data'.")
    else:
        print("⚠️ Ingestion halted: No valid text chunks generated.")

if __name__ == "__main__":
    run_directory_ingestion()