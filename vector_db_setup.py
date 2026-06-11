import os
import sys
import time
import threading
import concurrent.futures
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.embeddings import Embeddings
from tqdm import tqdm

# Load environment variables
load_dotenv()

# ==========================================
# CONFIGURATION & HYPERPARAMETERS
# ==========================================
# Choose your embedding provider: "sentence-transformers", "ollama", or "google"
EMBEDDING_PROVIDER = "ollama" 

# Local Models Configuration
OLLAMA_MODEL = "nomic-embed-text"
HF_MODEL = "nomic-ai/nomic-embed-text-v1.5" # High-quality, fast local embedding model

# Google GenAI Configuration
GOOGLE_MODEL = "models/text-embedding-004"

# Hardware / Threading settings
MAX_WORKERS = 8  # Utilizing all 8 logical processors of your Core i5 CPU!

# ==========================================
# CUSTOM PRECOMPUTED EMBEDDINGS WRAPPER
# ==========================================
class PrecomputedEmbeddings(Embeddings):
    """
    A high-performance wrapper that injects precomputed vectors into Chroma.
    This completely isolates embedding generation (which is parallelized) 
    from SQLite writes (which must be sequential to avoid 'database is locked' errors).
    """
    def __init__(self, precomputed_list, original_embeddings):
        self.precomputed_list = precomputed_list
        self.original_embeddings = original_embeddings
        self.cursor = 0
        self._lock = threading.Lock()

    def embed_documents(self, texts):
        with self._lock:
            batch_size = len(texts)
            batch_embeddings = self.precomputed_list[self.cursor : self.cursor + batch_size]
            self.cursor += batch_size
            return batch_embeddings

    def embed_query(self, text):
        return self.original_embeddings.embed_query(text)

# ==========================================
# INITIALIZE SELECTED EMBEDDING PROVIDER
# ==========================================
def get_embedding_model():
    print(f"\n[1/4] Initializing Embedding Model: {EMBEDDING_PROVIDER}...")
    
    if EMBEDDING_PROVIDER == "sentence-transformers":
        import torch
        from langchain_community.embeddings import HuggingFaceEmbeddings
            
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f" -> Running locally on: {device.upper()} (GPU: {torch.cuda.get_device_name(0) if device == 'cuda' else 'N/A'})")
        
        # nomic-embed-text-v1.5 requires trust_remote_code=True for long context support
        model_kwargs = {"device": device, "trust_remote_code": True}
        encode_kwargs = {"normalize_embeddings": True}
        
        embeddings = HuggingFaceEmbeddings(
            model_name=HF_MODEL,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs
        )
        # SentenceTransformers handles internal parallelization automatically via PyTorch (MKL/OpenMP/CUDA)
        return embeddings, "local"

    elif EMBEDDING_PROVIDER == "ollama":
        from langchain_community.embeddings import OllamaEmbeddings
        print(f" -> Connecting to local Ollama server running '{OLLAMA_MODEL}'...")
        embeddings = OllamaEmbeddings(model=OLLAMA_MODEL)
        return embeddings, "threaded"

    elif EMBEDDING_PROVIDER == "google":
        from langchain_google_genai import GoogleGenAIEmbeddings
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set in your .env file!")
        print(f" -> Initializing Google GenAI Embeddings ({GOOGLE_MODEL})...")
        embeddings = GoogleGenAIEmbeddings(model=GOOGLE_MODEL, google_api_key=api_key)
        return embeddings, "google"
    else:
        raise ValueError(f"Unknown embedding provider: {EMBEDDING_PROVIDER}")

# ==========================================
# MAIN EXECUTION PIPELINE
# ==========================================
def main():
    start_time = time.time()
    
    # 1. Load documents
    print("\n[2/4] Loading documents from ./docs...")
    if not os.path.exists("./docs"):
        os.makedirs("./docs")
        print("Created './docs' folder. Please place your PDFs inside it and run again.")
        return
        
    loader = PyPDFDirectoryLoader("./docs")
    docs = loader.load()
    if not docs:
        print("No PDF files found in './docs'. Please add PDFs and try again.")
        return
    print(f" -> Loaded {len(docs)} pages.")

    # 2. Split documents
    print("\n[3/4] Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    # Sanitize text and metadata to remove surrogate unicode characters (prevent UnicodeEncodeError)
    for doc in splits:
        doc.page_content = doc.page_content.encode('utf-8', 'replace').decode('utf-8')
        if hasattr(doc, 'metadata') and doc.metadata:
            for key, value in doc.metadata.items():
                if isinstance(value, str):
                    doc.metadata[key] = value.encode('utf-8', 'replace').decode('utf-8')

    total_chunks = len(splits)
    print(f" -> Generated {total_chunks} chunks.")

    # Get the selected embedding model
    embeddings, execution_type = get_embedding_model()

    # 3. Generate Embeddings (Optimized & Parallelized)
    print(f"\n[4/4] Generating Embeddings for {total_chunks} chunks...")
    
    texts = [doc.page_content for doc in splits]
    precomputed_vectors = [None] * total_chunks

    if execution_type == "local":
        # PyTorch / SentenceTransformers is already highly parallelized in C++.
        # We can pass all texts directly and let PyTorch optimize the batching and multi-core execution.
        print(" -> Embedding everything in memory using PyTorch multi-core engine...")
        
        # Using a single call to embed_documents, showing a progress spinner
        with tqdm(total=1, desc="Embedding Progress") as pbar:
            precomputed_vectors = embeddings.embed_documents(texts)
            pbar.update(1)

    elif execution_type == "threaded":
        # Ollama benefits massively from multi-threaded HTTP requests
        # We divide texts into smaller batches and process them in parallel
        batch_size = 64
        batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
        
        print(f" -> Distributing {len(batches)} batches across {MAX_WORKERS} parallel CPU threads...")
        
        def embed_batch(batch_idx, batch_texts):
            vectors = embeddings.embed_documents(batch_texts)
            return batch_idx, vectors

        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(embed_batch, idx, batch): idx 
                for idx, batch in enumerate(batches)
            }
            
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Embedding Progress"):
                idx = futures[future]
                try:
                    _, batch_vectors = future.result()
                    start_pos = idx * batch_size
                    for offset, vec in enumerate(batch_vectors):
                        precomputed_vectors[start_pos + offset] = vec
                except Exception as e:
                    print(f"\nError embedding batch {idx}: {e}")
                    raise e

    elif execution_type == "google":
        # Google GenAI has strict Rate Limits (15 RPM on Free Tier).
        # We use a huge batch size of 1000 to minimize API requests (only ~13 calls total).
        # We also add a small delay between requests to completely prevent 429 Rate Limit errors.
        batch_size = 1000
        batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
        
        print(f" -> Processing in {len(batches)} massive batches to respect Google API limits...")
        
        for idx, batch in enumerate(tqdm(batches, desc="Embedding Progress")):
            try:
                # Add delay between calls to stay well within 15 RPM
                if idx > 0:
                    time.sleep(4) 
                
                batch_vectors = embeddings.embed_documents(batch)
                start_pos = idx * batch_size
                for offset, vec in enumerate(batch_vectors):
                    precomputed_vectors[start_pos + offset] = vec
            except Exception as e:
                print(f"\nAPI Error on batch {idx}: {e}")
                print("If you hit rate limits, try switching to 'sentence-transformers' or 'ollama'.")
                raise e

    # 4. Instant DB Insertion (SQLite Safe)
    print("\nSaving vectors and documents to Chroma Database...")
    precomputed_wrapper = PrecomputedEmbeddings(precomputed_vectors, embeddings)
    
    # Initialize the database with our wrapper
    vector_store = Chroma(persist_directory="./chroma_db", embedding_function=precomputed_wrapper)
    
    # Save in large safe chunks (fast database write)
    db_write_batch = 500
    for i in tqdm(range(0, len(splits), db_write_batch), desc="Chroma DB Write Progress"):
        batch = splits[i : i + db_write_batch]
        vector_store.add_documents(batch)

    duration = time.time() - start_time
    print(f"\n🚀 Success! Database populated and saved in './chroma_db'!")
    print(f"📊 Processed {total_chunks} chunks in {duration:.2f} seconds ({total_chunks/duration:.1f} chunks/sec).")

if __name__ == "__main__":
    main()