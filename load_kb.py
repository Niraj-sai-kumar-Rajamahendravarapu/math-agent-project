# load_kb.py (v4 - 100% FREE Version)
import pandas as pd
from qdrant_client import QdrantClient
from langchain_community.vectorstores import Qdrant
# NEW: Import the free model
from langchain_community.embeddings import HuggingFaceEmbeddings
# FIXED: Import Document from the correct place
from langchain_core.documents import Document
import os
from dotenv import load_dotenv

load_dotenv()

print("--- Starting Knowledge Base Loader (v4 - 100% FREE) ---")
DATA_FILE = "math_kb.csv"

# 1. Initialize the FREE embedding model
try:
    # This is our free, local model. It runs on your computer.
    # The first time you run this, it will download the model (about 90MB).
    model_name = "all-MiniLM-L6-v2"
    embeddings_model = HuggingFaceEmbeddings(model_name=model_name)
    print(f"✅ Free embedding model '{model_name}' loaded.")
except Exception as e:
    print(f"❌ Error loading free embedding model: {e}")
    print("Make sure you ran 'pip install sentence-transformers'")
    exit()

# 2. Load the dataset from our tiny CSV
try:
    data = pd.read_csv(DATA_FILE)
    print(f"✅ Successfully loaded {len(data)} rows from {DATA_FILE}.")
except Exception as e:
    print(f"❌ Error loading CSV file: {e}")
    print(f"Make sure '{DATA_FILE}' is in the 'backend' folder.")
    exit()

# 3. Convert CSV rows into "Document" objects
documents = []
for index, row in data.iterrows():
    content = f"Question: {str(row['Question'])}\nSolution: {str(row['Solution'])}"
    doc = Document(
        page_content=content,
        metadata={
            "question": str(row['Question']),
            "solution": str(row['Solution']),
            "answer": str(row['Answer']),
            "source": "local_kb"
        }
    )
    # FIXED: Indentation is now correct
    documents.append(doc)

print(f"✅ Created {len(documents)} documents to be indexed.")

# 4. Build the Qdrant Vector Store
print("⏳ Building vector store... (This will be very fast)")
try:
    qdrant_store = Qdrant.from_documents(
        documents,
        embeddings_model,
        location=":memory:", 
        collection_name="math_kb",
    )
    print("✅ Vector store built successfully in memory.")
except Exception as e:
    print(f"❌ Error building vector store: {e}")
    exit()

# 5. Test the Knowledge Base
retriever = qdrant_store.as_retriever(search_kwargs={"k": 1}) 

test_query = "What is 10 + 5?" 
print(f"\n--- 🧪 TESTING RETRIEVER ---")
print(f"Query: '{test_query}'")
try:
    results = retriever.invoke(test_query)
    print("\nFound result:")
    print(results[0].page_content)
    print("-----------------------------------")
    print("\nStep 2 complete! We are ready to build the agent.")
except Exception as e:
    print(f"❌ Error during test query: {e}")