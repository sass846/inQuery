import os
from core import DocumentProcessor, KnowledgeBase, RAGEngine

SOURCE_DIR = "source_docs"
VECTOR_STORE_DIR = "vectorstore"
MODEL_PATH = "models/llama-3-8b-instruct.Q4_K_M.gguf"

def run_ingestion():
    print("--- Starting Ingestion ---")

    processor = DocumentProcessor(SOURCE_DIR)
    chunks = processor.process()

    if chunks:
        kb = KnowledgeBase(VECTOR_STORE_DIR)
        kb.create_index(chunks)
    else:
        print("No chunks to process.")

def run_chat():
    print("--- Starting Chat Engine ---")
    engine = RAGEngine(VECTOR_STORE_DIR, MODEL_PATH)
    engine.initialize()

    print("\nReady! Type 'exit' to quit.")
    while True:
        query = input("\nYou: ")
        if query.lower() in ["exit", "quit"]:
            break

        response = engine.query(query)
        if response:
            print(f"\nAI: {response['result']}")
            print(f"(Sources: {[doc.metadata.get('source', 'unknown') for doc in response['source_documents']]})")

if __name__ == "__main__":
    print("1. Ingest Documents")
    print("2. Chat")
    print("3. Exit")
    choice = input("\nSelect an option: ")

    while True:
        if choice == "1":
            run_ingestion()
        elif choice == "2":
            run_chat()
        elif choice == "3":
            print("Bye!")
            break
        else:
            print("Invalid choice.")
