import os
import glob
from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms.llamacpp import LlamaCpp

from langchain.chains import create_retrieval_chain


class DocumentProcessor:
    def __init__(self, source_dir: str):
        self.source_dir = source_dir
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    def load_documents(self):
        """scans the source dir and loads all pdfs."""
        if not os.path.exists(self.source_dir):
            os.makedirs(self.source_dir)
            return []

        pdf_files = glob.glob(os.path.join(self.source_dir,  "*.pdf"))
        docs = []

        print(f"[DocumentProcessor] Found {len(pdf_files)} pdf files.")

        for file_path in pdf_files:
            print(f" - Loading {os.path.basename(file_path)}")
            loader = PyPDFLoader(file_path)
            docs.extend(loader.load())

        return docs

    def process(self):
        """loads documents and splits them into chunks."""
        docs = self.load_documents()
        if not docs:
            print("[DocumentProcessor] No documents found.")
            return

        chunks = self.text_splitter.split_documents(docs)
        print(f"[DocumentProcessor] Split into {len(chunks)} chunks.")

        return chunks

class KnowledgeBase:
    def __init__(self, vector_store_dir: str):
        self.vector_store_dir = vector_store_dir
        #initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.vector_store = None

    def create_index(self, chunks):
        """Creates a new FAISS index from chunks."""
        if not chunks:
            print("[KnowledgeBase] No chunks to index.")
            return

        print("[KnowledgeBase] Generating embeddings and creating index...")
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        self.vector_store.save_local(self.vector_store_dir)
        print(f"[KnowledgeBase] Index created and saved to {self.vector_store_dir}")

    def load_index(self):
        """Loads existing index if available."""
        if os.path.exists(self.vector_store_dir):
            print(f"[KnowledgeBase] Loading index from {self.vector_store_dir}...")
            self.vector_store = FAISS.load_local(
                self.vector_store_dir,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            return True
        return False
    
    def get_retriever(self):
        if not self.vector_store:
            raise ValueError("Index not loaded! Run create_index or load_index first.")
        return self.vector_store.as_retriever(search_kwargs={"k": 3})

class RAGEngine:
    def __init__(self, vector_store_dir: str, model_path: str):
        self.vector_store_dir = vector_store_dir
        self.model_path = model_path
        self.llm = None
        self.qa_chain = None

    def initialize(self):
        """Loads the LLM and sets up the QA chain."""
        print("[RAGEngine] Loading Llama-3 model...")
        self.llm = LlamaCpp(
            model_path=self.model_path,
            n_gpu_layers=20,
            n_ctx=2048,
            temperature=0.1,
            verbose=False
        )

        kb = KnowledgeBase(self.vector_store_dir)
        if not kb.load_index():
            print("[RAGEngine] No index found! Please run ingestion first.")
            return None
        
        print("[RAGEngine] Creating Retrieval Chain...")
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=kb.get_retriever(),
            return_source_documents=True
        )
        print("[RAGEngine] System Ready!")

    def query(self, question: str):
        if not self.qa_chain:
            print("[RAGEngine] System not initialized! Please run initialize first.")
            return None

        return self.qa_chain.invoke({"query": question})