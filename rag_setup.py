
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma


# Load environment variables (API keys)
load_dotenv()


def build_vector_store(docs_folder="docs"):
  

    documents = []

    # Step 1: Load files from the docs folder
    for file in os.listdir(docs_folder):
        path = os.path.join(docs_folder, file)

        if file.endswith(".pdf"):
            print(f"Loading PDF file: {file}")
            loader = PyPDFLoader(path)
            documents.extend(loader.load())

        elif file.endswith(".txt"):
            print(f"Loading text file: {file}")
            loader = TextLoader(path, encoding="utf-8")
            documents.extend(loader.load())

    # Check if any documents were loaded
    if not documents:
        print("No documents found.")
        print("Add some PDF or TXT files to the docs folder first.")
        return None

    print(f"Loaded {len(documents)} pages from the documents.")

    # Step 2: Split documents into smaller chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} text chunks.")

    # Step 3: Create embeddings
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001"
    )

    # Step 4: Store chunks in ChromaDB
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="chroma_db"
    )

    print("Vector database created successfully.")
    print("You can now run the main program and ask questions.")

    return vector_store


if __name__ == "__main__":
    # Make sure the docs folder exists
    os.makedirs("docs", exist_ok=True)
    print("-------------------------------------")
    print("Smart Book Q&A Crew - Document Setup")
    print("-------------------------------------")
    build_vector_store()
