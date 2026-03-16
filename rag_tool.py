import os
from crewai.tools import tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

# Load environment variables (API keys)
load_dotenv()


@tool("RAG Search Tool")
def rag_search_tool(query: str) -> str:
    """
    Search the document knowledge base for information related to the query.
    Returns the top 3 most relevant text chunks from the uploaded documents.
    
    Args:
        query: The search query or question
        
    Returns:
        Formatted string containing the top 3 relevant text chunks with source information
    """

    # Make sure the vector database exists
    if not os.path.exists("chroma_db"):
        return "Vector database not found. Run 'python rag_setup.py' first."

    # Connect to the stored Chroma database
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001"
    )

    vector_store = Chroma(
        persist_directory="chroma_db",
        embedding_function=embeddings
    )

    # Search for the 3 most relevant pieces of text
    results = vector_store.similarity_search(query, k=3)

    if not results:
        return "No useful information found in the documents."

    # Format the results so the agent can read them easily
    response = "Relevant text from the documents:\n"

    for i, doc in enumerate(results, 1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "N/A")

        response += f"\nChunk {i} (Source: {source}, Page: {page})\n"
        response += doc.page_content + "\n"

    return response



      
      