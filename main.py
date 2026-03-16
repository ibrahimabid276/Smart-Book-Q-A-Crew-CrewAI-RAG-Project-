import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from rag_tool import rag_search_tool

# Load API key and make it available for CrewAI (which uses LiteLLM)
load_dotenv()
os.environ["GEMINI_API_KEY"] = os.environ.get("GOOGLE_API_KEY", "")


# ============================================================
#  AGENTS
# ============================================================

# Agent 1: Document Retriever
# Searches the vector store and finds relevant text chunks.

retriever_agent = Agent(
    role="Document Finder",
    goal="Look through the document database and return the parts that best match the question",
    backstory=(
        "You work like a library assistant who is good at finding information quickly. "
        "When someone asks a question, you search the stored documents and bring back "
        "the paragraphs that are most likely to contain the answer. "
        "Always use the search tool to look inside the document database."
    ),
    tools=[rag_search_tool],
    llm="gemini/gemini-2.0-flash",
    verbose=True
)


# Agent 2: Answer Writer
writer_agent = Agent(
    role="Answer Writer",
    goal="Read the retrieved text and write a clear answer based on it",
    backstory=(
        "You help turn raw information into clear answers. "
        "You read the text that was found in the documents and explain it "
        "in a simple way that anyone can understand. "
        "Only use the information that is given to you. "
        "Do not add your own knowledge or guess anything."
    ),
    llm="gemini/gemini-2.0-flash",
    verbose=True
)


# Agent 3: Quality Checker
checker_agent = Agent(
    role="Answer Checker",
    goal="Make sure the answer matches the original document text",
    backstory=(
        "You double check the final answer before it is shown to the user. "
        "You compare the written answer with the original text that was retrieved "
        "from the documents. If everything matches, you confirm it. "
        "If something looks incorrect or missing, you point it out clearly."
    ),
    llm="gemini/gemini-2.0-flash",
    verbose=True
)

# ============================================================
#  TASKS
# ============================================================


def create_tasks(question: str):

    retrieve_task = Task(
        description=(
            f"The user asked this question: '{question}'. "
            "Search the document database and find the most relevant text for this question. "
            "Use the RAG search tool to get the top 3 matching chunks from the documents. "
            "Return the text exactly as it appears in the document."
        ),
        expected_output=(
            "Three pieces of text from the documents that are most related to the question."
        ),
        agent=retriever_agent
    )

    write_task = Task(
        description=(
            f"Read the text chunks that were found in the previous step. "
            f"Using only that information, write a clear answer to this question: '{question}'.\n\n"
            "Guidelines:\n"
            "1. Keep the answer short and simple.\n"
            "2. Write about 3 to 5 sentences.\n"
            "3. Only use the information from the provided text.\n"
            "4. Do not guess or add outside knowledge."
        ),
        expected_output=(
            "A short answer written in simple language using only the provided text."
        ),
        agent=writer_agent
    )

    check_task = Task(
        description=(
            "Now check the answer that was written in the previous step. "
            "Compare it with the original text chunks that were retrieved earlier.\n\n"
            "Make sure every fact in the answer comes from the document text.\n\n"
            "Then provide:\n"
            "1. The final checked answer\n"
            "2. A simple status: Verified or Needs Correction\n"
            "3. Mention which text chunk supports the answer"
        ),
        expected_output=(
            "The checked answer and a final status saying either "
            "'Verified' or 'Needs Correction'."
        ),
        agent=checker_agent
    )

    return [retrieve_task, write_task, check_task]

# ============================================================
#  CREW
# ============================================================


def run_crew(question: str): 
    
    # Create the tasks based on the question
    tasks = create_tasks(question)

    # Build the crew with the agents that belong to the tasks
    crew = Crew(
        agents=[task.agent for task in tasks],
        tasks=tasks,
        process=Process.sequential,
        verbose=True
    )

    # Start the crew workflow
    result = crew.kickoff()

    return result


# ============================================================
#  ENTRY POINT
# ============================================================

def main():
               

    print("=" * 50)
    print("  Smart Book Q&A Crew")
    print("  Ask questions about your uploaded files")
    print("=" * 50)
    print()
    print("Type 'quit' to exit.")
    print()

    while True:
        question = input("Your question: ").strip()

        if question.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        if not question:
            print("Please type  ....\n")
            continue

        print("\nThe Agents is working on your question...\n")

        result = run_crew(question)

        print()
        print("=" * 50)
        print("  FINAL ANSWER:")
        print("=" * 50)
        print(result)
        print("=" * 50)
        print()


if __name__ == "__main__":
    main()
