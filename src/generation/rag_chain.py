"""
Retrieval, Augmentation, and Generation (RAG) pipeline for the Decoder.

run from the repo root:
    python -m src.generation.rag_chain

WHAT THIS FILE DOES (overview):
    PART 1 - Imports & settings : Tools to connect the database to the AI.
    PART 2 - format_docs()      : Formats the retrieved text chunks so the AI
                                  knows which app they came from.
    PART 3 - find_apps()        : Detects which apps the question mentions.
    PART 4 - build_pipeline()   : The main assembly line. It connects the
                                  search engine, the instructions, and the AI.
    PART 5 - main block         : Interactive chat in the terminal.
"""

# ---------------------------------------------------------------------------
# PART 1: IMPORTS & SETTINGS
# ---------------------------------------------------------------------------
import re

# OllamaLLM = The tool that talks to the AI running on the local PC.
from langchain_ollama import OllamaLLM

# PromptTemplate = A fill-in-the-blanks template for giving the AI instructions.
from langchain_core.prompts import PromptTemplate

# RunnablePassthrough = Passes the user's question unchanged down the pipeline.
from langchain_core.runnables import RunnablePassthrough

# StrOutputParser = Cleans up the AI's final answer into a readable string.
from langchain_core.output_parsers import StrOutputParser

# get_vectorstore = The function that opens our Chroma database.
from src.ingestion.indexer import get_vectorstore

# App folder names in data/raw (must match metadata["app"] in the database).
KNOWN_APPS = [
    "Amazon", "Coursera", "Discord", "Facebook", "Github",
    "Google", "Instagram", "LinkedIn", "Netflix", "Reddit",
    "Snapchat", "Spotify", "Tiktok", "Twitch", "Whatsapp", "X",
]


# ---------------------------------------------------------------------------
# PART 2: FORMATTING THE RETRIEVED TEXT
# Input : a list of document chunks from the database.
# Output: one text string with a source label above each chunk.
# ---------------------------------------------------------------------------
def format_docs(docs):
    """Glue the chunks together and label each one with its app and document."""
    formatted_chunks = []

    for doc in docs:
        source_app = doc.metadata.get("app", "Unknown App")
        doc_type = doc.metadata.get("doc_type", "Unknown Document")

        label = f"--- SOURCE: {source_app} ({doc_type}) ---\n"
        formatted_chunks.append(label + doc.page_content)

    return "\n\n".join(formatted_chunks)


# ---------------------------------------------------------------------------
# PART 3: APP DETECTION
# Input : the user's question.   Output: list of app names found in it.
# \b...\b = whole-word match, so "explain" or "text" does NOT match "X".
# ---------------------------------------------------------------------------
def find_apps(query: str) -> list[str]:
    """Return every known app mentioned as a whole word in the question."""
    return [
        app for app in KNOWN_APPS
        if re.search(rf"\b{re.escape(app)}\b", query, re.IGNORECASE)
    ]


# ---------------------------------------------------------------------------
# PART 4: THE MAIN RAG ASSEMBLY LINE
# Input : nothing.   Output: a connected RAG chain ready to answer questions.
# ---------------------------------------------------------------------------
def build_rag_pipeline():
    """Builds the assembly line: Search -> Prompt -> AI -> Output."""

    # --- STEP A: THE SEARCH ENGINE (Retrieval) ---
    vectorstore = get_vectorstore()

    def get_filtered_docs(query: str):
        apps = find_apps(query)

        if apps:
            # One or more apps named: search each app's chunks separately.
            # 4 chunks for a single app, 3 per app when comparing several.
            k = 4 if len(apps) == 1 else 3
            docs = []
            for app in apps:
                docs += vectorstore.similarity_search(
                    query, k=k, filter={"app": app}
                )
        else:
            # No app mentioned: search across all files.
            docs = vectorstore.similarity_search(query, k=5)

        return format_docs(docs)

    # --- STEP B: THE INSTRUCTIONS (Augmentation) ---
    prompt_template = """
    You are the 'Terms & Privacy Decoder', a legal assistant.
    Use the following pieces of retrieved legal context to answer the user's question.
    If the answer is not contained in the context, say "I cannot find the answer in the provided policies."
    Do not make up information.
    If the user's question mentions specific apps, ignore any context chunks from apps the question does not mention. Only answer using the context that matches the requested apps.

    CRITICAL CITATION RULE:
    When you answer, you MUST begin your explanation by citing the source using the metadata provided in the context.
    Use this exact format: "In [App Name] [Document Type], it states..."
    If the text explicitly includes a specific section name or number, include it. If no section name is visible in the text, DO NOT invent one.

    Context:
    {context}

    Question: {question}

    Helpful Answer:"""

    prompt = PromptTemplate.from_template(prompt_template)

    # --- STEP C: THE AI (Generation) ---
    llm = OllamaLLM(model="llama3.2", num_gpu=0)

    # --- STEP D: CONNECTING THE PIPELINE (The Chain) ---
    rag_chain = (
        {"context": get_filtered_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


# ---------------------------------------------------------------------------
# PART 5: MAIN BLOCK (Interactive Chat)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Loading RAG pipeline... (Connecting to Database and Ollama)")

    chain = build_rag_pipeline()
    print("\nPipeline ready! Type 'exit' to quit.")

    while True:
        user_question = input("\nAsk a question about the privacy policies: ")

        if user_question.lower() == "exit":
            print("Shutting down the Decoder. Goodbye!")
            break

        print("\nSearching policies and generating answer... (This might take a few seconds)\n")

        answer = chain.invoke(user_question)

        print("DECODER ANSWER:")
        print("-" * 50)
        print(answer)
        print("-" * 50)