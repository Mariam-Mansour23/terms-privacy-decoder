"""
Retrieval, Augmentation, and Generation (RAG) pipeline for the Decoder.
 
run from the repo root:
    python -m src.generation.rag_chain
 
WHAT THIS FILE DOES (overview):
    PART 1 - Imports & settings     : Tools to connect the database to the AI.
    PART 2 - format_docs()          : Formats the retrieved text chunks so the AI
                                      knows which app they came from.
    PART 3 - find_apps()            : Detects which apps the question mentions.
    PART 4 - build_rag_pipeline()   : The main assembly line. It connects the
                                       search engine, the instructions, and the AI.
    PART 5 - main block             : Interactive chat in the terminal.
"""
 
# ---------------------------------------------------------------------------
# PART 1: IMPORTS & SETTINGS
# ---------------------------------------------------------------------------
# re = Python's "regular expressions" tool, used to find whole words in text.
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
# This list is what find_apps() checks the user's question against.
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
    # Empty list that will hold each labelled chunk.
    formatted_chunks = []
 
    # Go through every chunk the database returned.
    for doc in docs:
        # Read the app name and document type saved in the chunk's metadata.
        # If missing, fall back to a default so the code never crashes.
        source_app = doc.metadata.get("app", "Unknown App")
        doc_type = doc.metadata.get("doc_type", "Unknown Document")
 
        # Build the label and put it above the chunk's text.
        label = f"--- SOURCE: {source_app} ({doc_type}) ---\n"
        formatted_chunks.append(label + doc.page_content)
 
    # Join all labelled chunks into one block, separated by a blank line.
    return "\n\n".join(formatted_chunks)
 
 
# ---------------------------------------------------------------------------
# PART 3: APP DETECTION
# Input : the user's question.   Output: list of app names found in it.
# \b...\b = whole-word match, so "explain" or "text" does NOT match "X".
# ---------------------------------------------------------------------------
def find_apps(query: str) -> list[str]:
    """Return every known app mentioned as a whole word in the question."""
    # Keep an app only if its name appears in the question as a whole word.
    # re.escape = treat the name as plain text; re.IGNORECASE = ignore capitals.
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
    # Open the Chroma database (it was filled earlier by indexer.py).
    vectorstore = get_vectorstore()
 
    # This function runs on every question: it finds the best chunks to use.
    def get_filtered_docs(query: str):
        # Check which apps (if any) the question mentions.
        apps = find_apps(query)
 
        if apps:
            # One or more apps named: search each app's chunks separately.
            # 4 chunks for a single app, 3 per app when comparing several.
            k = 4 if len(apps) == 1 else 3
            docs = []
            for app in apps:
                # filter={"app": app} = only look at chunks from that app.
                docs += vectorstore.similarity_search(
                    query, k=k, filter={"app": app}
                )
        else:
            # No app mentioned: search across all files.
            docs = vectorstore.similarity_search(query, k=5)
 
        # Add source labels and return the context text for the prompt.
        return format_docs(docs)
 
    # --- STEP B: THE INSTRUCTIONS (Augmentation) ---
    # The prompt below tells the AI how to behave: answer only from the context,
    # say "I cannot find the answer" if it is missing, and always cite the source.
    # {context} and {question} are blanks filled in automatically for each question.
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
 
    # Turn the text above into a real LangChain prompt object.
    prompt = PromptTemplate.from_template(prompt_template)
 
    # --- STEP C: THE AI (Generation) ---
    # Connect to Llama 3.2 running locally through Ollama.
    # num_gpu=0 = run on the CPU only (no graphics card).
    llm = OllamaLLM(model="llama3.2", num_gpu=0)
 
    # --- STEP D: CONNECTING THE PIPELINE (The Chain) ---
    # The "|" symbol passes the output of one step into the next one.
    rag_chain = (
        # 1. Find the chunks (context) and pass the question through unchanged.
        {"context": get_filtered_docs, "question": RunnablePassthrough()}
        # 2. Fill the prompt with the context and the question.
        | prompt
        # 3. Send the filled prompt to the AI.
        | llm
        # 4. Turn the AI's reply into a clean string.
        | StrOutputParser()
    )
 
    # Give the finished chain back to whoever called this function (app.py or main).
    return rag_chain
 
 
# ---------------------------------------------------------------------------
# PART 5: MAIN BLOCK (Interactive Chat)
# Runs only when this file is executed directly, not when app.py imports it.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Loading RAG pipeline... (Connecting to Database and Ollama)")
 
    # Build the chain once, then reuse it for every question.
    chain = build_rag_pipeline()
    print("\nPipeline ready! Type 'exit' to quit.")
 
    # Endless loop so the user can ask many questions.
    while True:
        # Wait for the user to type a question.
        user_question = input("\nAsk a question about the privacy policies: ")
 
        # Typing "exit" stops the loop and closes the program.
        if user_question.lower() == "exit":
            print("Shutting down the Decoder. Goodbye!")
            break
 
        print("\nSearching policies and generating answer... (This might take a few seconds)\n")
 
        # Run the question through the whole chain and get the answer.
        answer = chain.invoke(user_question)
 
        # Print the answer between two lines.
        print("DECODER ANSWER:")
        print("-" * 50)
        print(answer)
        print("-" * 50)
        