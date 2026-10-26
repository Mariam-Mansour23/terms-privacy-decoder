""""
Retrieval, Augmentation, and Generation (RAG) pipeline for the Decoder.

run from the repo root:
    python -m src.generation.rag_chain

WHAT THIS FILE DOES (overview):
    PART 1 - Imports & settings : Tools to connect the database to the AI.
    PART 2 - format_docs()      : Formats the retrieved text chunks so the AI 
                                  knows which app they came from.
    PART 3 - build_pipeline()   : The main assembly line. It connects the 
                                  search engine, the instructions, and the AI.
    PART 4 - main block         : Runs a test question through the whole system.
"""

# ---------------------------------------------------------------------------
# PART 1: IMPORTS (Gathering our tools)
# ---------------------------------------------------------------------------
# OllamaLLM = The tool that talks to the AI brain running on on local pc.
from langchain_ollama import OllamaLLM

# PromptTemplate = A fill-in-the-blanks template for giving the AI instructions.
from langchain_core.prompts import PromptTemplate

# RunnablePassthrough = A simple tool that just passes the user's question 
# exactly as it is down the assembly line.
from langchain_core.runnables import RunnablePassthrough

# StrOutputParser = Cleans up the AI's final answer into a neat, readable string.
from langchain_core.output_parsers import StrOutputParser

# get_vectorstore = The function we wrote earlier to open our Chroma database.
from src.ingestion.indexer import get_vectorstore


# ---------------------------------------------------------------------------
# PART 2: FORMATTING THE RETRIEVED TEXT
# Input : a list of raw document chunks from the database.
# Output: a single, clean text string with source labels attached.
# ---------------------------------------------------------------------------
def format_docs(docs):
    """
    When the database finds matching paragraphs, they are separate pieces.
    This function glues them together into one big text block and adds a 
    'sticky note' to the top of each piece saying where it came from.
    """
    formatted_chunks = []
    
    # Loop through every paragraph we found in the database
    for doc in docs:
        # Get the app name (e.g., "TikTok") and doc type (e.g., "Privacy Policy")
        # If it somehow forgot the name, default to "Unknown App".
        source_app = doc.metadata.get("app", "Unknown App")
        doc_type = doc.metadata.get("doc_type", "Unknown Document")
        
        # Create a clean label and stick it above the text
        label = f"--- SOURCE: {source_app} ({doc_type}) ---\n"
        text = doc.page_content
        
        # Add this formatted block to our list
        formatted_chunks.append(label + text)
    
    # Join all the blocks together with a double line break in between
    return "\n\n".join(formatted_chunks)


# ---------------------------------------------------------------------------
# PART 3: THE MAIN RAG ASSEMBLY LINE
# Input : nothing.   Output: a fully connected RAG 'chain' ready to answer questions.
# ---------------------------------------------------------------------------
def build_rag_pipeline():
    """Builds the 4-step assembly line: Search -> Prompt -> AI Brain -> Output."""
    
    # List of known app folder names in data/raw
    KNOWN_APPS = [
        "Amazon", "Coursera", "Discord", "Facebook", "Github", 
        "Google", "Instagram", "LinkedIn", "Netflix", "Reddit", 
        "Snapchat", "Spotify", "Tiktok", "Twitch", "Whatsapp", "X"
    ]
    
# --- STEP A: THE SEARCH ENGINE (Retrieval) ---
    # Open our database and turn it into a "retriever" (a search engine).
    # search_kwargs={"k": 4} means "Only fetch the top 4 most relevant paragraphs."
    vectorstore = get_vectorstore()
    
    def get_filtered_docs(query: str):
        # Detect if the query mentions an app
        target_app = next((app for app in KNOWN_APPS if app.lower() in query.lower()), None)
        
        if target_app:
            # Strictly pull chunks where metadata["app"] == target_app
            retriever = vectorstore.as_retriever(
                search_kwargs={"k": 4, "filter": {"app": target_app}}
            )
        else:
            # Default search across all files if no specific app is mentioned
            retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
            
        return format_docs(retriever.invoke(query))

    # --- STEP B: THE INSTRUCTIONS (Augmentation) ---
    # This is the "System Prompt". We are giving the AI a strict personality 
    # and telling it EXACTLY how to behave.
    # The {context} and {question} are blank spaces that will be filled in automatically.
    prompt_template = """
    You are the 'Terms & Privacy Decoder', a legal assistant.
    Use the following pieces of retrieved legal context to answer the user's question. 
    If the answer is not contained in the context, say "I cannot find the answer in the provided policies."
    Do not make up information. 
    If the user's question mentions a specific app, completely ignore any context chunks from other apps. Only answer using the context that matches the requested app.
    
    CRITICAL CITATION RULE:
    When you answer, you MUST begin your explanation by citing the source using the metadata provided in the context. 
    Use this exact format: "In [App Name] [Document Type], it states..." 
    If the text explicitly includes a specific section name or number, include it. If no section name is visible in the text, DO NOT invent one.

    Context:
    {context}

    Question: {question}

    Helpful Answer:"""
    
    # Convert our text block into an actual LangChain tool
    prompt = PromptTemplate.from_template(prompt_template)

    # --- STEP C: THE AI BRAIN (Generation) ---
    # Connect to the local Llama 3.2 model running via the Ollama app on your Mac.
    llm = OllamaLLM(model="llama3.2")

    # --- STEP D: CONNECTING THE PIPELINE (The Chain) ---
    # The '|' symbol means "pipe". It passes data from one step to the next, 
    # just like water flowing through pipes!
    rag_chain = (
        # 1. Take the user's question, find the 4 best paragraphs (retriever), 
        #    and format them with sticky notes (format_docs). 
        #    Pass the original question straight through (RunnablePassthrough).
        {"context": get_filtered_docs, "question": RunnablePassthrough()}
        
        # 2. Feed those paragraphs and the question into our prompt template.
        | prompt
        
        # 3. Send that massive, filled-in prompt to the AI brain to read.
        | llm
        
        # 4. Clean up the AI's final answer so it prints nicely on the screen.
        | StrOutputParser()
    )
    
    return rag_chain


# ---------------------------------------------------------------------------
# PART 4: MAIN BLOCK (Interactive Chat)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Loading RAG pipeline... (Connecting to Database and Ollama)")
    
    chain = build_rag_pipeline()
    print("\nPipeline ready! Type 'exit' to quit.")
    
    # Create an infinite loop so you can ask multiple questions
    while True:
        # This will pause the script and wait for you to type something
        user_question = input("\nAsk a question about the privacy policies: ")
        
        # Stop the script if you type 'exit'
        if user_question.lower() == 'exit':
            print("Shutting down the Decoder. Goodbye!")
            break
            
        print("\nSearching policies and generating answer... (This might take a few seconds)\n")
        
        # Feed your custom question into the AI
        answer = chain.invoke(user_question)
        
        print("DECODER ANSWER:")
        print("-" * 50)
        print(answer)
        print("-" * 50)