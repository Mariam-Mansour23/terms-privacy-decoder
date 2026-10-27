# 🕵️‍♂️ Terms & Privacy Decoder

**A Local Retrieval-Augmented Generation (RAG) System for App Privacy Policies & Terms of Service**

**Team Members:**
* Adham Samer
* Mariam Mansour
* Mohamed Mahmoud
* Mohamed Sherif

This project was built for the **Computing and Society** course to demonstrate the architecture, implementation, and demystification of RAG pipelines.

By grounding a Large Language Model (LLM) in a custom, offline vector database of privacy policies and terms of service, this system effectively eliminates AI hallucination and knowledge-cutoff limitations, providing accurately cited answers to users' privacy concerns.

## 🎯 The Problem & The Solution

**The Problem:** Standard LLMs rely on *parametric memory* (their training weights). When asked highly specific legal questions (e.g., "How long does TikTok keep my biometric data?"), they often hallucinate or provide outdated information.
**The Solution:** This project implements a **Retrieval-Augmented Generation (RAG)** pipeline. We use *non-parametric knowledge* (an external database of `.md` privacy policies). When a user asks a question, the system searches our database for the exact legal clauses and forces the LLM to generate an answer *strictly* based on those retrieved clauses.

## 🏗️ Architecture & Tech Stack

This project is built 100% locally to ensure data privacy and zero API costs.

* **Language:** Python 3.9+
* **Orchestration:** [LangChain](https://python.langchain.com/)
* **Document Parsing & Chunking:** LangChain `MarkdownHeaderTextSplitter` & `RecursiveCharacterTextSplitter` (Two-stage semantic chunking)
* **Embedding Model:** HuggingFace `sentence-transformers/all-MiniLM-L6-v2`
* **Vector Database:** [ChromaDB](https://www.trychroma.com/) (Persistent local storage)
* **Generative LLM:** [Ollama](https://ollama.com/) running `llama3.2` locally
* **User Interface:** [Streamlit](https://streamlit.io/) (single-page chat UI in app.py)

## 📂 Project Structure

```text
terms-privacy-decoder/
├── data/
│   ├── raw/                  # Raw .md files (e.g., Amazon, TikTok, Discord)
│   └── chroma/               # Generated Chroma vector database (created automatically)
├── src/
│   ├── ingestion/
│   │   ├── loader.py         # Parses markdown files, adds metadata, and chunks text
│   │   └── indexer.py        # Generates embeddings and builds the Chroma vector store
│   └── generation/
│       └── rag_chain.py      # Main pipeline: Retrieves context, augments prompt, and runs LLM
├── app.py                    # User Interface using Streamlit
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

## 🚀 Setup & Installation

### 1. Prerequisites

* Python 3.9 or higher installed.
* [Ollama](https://ollama.com/) installed and running on your machine.

### 2. Environment Setup

Clone the repository and set up your Python virtual environment:

```bash
# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
# On Mac/Linux:
source .venv/bin/activate
# On Windows:
# .venv\Scripts\activate

# Install all required Python packages
pip install -r requirements.txt
```

### 3. Download the Local LLM

Ensure the Ollama application is running in the background, then pull the language model:

```bash
ollama pull llama3.2
```

## 🛠️ How to Run the Pipeline

The pipeline is split into two distinct phases: **Ingestion** and **Generation**.

### Step 1: Ingestion & Indexing (Building the Database)

Run the indexer to process the raw `.md` privacy policies, split them into structural chunks, convert them to vectors, and store them in ChromaDB.

```bash
python -m src.ingestion.indexer
```

*Expected Output:* You should see terminal messages confirming that the files were loaded, chunked, and indexed successfully.

### Step 2: Generation (Running the Interactive Chat)

Start the interactive RAG pipeline to ask questions about the privacy policies.
Make sure Ollama is running, then choose one option:

**Option A: Web UI (Streamlit)**
```bash
streamlit run app.py
```
This opens the chat page at `http://localhost:8501`. Type your question in the chat box, and a typing indicator shows while the answer is generated. Use **Clear chat** to reset the conversation.

**Option B: Terminal chat**
```bash
python -m src.generation.rag_chain
```

You will be prompted to enter a question (e.g., *"Does TikTok share my data with third parties?"*). The system will search the vector database, format the retrieved context with source citations, and generate an answer grounded in the legal text. Type `exit` to shut down the decoder.

## 🧠 Evaluation & Key Design Choices

1. **Two-Stage Chunking:** We first split documents using Markdown headers (`#`, `##`) to preserve logical legal sections, followed by character chunking to respect vector token limits.
2. **Metadata Retention:** Every chunk retains metadata (`app`, `doc_type`) so the LLM can explicitly cite which company's policy it is quoting.
3. **Hallucination Prevention:** The `PromptTemplate` is strictly engineered to reply *"I cannot find the answer"* if the vector search does not yield relevant clauses, ensuring complete faithfulness to the source text.