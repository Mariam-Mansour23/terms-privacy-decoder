"""
Streamlit web UI for the Terms & Privacy Decoder.

run from the repo root:
    streamlit run app.py

WHAT THIS FILE DOES (overview):
    PART 1 - Imports & page setup : tools we use and the browser tab settings.
    PART 2 - Styling (CSS)        : colors, banner, chat bubbles, buttons.
    PART 3 - Header               : moving banner, title and subtitle.
    PART 4 - Load the RAG chain   : connects the UI to rag_chain.py (loaded once).
    PART 5 - Chat history         : shows the previous questions and answers.
    PART 6 - Clear chat button    : resets the conversation.
    PART 7 - New question         : sends the question to the RAG chain and
                                    shows the answer (with typing dots).
"""

# ---------------------------------------------------------------------------
# PART 1: IMPORTS & PAGE SETUP
# ---------------------------------------------------------------------------
# streamlit = builds the webpage directly from Python (no HTML/JS needed).
import streamlit as st

# build_rag_pipeline = our existing RAG chain (search -> prompt -> Llama -> text).
from src.generation.rag_chain import build_rag_pipeline

# Browser tab title/icon and a centered page layout.
st.set_page_config(page_title="Terms & Privacy Decoder", page_icon="🕵️", layout="centered")


# ---------------------------------------------------------------------------
# PART 2: STYLING (CSS)
# Colors come from the Hayah reference pages:
#   #4E2209 dark brown | #F9F5E7 beige | #C6A196 rose | #E3CACA light pink
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* Keep the page light and brown, even if the computer is in dark mode */
:root { color-scheme: light; }
.stApp, .stApp p, .stApp label { color:#4E2209; }

/* Hide Streamlit's top-right menu / header / footer */
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
#MainMenu, footer { display:none !important; }

/* Page background + space at the top for the banner */
.stApp { background:#F9F5E7; }
.block-container { padding-top:4.5rem; }

/* Full-width banner pinned to the very top, text scrolls from right to left */
.ticker { position:fixed; top:0; left:0; width:100%; z-index:1000; height:40px; line-height:40px;
          background:#4E2209; color:#F9F5E7; overflow:hidden; white-space:nowrap;
          font-family:Cambria,Georgia,serif; font-size:0.95rem; }
.ticker span { display:inline-block; padding-left:100%; animation:scroll 22s linear infinite; }
@keyframes scroll { to { transform:translateX(-100%); } }

/* Title and subtitle */
.title { text-align:center; color:#4E2209; font-family:Cambria,Georgia,serif;
         font-weight:bold; font-size:2.6rem; margin:10px 0 0; }
.sub { text-align:center; color:#C6A196; margin-bottom:18px; }

/* Chat bubbles */
[data-testid="stChatMessage"] { background:#E3CACA55; border-radius:12px; }
[data-testid="stChatMessage"] * { color:#4E2209; }

/* Question box: palette shade instead of white/grey */
[data-testid="stBottom"], [data-testid="stBottom"] > div { background:#F9F5E7; }
[data-testid="stChatInput"] { background:#E3CACA; border:1px solid #C6A196; border-radius:12px; }
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] textarea {
    background:#E3CACA !important; color:#4E2209 !important; }
[data-testid="stChatInput"] textarea::placeholder { color:#4E2209; opacity:.6; }
[data-testid="stChatInput"] button { background:#C6A196; color:white; }

/* "Clear chat" styled like the "Sign up!" link: no background, centered, smooth hover */
.stButton { display:flex; justify-content:center; }
.stButton button { background:transparent !important; border:none !important; box-shadow:none !important;
                   transition:transform .3s ease, color .3s ease; }
.stButton button p { color:#C6A196; text-decoration:underline; transition:color .3s ease; }
.stButton button:hover { transform:scale(1.1); }
.stButton button:hover p { color:#4E2209; }

/* WhatsApp-style typing dots (three dots that bounce one after another) */
.dots span { display:inline-block; width:9px; height:9px; margin:0 2px; border-radius:50%;
             background:#C6A196; animation:blink 1.2s infinite both; }
.dots span:nth-child(2) { animation-delay:.2s; }
.dots span:nth-child(3) { animation-delay:.4s; }
@keyframes blink { 0%,80%,100% { opacity:.2; transform:translateY(0); }
                   40% { opacity:1; transform:translateY(-4px); } }
</style>
""", unsafe_allow_html=True)

# The typing-dots HTML, shown while the model is thinking.
TYPING = '<div class="dots"><span></span><span></span><span></span></div>'


# ---------------------------------------------------------------------------
# PART 3: HEADER
# Moving banner + project title + one-line description.
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="ticker"><span>Terms &amp; Privacy Decoder • A Retrieval-Augmented Generation '
    'System for Simplifying Terms of Service and Privacy Policies</span></div>',
    unsafe_allow_html=True)
st.markdown('<div class="title">Terms &amp; Privacy Decoder</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">An assistant that answers questions about apps\' privacy policies</div>',
            unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# PART 4: LOAD THE RAG CHAIN
# Streamlit re-runs this whole file after every click/message, so we cache the
# chain: the database and models are loaded only ONCE, not on every question.
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading database and model...")
def load_chain():
    return build_rag_pipeline()


chain = load_chain()

# session_state = memory that survives between re-runs (keeps the chat history).
if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------------------------------------------------------------------------
# PART 5: CHAT HISTORY
# A container keeps new messages ABOVE the Clear chat button.
# ---------------------------------------------------------------------------
chat_box = st.container()
with chat_box:
    # Redraw every previous message (role is "user" or "assistant").
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])


# ---------------------------------------------------------------------------
# PART 6: CLEAR CHAT BUTTON
# Centered under the chat; empties the history and refreshes the page.
# ---------------------------------------------------------------------------
if st.button("Clear chat"):
    st.session_state.messages = []
    st.rerun()


# ---------------------------------------------------------------------------
# PART 7: NEW QUESTION
# Input : the text typed in the chat box.   Output: the answer shown in the chat.
# ---------------------------------------------------------------------------
if question := st.chat_input("Ask a question about the privacy policies..."):
    # 1. Save and show the user's question.
    st.session_state.messages.append({"role": "user", "content": question})
    with chat_box:
        with st.chat_message("user"):
            st.markdown(question)

        # 2. Show typing dots, run the RAG chain, then replace dots with the answer.
        with st.chat_message("assistant"):
            slot = st.empty()                                # a slot we can overwrite
            slot.markdown(TYPING, unsafe_allow_html=True)    # typing dots
            try:
                answer = chain.invoke(question)              # search -> prompt -> Llama
            except Exception as e:
                answer = f"⚠️ Something went wrong: {e}\n\nIs Ollama running?"
            slot.markdown(answer)                            # dots replaced by answer

    # 3. Save the answer so it appears in the history on the next re-run.
    st.session_state.messages.append({"role": "assistant", "content": answer})