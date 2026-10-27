"""
Streamlit UI for the Terms & Privacy Decoder.
Place this file in the repo ROOT (next to src/) and run:
    streamlit run app.py
"""
import streamlit as st
from src.generation.rag_chain import build_rag_pipeline

st.set_page_config(page_title="Terms & Privacy Decoder", page_icon="🕵️", layout="centered")

# ---------- Styling (colors taken from your Hayah pages) ----------
st.markdown("""
<style>
.stApp { background:#F9F5E7; }
header[data-testid="stHeader"] { background:transparent; }
.ticker { background:#4E2209; color:#F9F5E7; overflow:hidden; white-space:nowrap;
          border-radius:6px; padding:6px 0; font-family:Cambria,Georgia,serif; }
.ticker span { display:inline-block; padding-left:100%; animation:scroll 18s linear infinite; }
@keyframes scroll { to { transform:translateX(-100%); } }
.title { text-align:center; color:#4E2209; font-family:Cambria,Georgia,serif;
         font-weight:bold; font-size:2.6rem; margin:18px 0 0; }
.sub { text-align:center; color:#C6A196; margin-bottom:18px; }
[data-testid="stChatMessage"] { background:#E3CACA55; border-radius:12px; color:#4E2209; }
[data-testid="stChatMessage"] * { color:#4E2209; }
.stButton button { background:#C6A196; color:white; border:none; font-weight:bold; border-radius:5px; }
.stButton button:hover { background:#4E2209; color:#F9F5E7; }
/* WhatsApp-style typing dots */
.dots span { display:inline-block; width:9px; height:9px; margin:0 2px; border-radius:50%;
             background:#C6A196; animation:blink 1.2s infinite both; }
.dots span:nth-child(2) { animation-delay:.2s; }
.dots span:nth-child(3) { animation-delay:.4s; }
@keyframes blink { 0%,80%,100% { opacity:.2; transform:translateY(0); }
                   40% { opacity:1; transform:translateY(-4px); } }
</style>
""", unsafe_allow_html=True)

TYPING = '<div class="dots"><span></span><span></span><span></span></div>'

# ---------- Header ----------
st.markdown(
    '<div class="ticker"><span>Terms &amp; Privacy Decoder • A Retrieval-Augmented Generation '
    'System for Simplifying Terms of Service and Privacy Policies</span></div>',
    unsafe_allow_html=True)
st.markdown('<div class="title">Terms &amp; Privacy Decoder</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">An assistant that answers questions about apps\' privacy policies</div>',
            unsafe_allow_html=True)


# ---------- Load the RAG chain once (not on every rerun) ----------
@st.cache_resource(show_spinner="Loading database and model...")
def load_chain():
    return build_rag_pipeline()


chain = load_chain()

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.button("🗑️ Clear chat"):
    st.session_state.messages = []
    st.rerun()

# ---------- Chat history ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# ---------- New question ----------
if question := st.chat_input("Ask a question about the privacy policies..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        slot = st.empty()
        slot.markdown(TYPING, unsafe_allow_html=True)   # typing dots
        try:
            answer = chain.invoke(question)             # blocks until Llama answers
        except Exception as e:
            answer = f"⚠️ Something went wrong: {e}\n\nIs Ollama running?"
        slot.markdown(answer)                           # dots replaced by answer

    st.session_state.messages.append({"role": "assistant", "content": answer})
