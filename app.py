import os
import re
from pathlib import Path

import streamlit as st
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

DATA_DIR = Path(__file__).parent / "ICICI_DATA"

PROMPT = ChatPromptTemplate.from_template("""
You are an Intelligent ICICI Banking Knowledge Assistant.
Answer the question using only the information in the context.
Do not use outside knowledge. If the context does not contain the answer, say:
"The supplied banking documents do not contain this information."
Give a concise, clear answer in simple English. When useful, mention the relevant
policy, procedure or required documents. Do not invent interest rates, limits,
charges, dates, exceptions or contact details
Do not repeat the same point twice.
For complaint questions, also mention the escalation steps if they are in the context.

<context>
{context}
</context>

Question: {question}
Answer:
""")

SUGGESTIONS = {
    ":material/savings: Savings interest": "How many times per year is interest paid on a Savings Account?",
    ":material/badge: KYC": "What is KYC and why is it required?",
    ":material/lock_clock: Fixed deposits": "How is interest calculated on a fixed deposit?",
    ":material/shield: Unauthorised transactions": "What is my liability for an unauthorised transaction?",
}

st.set_page_config(page_title="Banking Knowledge Assistant",
                   page_icon=":material/account_balance:", layout="centered")


def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except (KeyError, FileNotFoundError):
        return os.getenv("GROQ_API_KEY", "")


@st.cache_resource(show_spinner="Reading the bank documents. The first run takes a few minutes.")
def build_store():
    docs = []
    for pdf in sorted(DATA_DIR.rglob("*.pdf")):
        for number, page in enumerate(PdfReader(pdf).pages, start=1):
            text = re.sub(r"(?m)^\s*\d+\s*$", "", page.extract_text() or "")
            text = re.sub(r"\s+", " ", text)
            text = re.sub(r"\s+([.,;:!?])", r"\1", text).strip()
            if text:
                docs.append(Document(page_content=text,
                                     metadata={"source": pdf.name, "page": number}))
    if not docs:
        return None, 0, 0
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100,
                                              separators=["\n\n", "\n", ". ", " ", ""])
    chunks = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    store = Chroma.from_documents(chunks, embeddings, collection_name="bank_information")
    files = len({d.metadata["source"] for d in docs})
    return store, files, len(chunks)


def show_sources(sources):
    with st.expander(f"Sources used ({len(sources)})", icon=":material/description:"):
        for source in sources:
            with st.container(border=True):
                st.badge(f"{source['file']}, page {source['page']}", color="orange")
                st.text(source["text"])


st.session_state.setdefault("messages", [])
store, file_count, chunk_count = build_store()

with st.sidebar:
    st.header(":material/account_balance: Knowledge desk")
    left, right = st.columns(2)
    left.metric("Documents", file_count)
    right.metric("Passages", chunk_count)
    api_key = get_api_key() or st.text_input("Groq API key", type="password")
    top_k = st.slider("Passages per answer", 2, 8, 4)
    if st.button("Clear chat", icon=":material/delete:", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    st.caption("Student project. Not an official ICICI Bank service. "
               "Never share your PIN, OTP or password.")

st.title("ICICI Banking Knowledge Assistant")
st.write("Ask about deposits, KYC, cheques and customer protection. "
         "Every answer comes with the pages it was drawn from.")

if store is None:
    st.warning(f"No readable PDFs found. Put your PDF files in {DATA_DIR} and restart the app.")
    st.stop()

picked = None
if not st.session_state.messages:
    choice = st.pills("Try a question", list(SUGGESTIONS), key="suggestion")
    picked = SUGGESTIONS.get(choice)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

question = st.chat_input("Type your banking question") or picked

if question:
    if not api_key:
        st.info("Enter your Groq API key in the sidebar, then ask again.")
        st.stop()
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            found = store.similarity_search(question, k=top_k)
            context = "\n\n".join(
                f"Source: {d.metadata['source']}\nContent: {d.page_content}" for d in found)
            llm = ChatGroq(model="openai/gpt-oss-120b", api_key=api_key,
                           temperature=0.2, max_tokens=1200, reasoning_effort="medium")
            chain = PROMPT | llm | StrOutputParser()
            answer = st.write_stream(chain.stream({"context": context, "question": question}))
        except Exception as error:
            st.session_state.messages.pop()
            st.error(f"Could not get an answer. Check your API key and internet. Details: {error}")
            st.stop()
        sources = [{"file": d.metadata["source"], "page": d.metadata["page"],
                    "text": d.page_content} for d in found]
        show_sources(sources)
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources})