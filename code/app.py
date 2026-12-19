import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
# Menggunakan langchain_chroma sesuai praktik terbaru untuk menghilangkan warning
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
import os

# ==========================================
# 1. KONFIGURASI HALAMAN & CSS ESTETIKA KIMI
# ==========================================
st.set_page_config(page_title="Decal - Nutrition AI", layout="wide", initial_sidebar_state="collapsed")

# Injeksi CSS untuk membuat logo DECAL di tengah dan tampilan yang clean
st.markdown("""
<style>
    /* Menyembunyikan elemen bawaan Streamlit agar lebih bersih */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}

    /* Styling untuk layar awal (Kosong) */
    .title-container {
        display: flex;
        justify-content: center;
        align-items: center;
        height: 60vh;
        flex-direction: column;
    }
    .decal-title {
        font-size: 5rem;
        font-weight: 800;
        letter-spacing: 0.3rem;
        color: #E2E8F0;
        font-family: 'Inter', sans-serif;
    }
</style>
""", unsafe_allow_html=True)

try:
    google_api_key = st.secrets["GOOGLE_API_KEY"]
except (FileNotFoundError, KeyError):
    google_api_key = os.environ.get("GOOGLE_API_KEY")

if not google_api_key:
    st.error("Atur GOOGLE_API_KEY melalui environment atau Streamlit secrets sebelum menjalankan aplikasi.")
    st.stop()

# ==========================================
# 2. INISIALISASI SISTEM RAG BERMEMORI
# ==========================================
@st.cache_resource
def load_rag_system():
    # Load Embedding & Vector DB
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    vectorstore = Chroma(persist_directory="./chroma_db_nutrisi", embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 10})

    # Inisialisasi LLM (Gunakan Gemini 2.5 Pro untuk kemampuan analitik terbaik)
    llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash", google_api_key=google_api_key)

    # Prompt Sistem dengan Injeksi Memori
    system_prompt = (
        "Nama Anda adalah 'Decal', asisten nutrisi analitis dan presisi. "
        "Jawab pertanyaan pengguna HANYA berdasarkan konteks dokumen yang dilampirkan. "
        "Jangan membuat asumsi numerik. "
        "Jika data spesifik tidak ada dalam konteks, Anda wajib menyatakan: 'Informasi tidak ditemukan di dalam dokumen rujukan.' "
        "Selalu kutip sumber secara spesifik di akhir kalimat (Misal: [Peraturan BPOM No X, Pasal Y]).\n\n"
        "Konteks Referensi:\n{context}"
    )

    # MessagesPlaceholder adalah kunci untuk membuat LLM "ingat" percakapan sebelumnya
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ])

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Chain Pemrosesan Utama
    rag_chain_from_docs = (
        RunnablePassthrough.assign(context=(lambda x: format_docs(x["context"])))
        | prompt
        | llm
        | StrOutputParser()
    )

    rag_chain_with_source = RunnableParallel(
            context=(lambda x: x["input"]) | retriever,
            input=(lambda x: x["input"]),
            chat_history=(lambda x: x["chat_history"])
        ).assign(answer=rag_chain_from_docs)

    return rag_chain_with_source

rag_chain = load_rag_system()

# ==========================================
# 3. MANAJEMEN MEMORI PERCAKAPAN (SESSION STATE)
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []

# ==========================================
# 4. RENDER ANTARMUKA PENGGUNA (UI)
# ==========================================

# Jika percakapan masih kosong, tampilkan logo DECAL di tengah
if len(st.session_state.messages) == 0:
    st.markdown('<div class="title-container"><h1 class="decal-title">DECAL</h1></div>', unsafe_allow_html=True)

# Render riwayat percakapan yang ada di memori
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Render panel dokumen sumber di dalam chat (bukan lagi di kolom terpisah)
        if message["role"] == "assistant" and "sources" in message and message["sources"]:
            with st.expander("🔍 Inspeksi Referensi Dokumen"):
                for i, doc in enumerate(message["sources"]):
                    st.markdown(f"**Sumber {i+1}:** {doc.metadata.get('dokumen')} | **Bagian:** {doc.metadata.get('bagian')}")
                    st.markdown(f"> {doc.page_content}")
                    st.divider()

# ==========================================
# 5. INPUT PENGGUNA & EKSEKUSI
# ==========================================
user_query = st.chat_input("Tanyakan apa saja seputar nutrisi, pedoman, atau regulasi...")

if user_query:
    # 1. Cetak kueri pengguna ke layar dan simpan ke memori
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    # 2. Konversi format memori Streamlit ke memori LangChain (HumanMessage/AIMessage)
    langchain_history = []
    # Loop semua pesan kecuali yang terakhir (karena yang terakhir adalah input saat ini)
    for msg in st.session_state.messages[:-1]:
        if msg["role"] == "user":
            langchain_history.append(HumanMessage(content=msg["content"]))
        else:
            langchain_history.append(AIMessage(content=msg["content"]))

    # 3. Panggil LLM Decal
    with st.chat_message("assistant"):
        with st.spinner("Decal sedang menganalisis dokumen..."):

            # Injeksi kueri baru DAN riwayat percakapan ke dalam rantai RAG
            response = rag_chain.invoke({
                "input": user_query,
                "chat_history": langchain_history
            })

            answer = response["answer"]
            source_docs = response["context"]

            # Tampilkan jawaban Decal
            st.markdown(answer)

            # Tampilkan rujukan yang ditarik oleh Vector DB
            if source_docs:
                with st.expander("🔍 Inspeksi Referensi Dokumen"):
                    for i, doc in enumerate(source_docs):
                        st.markdown(f"**Sumber {i+1}:** {doc.metadata.get('dokumen')} | **Bagian:** {doc.metadata.get('bagian')}")
                        st.markdown(f"> {doc.page_content}")
                        st.divider()

    # 4. Simpan jawaban dan sumber referensinya ke dalam memori
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": source_docs
    })