# 07 - Retrieval Augmented Generation (RAG)

## Khái niệm

RAG là kỹ thuật kết hợp tìm kiếm tài liệu + LLM để trả lời câu hỏi dựa trên dữ liệu riêng.

**Vấn đề LLM thuần giải quyết không tốt:**
- Dữ liệu riêng tư (nội bộ công ty, tài liệu cá nhân)
- Thông tin mới hơn ngày training
- Cần trích dẫn nguồn chính xác

**Luồng RAG:**

```
Câu hỏi -> [Embed câu hỏi] -> [Tìm trong VectorDB] -> [Lấy tài liệu liên quan]
         -> [Ghép vào prompt] -> [LLM trả lời dựa trên tài liệu]
```

---

## Các thành phần

| Thành phần | Vai trò |
|---|---|
| **Document Loader** | Đọc file (PDF, TXT, Web...) |
| **Text Splitter** | Chia tài liệu thành chunk nhỏ |
| **Embedding Model** | Chuyển text thành vector số |
| **Vector Store** | Lưu và tìm kiếm vector |
| **Retriever** | API truy xuất tài liệu liên quan |

---

## 1. Document Loaders

```python
from langchain_community.document_loaders import (
    TextLoader,             # File .txt
    PyPDFLoader,            # File .pdf
    WebBaseLoader,          # Trang web
    CSVLoader,              # File .csv
    DirectoryLoader,        # Đọc cả folder
)

# Đọc PDF
loader = PyPDFLoader("tai_lieu.pdf")
docs = loader.load()   # list[Document]

# Đọc web
loader = WebBaseLoader("https://example.com/article")
docs = loader.load()

# Đọc tất cả .txt trong folder
loader = DirectoryLoader("./data/", glob="*.txt", loader_cls=TextLoader)
docs = loader.load()
```

Mỗi `Document` có: `doc.page_content` (nội dung) + `doc.metadata` (nguồn...).

---

## 2. Text Splitters

```python
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,  # Khuyến nghị cho hầu hết case
    CharacterTextSplitter,
    TokenTextSplitter,
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,        # Số ký tự mỗi chunk
    chunk_overlap=200,      # Ký tự overlap giữa chunk (giữ ngữ cảnh)
    separators=["\n\n", "\n", " ", ""],  # Thứ tự ưu tiên để cắt
)

chunks = splitter.split_documents(docs)
# chunks: list[Document] với nội dung nhỏ hơn
```

**Tại sao cần overlap?** Tránh mất thông tin khi câu bị cắt ngang ranh giới.

---

## 3. Embedding Models

```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Embed một câu
vector = embeddings.embed_query("Python là gì?")
# vector: list[float] (1536 chiều)

# Embed nhiều document
vectors = embeddings.embed_documents(["doc 1", "doc 2"])
```

### Embedding miễn phí (local)

```bash
pip install langchain-huggingface sentence-transformers
```

```python
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
```

---

## 4. Vector Stores

### FAISS (local, nhanh)

```bash
pip install faiss-cpu
```

```python
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()

# Tạo VectorStore từ documents
vectorstore = FAISS.from_documents(chunks, embeddings)

# Lưu ra disk
vectorstore.save_local("./faiss_index")

# Load lại
vectorstore = FAISS.load_local(
    "./faiss_index",
    embeddings,
    allow_dangerous_deserialization=True,
)
```

### ChromaDB (có UI, phù hợp dev)

```bash
pip install chromadb langchain-chroma
```

```python
from langchain_chroma import Chroma

vectorstore = Chroma.from_documents(
    chunks,
    embeddings,
    persist_directory="./chroma_db",
    collection_name="my_documents",
)
```

---

## 5. Retriever

```python
# Lấy 4 document liên quan nhất
retriever = vectorstore.as_retriever(
    search_type="similarity",   # "mmr" để đa dạng hơn
    search_kwargs={"k": 4},
)

relevant_docs = retriever.invoke("Python có dùng cho AI không?")
for doc in relevant_docs:
    print(doc.page_content[:200])
```

---

## Pipeline RAG hoàn chỉnh

```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


def build_rag_chain(file_path: str):
    # 1. Load
    docs = TextLoader(file_path, encoding="utf-8").load()

    # 2. Split
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    # 3. Embed + Store
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 4. Prompt
    prompt = ChatPromptTemplate.from_template("""
Trả lời câu hỏi dựa HOÀN TOÀN trên tài liệu bên dưới.
Nếu không tìm thấy thông tin, hãy nói "Tài liệu không đề cập đến điều này."

Tài liệu:
{context}

Câu hỏi: {question}
""")

    # 5. Chain
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    def format_docs(docs):
        return "\n\n---\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


# Sử dụng
chain = build_rag_chain("company_policy.txt")
answer = chain.invoke("Chính sách nghỉ phép của công ty là gì?")
print(answer)
```

---

## So sánh Vector Stores

| Store | Tốc độ | Persist | Scale | Khi dùng |
|---|---|---|---|---|
| **FAISS** | Nhanh | Disk | Trung bình | Dev/prod nhỏ |
| **ChromaDB** | Tốt | Disk/Memory | Trung bình | Dev, có UI |
| **Pinecone** | Cloud | Cloud | Lớn | Production lớn |
| **Weaviate** | Tốt | Cloud/Self | Lớn | Enterprise |
| **Qdrant** | Rất nhanh | Cloud/Self | Lớn | Production hiệu năng cao |

---

## Lưu ý

- `chunk_size` và `chunk_overlap` ảnh hưởng trực tiếp đến chất lượng truy xuất.
- Dùng cùng embedding model khi lưu và khi truy vấn.
- `search_type="mmr"` giúp kết quả đa dạng hơn, tránh trùng lặp.
