# LangChain Learning Roadmap

> Danh cho nguoi da biet RAG, MCP. Muc tieu: nam chac LangChain tu thuc hanh.

---

## Tong quan

| Thong tin | Chi tiet |
|---|---|
| Trinh do | Da biet RAG, MCP |
| Muc tieu | Lam chu LangChain de xay dung AI app thuc te |
| Thoi gian du kien | 2 - 3 tuan (1-2 gio/ngay) |
| Ngon ngu | Python 3.10+ |
| LangChain version | 0.3.x |

---

## Cai dat moi truong

```bash
pip install langchain langchain-google-genai langchain-community langchain-chroma python-dotenv
```

File `.env` chung cho tat ca subtask:
```env
GOOGLE_API_KEY=AIza...
```

---

## MAIN TASK: Xay dung RAG Chatbot nang cao voi LangChain

> Ket qua cuoi cung: mot chatbot co the hoi dap dua vao tai lieu PDF, nho lich su hoi thoai, su dung agent tu dong tra loi, co output co cau truc.

---

## SUBTASK 1 — LangChain la gi, co gi khac voi code tay?

**Muc tieu:** Hieu tai sao dung LangChain thay vi goi Gemini API truc tiep.

**Khai niem can biet:**
- `LLMChain` vs `chain = prompt | llm`
- LCEL (LangChain Expression Language) — pipe `|`
- `Runnable` — interface chung cho tat ca component

**Viet code:**

```python
# subtask_01_intro.py
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
response = llm.invoke([HumanMessage(content="LangChain la gi?")])
print(response.content)
```

**Output:** In duoc cau tra loi tu LLM.

**Cau hoi tu kiem tra:**
- `invoke()` khac `call()` nhu the nao?
- Tai sao dung `HumanMessage` thay vi truyen string thang?

---

## SUBTASK 2 — Prompt Template: tao prompt dong

**Muc tieu:** Khong hardcode prompt, tao template tai su dung duoc.

**Khai niem can biet:**
- `ChatPromptTemplate`
- `SystemMessage`, `HumanMessage`, `AIMessage`
- `.format_messages()` vs `.invoke()`

**Viet code:**

```python
# subtask_02_prompt.py
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

prompt = ChatPromptTemplate.from_messages([
    ("system", "Ban la chuyen gia ve {domain}."),
    ("human", "{question}"),
])

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")
chain = prompt | llm

result = chain.invoke({"domain": "Python", "question": "List la gi?"})
print(result.content)
```

**Output:** Tra loi theo domain duoc inject vao system prompt.

**Cau hoi tu kiem tra:**
- `from_messages` nhan vao ki hieu `("system", ...)` hay object `SystemMessage`?
- Tai sao phai dung template thay vi f-string?

---

## SUBTASK 3 — Output Parser: ep kieu ket qua

**Muc tieu:** Nhan ket qua LLM dang JSON, list, pydantic thay vi raw string.

**Khai niem can biet:**
- `StrOutputParser`, `JsonOutputParser`
- `PydanticOutputParser`
- `.with_structured_output()`

**Viet code:**

```python
# subtask_03_output_parser.py
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

class BookInfo(BaseModel):
    title: str = Field(description="Ten sach")
    author: str = Field(description="Tac gia")
    year: int = Field(description="Nam xuat ban")

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
structured_llm = llm.with_structured_output(BookInfo)

prompt = ChatPromptTemplate.from_messages([
    ("human", "Cho toi biet ve sach: {book_name}")
])

chain = prompt | structured_llm
result = chain.invoke({"book_name": "Clean Code"})

print(result.title)    # Clean Code
print(result.author)   # Robert C. Martin
print(type(result))    # <class 'BookInfo'>
```

**Output:** Object Pydantic co du lieu sach day du.

**Cau hoi tu kiem tra:**
- `.with_structured_output()` hoat dong nhu the nao (function calling hay JSON mode)?
- Khi nao dung `JsonOutputParser` thay vi `PydanticOutputParser`?

---

## SUBTASK 4 — Memory: luu lich su hoi thoai

**Muc tieu:** LLM nho duoc nguoi dung da hoi gi truoc do.

**Khai niem can biet:**
- `RunnableWithMessageHistory`
- `InMemoryChatMessageHistory`
- `session_id` — phan biet nguoi dung

**Viet code:**

```python
# subtask_04_memory.py
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")
prompt = ChatPromptTemplate.from_messages([
    ("system", "Ban la tro ly thu vi."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

chain = prompt | llm
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

chain_with_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

config = {"configurable": {"session_id": "user_123"}}
chain_with_history.invoke({"input": "Ten toi la SAN"}, config=config)
r2 = chain_with_history.invoke({"input": "Ten toi la gi?"}, config=config)
print(r2.content)  # Phai tra loi duoc "Ten ban la SAN"
```

**Output:** LLM nho ten nguoi dung sau 2 luot hoi.

**Cau hoi tu kiem tra:**
- `MessagesPlaceholder` lam gi trong prompt?
- Luu lich su vao Redis thay vi RAM thi can thay doi gi?

---

## SUBTASK 5 — Document Loader & Text Splitter

**Muc tieu:** Doc file PDF/TXT, chia thanh chunk de nap vao vector store.

**Khai niem can biet:**
- `PyPDFLoader`, `TextLoader`
- `RecursiveCharacterTextSplitter`
- `chunk_size`, `chunk_overlap`

**Viet code:**

```python
# subtask_05_loader.py
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

with open("sample.txt", "w", encoding="utf-8") as f:
    f.write("LangChain la framework de xay dung ung dung AI. " * 50)

loader = TextLoader("sample.txt", encoding="utf-8")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20,
)
chunks = splitter.split_documents(docs)

print(f"Tong so chunk: {len(chunks)}")
print(f"Chunk dau tien:\n{chunks[0].page_content}")
```

**Output:** In ra so chunk va noi dung chunk dau tien.

**Cau hoi tu kiem tra:**
- `chunk_overlap` co tac dung gi voi chat luong RAG?
- Tai sao dung `RecursiveCharacterTextSplitter` chu khong dung `CharacterTextSplitter`?

---

## SUBTASK 6 — Vector Store & Embedding (RAG buoc 1)

**Muc tieu:** Nap chunk vao Chroma vector store, tim kiem semantic.

**Khai niem can biet:**
- `GoogleGenerativeAIEmbeddings`
- `Chroma` vector store
- `.similarity_search()`

**Viet code:**

```python
# subtask_06_vectorstore.py
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

docs = [
    Document(page_content="Python la ngon ngu lap trinh da nang."),
    Document(page_content="LangChain giup xay dung AI app."),
    Document(page_content="RAG ket hop retrieval voi generation."),
]

embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
vector_store = Chroma.from_documents(docs, embeddings)

results = vector_store.similarity_search("AI va LangChain", k=2)
for r in results:
    print(r.page_content)
```

**Output:** In 2 doc lien quan nhat den query.

**Cau hoi tu kiem tra:**
- Embedding la gi? Tai sao can embedding de tim kiem?
- Chroma luu du lieu o dau khi khong set `persist_directory`?

---

## SUBTASK 7 — RAG Chain hoan chinh

**Muc tieu:** Ket hop retriever + prompt + LLM thanh pipeline RAG day du.

**Khai niem can biet:**
- `.as_retriever()`
- `create_retrieval_chain`
- `create_stuff_documents_chain`

**Viet code:**

```python
# subtask_07_rag_chain.py
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

docs = [
    Document(page_content="SAN la lap trinh vien Python chuyen nghiep."),
    Document(page_content="SAN da lam viec 3 nam voi AI va LangChain."),
]
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
vector_store = Chroma.from_documents(docs, embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 2})

prompt = ChatPromptTemplate.from_messages([
    ("system", "Tra loi dua tren context sau:\n\n{context}"),
    ("human", "{input}"),
])

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
combine_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, combine_chain)

result = rag_chain.invoke({"input": "SAN co kinh nghiem gi?"})
print(result["answer"])
```

**Output:** Tra loi dua tren noi dung document da nap.

**Cau hoi tu kiem tra:**
- `create_stuff_documents_chain` lam gi voi nhieu document?
- Khi context qua dai thi can strategy nao?

---

## SUBTASK 8 — Tools & Agent co ban

**Muc tieu:** Cho LLM tu quyet dinh goi tool nao de tra loi.

**Khai niem can biet:**
- `@tool` decorator
- `create_react_agent`
- `AgentExecutor`

**Viet code:**

```python
# subtask_08_agent.py
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub

@tool
def tinh_tong(a: int, b: int) -> int:
    """Tinh tong hai so nguyen."""
    return a + b

@tool
def tinh_tich(a: int, b: int) -> int:
    """Tinh tich hai so nguyen."""
    return a * b

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
tools = [tinh_tong, tinh_tich]

prompt = hub.pull("hwchase17/react")
agent = create_react_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

result = executor.invoke({"input": "5 cong 3 roi nhan voi 2 la bao nhieu?"})
print(result["output"])
```

**Output:** Agent tu chon dung 2 tool, in ket qua chinh xac (16).

**Cau hoi tu kiem tra:**
- ReAct la gi? Khac gi function calling thuan tuy?
- `verbose=True` in ra nhung gi? Co ich khi nao?

---

## SUBTASK 9 — LCEL nang cao: bat loi va stream

**Muc tieu:** Xu ly fallback, bat loi, stream response theo thoi gian thuc.

**Khai niem can biet:**
- `.stream()` — tra ket qua tung phan
- `.with_fallbacks()` — du phong khi LLM loi
- `.with_retry()` — tu dong thu lai

**Viet code:**

```python
# subtask_09_lcel_advanced.py
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
prompt = ChatPromptTemplate.from_messages([("human", "{input}")])
parser = StrOutputParser()

chain = prompt | llm | parser

print("=== STREAM DEMO ===")
for chunk in chain.stream({"input": "Viet 5 dieu thu vi ve Python"}):
    print(chunk, end="", flush=True)
print()

chain_with_retry = chain.with_retry(stop_after_attempt=3)
result = chain_with_retry.invoke({"input": "Xin chao!"})
print(f"\n=== RETRY CHAIN ===\n{result}")
```

**Output:** Text xuat hien dan dan (stream) giong ChatGPT.

**Cau hoi tu kiem tra:**
- `.stream()` hoat dong nhu the nao phia sau?
- `.with_fallbacks([backup_llm])` dung khi nao thuc te?

---

## SUBTASK 10 — Ket hop tat ca: RAG Chatbot hoan chinh

**Muc tieu:** Chatbot doc file, nho lich su, co output co cau truc, stream.

**Checklist ket hop:**
- [ ] Load tai lieu (Subtask 5)
- [ ] Nap vao vector store (Subtask 6)
- [ ] RAG Chain tim kiem va tra loi (Subtask 7)
- [ ] Luu lich su hoi thoai (Subtask 4)
- [ ] Stream response ra console (Subtask 9)

**File output:** `subtask_10_chatbot.py`

**Buoc viet:**
1. Load va chunk tai lieu
2. Tao Chroma vector store, luu persist
3. Tao RAG chain voi history
4. Vong lap chat don gian tren terminal
5. Stream tung token ra man hinh

**Ket qua mong doi:**
```
Ban: LangChain co Memory khong?
Bot: Co, LangChain ho tro Memory thong qua... [stream dang...]
Ban: No hoat dong nhu the nao?
Bot: Nhu toi da de cap, Memory trong LangChain... [nho context cu]
```

---

## Tong ket lo trinh

```
[ST1] Intro      -> Hieu LCEL, invoke
[ST2] Prompt     -> Template dong, multi-role
[ST3] Parser     -> Pydantic, JSON output
[ST4] Memory     -> RunnableWithMessageHistory
[ST5] Loader     -> Doc file, chia chunk
[ST6] VectorDB   -> Embed va search
[ST7] RAG        -> Pipeline day du
[ST8] Agent      -> Tool calling, ReAct
[ST9] LCEL Adv   -> Stream, retry, fallback
[ST10] Full App  -> Ket hop tat ca
```

---

## Luu y khi hoc

| Diem yeu thuong gap | Giai phap |
|---|---|
| Khong hieu tai sao dung LangChain | Viet code tay truoc, sau do so sanh |
| Bi lac trong doc | Chi doc docs phien ban 0.3.x |
| Output khong dung dinh dang | Dung `with_structured_output` + Pydantic |
| Agent chay lan quanh | Set `max_iterations` trong `AgentExecutor` |
| Cost cao khi test | Dung `gemini-2.0-flash`, free tier Google AI Studio |
