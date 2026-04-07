# 05 - Memory

## Khái niệm

Memory cho phép LLM nhớ lại lịch sử hội thoại giữa các lần gọi.  
Không có Memory, mỗi lời gọi LLM là độc lập, AI không biết bạn đã nói gì trước đó.

---

## Vấn đề cần giải quyết

```
User: "Tôi đang học Python"
AI:   "Tốt lắm! Python rất hay."

User: "Cho tôi bài tập về ngôn ngữ đó"
AI:   "Bạn muốn bài tập về ngôn ngữ nào?"  <-- AI quên mất!
```

Sau khi thêm Memory → AI nhớ ngữ cảnh từ đầu hội thoại.

---

## Cách hiện đại: `RunnableWithMessageHistory`

Đây là cách được khuyến nghị hiện tại (LangChain 0.3+).

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# 1. Khởi tạo store lưu session
session_store: dict[str, InMemoryChatMessageHistory] = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in session_store:
        session_store[session_id] = InMemoryChatMessageHistory()
    return session_store[session_id]

# 2. Tạo chain
llm = ChatOpenAI(model="gpt-4o-mini")

prompt = ChatPromptTemplate.from_messages([
    ("system", "Bạn là trợ lý hữu ích."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

base_chain = prompt | llm

# 3. Bọc vào RunnableWithMessageHistory
chain_with_memory = RunnableWithMessageHistory(
    base_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

# 4. Sử dụng
config = {"configurable": {"session_id": "user-001"}}

reply1 = chain_with_memory.invoke({"input": "Tôi đang học Python"}, config=config)
reply2 = chain_with_memory.invoke({"input": "Cho tôi bài tập về nó"}, config=config)

print(reply1.content)
print(reply2.content)
```

---

## Các loại Chat History Store

### `InMemoryChatMessageHistory` - Lưu trong RAM

```python
from langchain_core.chat_history import InMemoryChatMessageHistory

history = InMemoryChatMessageHistory()
history.add_user_message("Xin chào")
history.add_ai_message("Chào bạn!")
print(history.messages)
```

**Khi nào dùng**: Development, testing, single-process app.  
**Nhược điểm**: Mất khi restart server.

---

### `RedisChatMessageHistory` - Lưu vào Redis (production)

```bash
pip install langchain-community redis
```

```python
from langchain_community.chat_message_histories import RedisChatMessageHistory

history = RedisChatMessageHistory(
    session_id="user-001",
    url="redis://localhost:6379",
    ttl=3600,  # hết hạn sau 1 giờ
)
```

**Khi nào dùng**: Production, multi-instance, cần persist qua restart.

---

### `SQLChatMessageHistory` - Lưu vào SQL Database

```python
from langchain_community.chat_message_histories import SQLChatMessageHistory

history = SQLChatMessageHistory(
    session_id="user-001",
    connection="sqlite:///chat_history.db",
)
```

**Khi nào dùng**: Cần lưu lịch sử vĩnh viễn, audit, analytics.

---

## Quản lý kích thước lịch sử (Token Management)

Lịch sử dài sẽ tốn nhiều token. Cần cắt bớt hoặc tóm tắt.

### Cách 1: Giữ N message cuối

```python
from langchain_core.chat_history import InMemoryChatMessageHistory

class TrimmedHistory(InMemoryChatMessageHistory):
    max_messages: int = 10

    def add_message(self, message):
        super().add_message(message)
        # Giữ tối đa max_messages
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]
```

### Cách 2: Dùng `trim_messages()`

```python
from langchain_core.messages import trim_messages

trimmed = trim_messages(
    messages,
    max_tokens=1000,
    strategy="last",         # giữ phần cuối
    token_counter=llm,       # dùng llm để đếm token
    include_system=True,     # luôn giữ system message
)
```

---

## Ví dụ thực tế: Multi-user Chatbot

```python
# chatbot/session_manager.py
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


class ChatbotService:
    def __init__(self):
        self._store: dict[str, InMemoryChatMessageHistory] = {}
        self._chain = self._build_chain()

    def _build_chain(self) -> RunnableWithMessageHistory:
        llm = ChatOpenAI(model="gpt-4o-mini")
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Bạn là trợ lý hỗ trợ khách hàng của shop thời trang."),
            MessagesPlaceholder("history"),
            ("human", "{input}"),
        ])
        return RunnableWithMessageHistory(
            prompt | llm,
            self._get_history,
            input_messages_key="input",
            history_messages_key="history",
        )

    def _get_history(self, session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in self._store:
            self._store[session_id] = InMemoryChatMessageHistory()
        return self._store[session_id]

    def chat(self, user_id: str, message: str) -> str:
        config = {"configurable": {"session_id": user_id}}
        response = self._chain.invoke({"input": message}, config=config)
        return response.content

    def clear_session(self, user_id: str) -> None:
        self._store.pop(user_id, None)
```

---

## Lưu ý quan trọng

| Vấn đề | Giải pháp |
|---|---|
| Lịch sử quá dài, tốn token | Dùng `trim_messages()` hoặc tóm tắt |
| Mất lịch sử khi restart | Dùng `RedisChatMessageHistory` hoặc SQL |
| Nhiều user cùng lúc | Phân biệt bởi `session_id` |
| Privacy - xóa lịch sử | Implement `clear_session()` |
