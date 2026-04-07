# 02 - LLMs & Chat Models

## Khái niệm

| Loại | Mô tả | Ví dụ |
|---|---|---|
| **LLM** | Nhận `str`, trả về `str` | `OpenAI("text-davinci-003")` |
| **Chat Model** | Nhận `list[Message]`, trả `AIMessage` | `ChatOpenAI("gpt-4o")` |

> **Khuyến nghị**: Dùng `ChatModel` cho mọi ứng dụng mới. `LLM` legacy đang bị deprecate.

---

## Các hàm chính

### `invoke(input)` - Gọi model đồng bộ

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

messages = [
    SystemMessage(content="Bạn là trợ lý lập trình Python."),
    HumanMessage(content="Viết hàm tính giai thừa."),
]

response = llm.invoke(messages)
print(response.content)        # nội dung text
print(response.response_metadata) # metadata: token usage...
```

**Khi nào dùng**: Gọi đơn lẻ, không cần stream.

---

### `stream(input)` - Nhận kết quả từng chunk

```python
for chunk in llm.stream(messages):
    print(chunk.content, end="", flush=True)
```

**Khi nào dùng**: Hiển thị kết quả real-time trên UI (chatbot).

---

### `ainvoke(input)` - Bất đồng bộ async

```python
import asyncio

async def ask():
    response = await llm.ainvoke(messages)
    return response.content

asyncio.run(ask())
```

**Khi nào dùng**: FastAPI, async web server, tránh blocking.

---

### `batch(inputs)` - Gọi song song nhiều prompt

```python
questions = [
    [HumanMessage(content="Python là gì?")],
    [HumanMessage(content="JavaScript là gì?")],
]

responses = llm.batch(questions)
for r in responses:
    print(r.content)
```

**Khi nào dùng**: Xử lý hàng loạt, tiết kiệm thời gian.

---

## Các tham số quan trọng

| Tham số | Kiểu | Mô tả |
|---|---|---|
| `model` | `str` | Tên model: `"gpt-4o"`, `"gpt-4o-mini"` |
| `temperature` | `float 0-2` | 0 = chính xác, 1+ = sáng tạo hơn |
| `max_tokens` | `int` | Giới hạn số token output |
| `streaming` | `bool` | Bật stream mặc định |
| `timeout` | `int` | Timeout tính bằng giây |
| `max_retries` | `int` | Số lần retry khi lỗi |

---

## Message Types

```python
from langchain_core.messages import (
    SystemMessage,    # Vai trò hệ thống (hướng dẫn AI)
    HumanMessage,     # Tin nhắn người dùng
    AIMessage,        # Tin nhắn AI trả về
    FunctionMessage,  # Kết quả từ function call
    ToolMessage,      # Kết quả từ tool (Agent)
)
```

---

## Providers được hỗ trợ

| Provider | Package | Class |
|---|---|---|
| OpenAI | `langchain-openai` | `ChatOpenAI` |
| Google Gemini | `langchain-google-genai` | `ChatGoogleGenerativeAI` |
| Ollama (local) | `langchain-ollama` | `ChatOllama` |
| Anthropic Claude | `langchain-anthropic` | `ChatAnthropic` |
| Azure OpenAI | `langchain-openai` | `AzureChatOpenAI` |

### Ví dụ - Google Gemini

```python
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key="...",
)
```

### Ví dụ - Ollama (chạy local, miễn phí)

```python
from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.2")  # cần cài ollama trước
```

---

## Ví dụ thực tế: Code Review Assistant

```python
# assistants/code_reviewer.py
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

class CodeReviewAssistant:
    def __init__(self):
        self._llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    def review(self, code: str, language: str = "Python") -> str:
        messages = [
            SystemMessage(content=(
                f"Bạn là senior {language} developer. "
                "Review code sau và chỉ ra vấn đề về: "
                "logic, performance, security, best practice."
            )),
            HumanMessage(content=f"```{language.lower()}\n{code}\n```"),
        ]
        response = self._llm.invoke(messages)
        return response.content
```

---

## Lưu ý

- Luôn đọc `response_metadata["token_usage"]` để theo dõi chi phí.
- `temperature=0` khi cần output nhất quán (code gen, JSON extraction).
- Tránh hardcode API key - dùng `.env` + `python-dotenv`.
