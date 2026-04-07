# 01 - Tổng Quan LangChain

## LangChain là gì?

LangChain là framework mã nguồn mở giúp xây dựng ứng dụng AI dựa trên LLM (Large Language Model).  
Nó cung cấp các abstraction chuẩn để kết nối LLM với dữ liệu, công cụ, và bộ nhớ.

---

## Kiến trúc tổng thể

```
Input
  └── PromptTemplate       # Định dạng câu hỏi
        └── LLM / ChatModel  # Gọi mô hình AI
              └── OutputParser  # Phân tích kết quả
                    └── Memory / Tools / Retriever  # Mở rộng
```

---

## Các thành phần cốt lõi

| Thành phần | Vai trò |
|---|---|
| **LLMs / Chat Models** | Giao tiếp với model AI (OpenAI, Gemini...) |
| **Prompt Templates** | Xây dựng câu lệnh chuẩn, tái sử dụng được |
| **Chains** | Ghép nối các bước xử lý thành pipeline |
| **Memory** | Lưu lịch sử, trạng thái hội thoại |
| **Agents** | AI tự quyết định gọi tool nào, thứ tự nào |
| **Tools** | Công cụ ngoài: tìm kiếm web, DB, calculator... |
| **Retriever / VectorStore** | Tìm kiếm vector, triển khai RAG |
| **Output Parsers** | Chuyển text thành struct Python (JSON, Pydantic...) |

---

## Khi nào nên dùng LangChain?

| Tình huống | Nên dùng? |
|---|---|
| Chatbot đơn giản, 1 lượt | Không cần, dùng API trực tiếp |
| Hệ thống RAG (hỏi-đáp tài liệu) | **Có** |
| Agent tự động gọi tool | **Có** |
| Pipeline multi-step phức tạp | **Có** |
| Cần memory, lưu lịch sử chat | **Có** |

---

## Cài đặt

```bash
# Core
pip install langchain

# Provider: chọn 1 trong các gói sau
pip install langchain-openai       # OpenAI / ChatGPT
pip install langchain-google-genai # Google Gemini
pip install langchain-community    # Nhiều provider khác

# Vector store
pip install faiss-cpu              # FAISS local
pip install chromadb               # ChromaDB

# Tiện ích
pip install python-dotenv
```

---

## Cấu hình cơ bản

```python
# config.py
import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
```

```env
# .env
OPENAI_API_KEY=sk-proj-...
```

---

## Luồng chạy đơn giản nhất

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

llm = ChatOpenAI(model="gpt-4o-mini")

response = llm.invoke([HumanMessage(content="Xin chào!")])
print(response.content)
```

---

## Giải pháp thay thế

| Framework | Khác biệt |
|---|---|
| **LlamaIndex** | Tập trung vào RAG, ít chain hơn |
| **Haystack** | Pipeline-centric, phù hợp production NLP |
| **Semantic Kernel** | Microsoft, tích hợp .NET tốt |
| **Raw API calls** | Đơn giản nhất, không có abstraction |

**Chọn LangChain khi**: Cần cả RAG + Agent + Memory trong 1 hệ thống Python.
