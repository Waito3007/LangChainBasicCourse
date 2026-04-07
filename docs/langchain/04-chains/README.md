# 04 - Chains (LCEL)

## Khái niệm

**Chain** là pipeline kết nối nhiều component lại theo thứ tự.  
LangChain dùng **LCEL (LangChain Expression Language)** với toán tử `|` (pipe).

```
prompt | llm | output_parser
```

Mỗi bước nhận output của bước trước làm input.

---

## LCEL - Cú pháp `|`

### Chain cơ bản

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(model="gpt-4o-mini")

chain = (
    ChatPromptTemplate.from_template("Giải thích {topic} cho người mới bắt đầu.")
    | llm
    | StrOutputParser()
)

result = chain.invoke({"topic": "recursion"})
print(result)  # str
```

---

## Các hàm của Chain (LCEL Runnable)

### `invoke(input)` - Chạy đồng bộ

```python
result = chain.invoke({"topic": "closure"})
```

### `stream(input)` - Stream từng token

```python
for chunk in chain.stream({"topic": "closure"}):
    print(chunk, end="", flush=True)
```

### `ainvoke(input)` - Async

```python
result = await chain.ainvoke({"topic": "closure"})
```

### `batch(inputs)` - Chạy song song nhiều input

```python
results = chain.batch([
    {"topic": "decorator"},
    {"topic": "generator"},
    {"topic": "context manager"},
])
```

---

## `RunnablePassthrough` - Truyền input không đổi

```python
from langchain_core.runnables import RunnablePassthrough

chain = RunnablePassthrough() | llm | StrOutputParser()
# Input không bị transform, truyền thẳng vào llm
```

**Dùng khi**: Muốn giữ nguyên một field trong pipeline phức tạp.

---

## `RunnableParallel` - Chạy song song nhiều nhánh

```python
from langchain_core.runnables import RunnableParallel

parallel_chain = RunnableParallel({
    "summary":     chain_summarize,
    "translation": chain_translate,
    "keywords":    chain_keywords,
})

result = parallel_chain.invoke({"text": "Nội dung dài..."})
# result = {"summary": "...", "translation": "...", "keywords": "..."}
```

**Dùng khi**: Cần xử lý nhiều task độc lập song song từ cùng input.

---

## `RunnableLambda` - Bọc hàm Python bình thường

```python
from langchain_core.runnables import RunnableLambda

def preprocess(text: str) -> str:
    return text.strip().lower()

chain = (
    RunnableLambda(preprocess)
    | ChatPromptTemplate.from_template("Phân tích: {text}")
    | llm
    | StrOutputParser()
)
```

**Dùng khi**: Cần custom logic (preprocessing, validation...) trong pipeline.

---

## `RunnableWithFallbacks` - Fallback khi lỗi

```python
primary_llm   = ChatOpenAI(model="gpt-4o")
fallback_llm  = ChatOpenAI(model="gpt-4o-mini")

chain = (
    prompt
    | primary_llm.with_fallbacks([fallback_llm])
    | StrOutputParser()
)
```

**Dùng khi**: Cần độ tin cậy cao, failover sang model dự phòng.

---

## `chain.with_config()` - Cấu hình runtime

```python
result = chain.invoke(
    {"topic": "lambda"},
    config={"run_name": "explain-lambda", "tags": ["education"]},
)
```

---

## `SequentialChain` kiểu LCEL: output làm input tiếp theo

```python
from langchain_core.runnables import RunnablePassthrough

# Output của step1 là input của step2
multi_step_chain = (
    {
        "draft": chain_draft,
        "original_input": RunnablePassthrough(),
    }
    | chain_review
)

result = multi_step_chain.invoke({"topic": "machine learning"})
```

---

## Ví dụ thực tế: Translation + Review Pipeline

```python
# chains/translation_pipeline.py
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

llm = ChatOpenAI(model="gpt-4o-mini")
parser = StrOutputParser()

translate_chain = (
    ChatPromptTemplate.from_template("Dịch sang tiếng Anh: {text}")
    | llm
    | parser
)

review_chain = (
    ChatPromptTemplate.from_template(
        "Review bản dịch sau về ngữ pháp và tính tự nhiên:\n{translation}"
    )
    | llm
    | parser
)

pipeline = (
    RunnableParallel({
        "translation": translate_chain,
        "original": RunnablePassthrough(),
    })
    | RunnableLambda(lambda x: {"translation": x["translation"]})
    | review_chain
)
```

---

## So sánh cú pháp cũ vs LCEL

| Cũ (deprecated) | LCEL mới |
|---|---|
| `LLMChain(llm=..., prompt=...)` | `prompt \| llm \| parser` |
| `SequentialChain` | `chain1 \| chain2` |
| `TransformChain` | `RunnableLambda(fn)` |

> **Lưu ý**: Các class `LLMChain`, `SequentialChain` vẫn hoạt động nhưng đã deprecated. Dùng LCEL cho code mới.
