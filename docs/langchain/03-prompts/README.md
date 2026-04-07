# 03 - Prompt Templates

## Khái niệm

`PromptTemplate` là template có placeholder, giúp tái sử dụng prompt và tách biệt logic với nội dung.

**Vấn đề khi không dùng template:**
```python
# Xấu: hardcode, không tái sử dụng
prompt = f"Dịch câu sau sang {lang}: {text}"
```

**Dùng PromptTemplate:**
```python
# Tốt: reusable, testable, composable
template = PromptTemplate.from_template("Dịch câu sau sang {lang}: {text}")
prompt = template.invoke({"lang": "Anh", "text": "Xin chào"})
```

---

## Các loại Template

### `PromptTemplate` - Template cơ bản (text)

```python
from langchain_core.prompts import PromptTemplate

# Cách 1: from_template
template = PromptTemplate.from_template(
    "Bạn là chuyên gia {role}. Hãy trả lời câu hỏi: {question}"
)

# Cách 2: khai báo rõ ràng
template = PromptTemplate(
    input_variables=["role", "question"],
    template="Bạn là chuyên gia {role}. Hãy trả lời câu hỏi: {question}",
)

prompt_value = template.invoke({"role": "Python", "question": "List là gì?"})
print(prompt_value.to_string())
```

---

### `ChatPromptTemplate` - Template cho Chat Model

```python
from langchain_core.prompts import ChatPromptTemplate

template = ChatPromptTemplate.from_messages([
    ("system", "Bạn là trợ lý {role}. Luôn trả lời bằng {language}."),
    ("human", "{question}"),
])

messages = template.invoke({
    "role": "pháp lý",
    "language": "tiếng Việt",
    "question": "Hợp đồng lao động cần có những điều khoản gì?",
})
# messages là list[BaseMessage] - truyền trực tiếp vào llm.invoke()
```

---

### `MessagesPlaceholder` - Chèn danh sách message động

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

template = ChatPromptTemplate.from_messages([
    ("system", "Bạn là trợ lý hữu ích."),
    MessagesPlaceholder(variable_name="history"),  # chèn lịch sử chat
    ("human", "{input}"),
])
```

**Khi nào dùng**: Tích hợp Memory vào prompt.

---

## `partial()` - Pre-fill một số biến

```python
base_template = PromptTemplate.from_template(
    "Dịch sang {target_lang}: {text}"
)

# Tạo template cho từng ngôn ngữ cụ thể
translate_to_english = base_template.partial(target_lang="English")
translate_to_japanese = base_template.partial(target_lang="Japanese")

p1 = translate_to_english.invoke({"text": "Xin chào"})
p2 = translate_to_japanese.invoke({"text": "Xin chào"})
```

**Khi nào dùng**: Khi một số tham số cố định, một số tham số thay đổi theo request.

---

## `PipelinePromptTemplate` - Lồng template vào nhau

```python
from langchain_core.prompts import PipelinePromptTemplate, PromptTemplate

intro = PromptTemplate.from_template("Bạn là {persona}.")
task  = PromptTemplate.from_template("{intro}\n\nNhiệm vụ: {task}")

pipeline = PipelinePromptTemplate(
    final_prompt=task,
    pipeline_prompts=[("intro", intro)],
)

result = pipeline.invoke({"persona": "chuyên gia bảo mật", "task": "Review code này"})
```

---

## Ký hiệu trong template

| Ký hiệu | Ý nghĩa |
|---|---|
| `{variable}` | Placeholder bình thường |
| `{{literal_brace}}` | Escape dấu ngoặc nhọn thật |

```python
# Escape dấu ngoặc nhọn khi bạn cần viết JSON trong template
template = PromptTemplate.from_template(
    "Trả về JSON: {{\"name\": \"{name}\", \"age\": {age}}}"
)
```

---

## Ví dụ thực tế: Multi-step Prompt

```python
# prompts/summarize_prompt.py
from langchain_core.prompts import ChatPromptTemplate

SUMMARIZE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Bạn là chuyên gia tóm tắt tài liệu. "
        "Tóm tắt ngắn gọn trong {max_words} từ, "
        "giữ lại các điểm quan trọng nhất.",
    ),
    ("human", "Tài liệu cần tóm tắt:\n\n{document}"),
])

BULLET_POINT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Chuyển nội dung sau thành danh sách bullet point rõ ràng."),
    ("human", "{content}"),
])
```

---

## So sánh các loại template

| Template | Input | Output | Dùng khi |
|---|---|---|---|
| `PromptTemplate` | dict | `StringPromptValue` | LLM text-based |
| `ChatPromptTemplate` | dict | `ChatPromptValue` (list msg) | Chat model |
| `MessagesPlaceholder` | list messages | chèn vào chat | Có memory/history |
| `PipelinePromptTemplate` | dict | Prompt lồng nhau | Modular prompt phức tạp |
