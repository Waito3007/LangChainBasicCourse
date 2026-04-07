# 08 - Output Parsers

## Khái niệm

LLM trả về text thuần. **Output Parser** chuyển text đó thành kiểu dữ liệu Python có cấu trúc (dict, Pydantic model, list...).

**Vấn đề:** LLM có thể trả về JSON không hợp lệ, format sai.  
**Giải pháp:** Output Parser tự động xử lý và parse, đồng thời inject hướng dẫn format vào prompt.

---

## `StrOutputParser` - Output đơn giản nhất (string)

```python
from langchain_core.output_parsers import StrOutputParser

chain = prompt | llm | StrOutputParser()
result = chain.invoke({...})
# result: str (thay vì AIMessage)
```

**Khi nào dùng**: Hầu hết trường hợp không cần cấu trúc đặc biệt.

---

## `JsonOutputParser` - Parse JSON

```python
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate

parser = JsonOutputParser()

prompt = PromptTemplate(
    template="Trả về thông tin nhân vật {name} dưới dạng JSON.\n{format_instructions}",
    input_variables=["name"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = prompt | llm | parser

result = chain.invoke({"name": "Hermione Granger"})
# result: dict
print(result["name"], result["age"])
```

**`get_format_instructions()`** inject hướng dẫn vào prompt để LLM biết phải trả về JSON.

---

## `PydanticOutputParser` - Parse vào Pydantic Model

```python
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field


class PersonInfo(BaseModel):
    name: str = Field(description="Tên đầy đủ")
    age: int = Field(description="Tuổi")
    skills: list[str] = Field(description="Danh sách kỹ năng")
    is_active: bool = Field(description="Còn hoạt động không")


parser = PydanticOutputParser(pydantic_object=PersonInfo)

prompt = PromptTemplate(
    template=(
        "Trích xuất thông tin từ đoạn văn sau:\n{text}\n\n"
        "{format_instructions}"
    ),
    input_variables=["text"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = prompt | llm | parser

result = chain.invoke({
    "text": "Nguyễn Văn An, 28 tuổi, giỏi Python và Docker, đang làm việc."
})

print(type(result))       # <class 'PersonInfo'>
print(result.name)        # "Nguyễn Văn An"
print(result.skills)      # ["Python", "Docker"]
```

**Khi nào dùng**: Cần validated output, type hints rõ ràng, IDE autocomplete.

---

## `StructuredOutputParser` - Dùng ResponseSchema

```python
from langchain.output_parsers import StructuredOutputParser, ResponseSchema

schemas = [
    ResponseSchema(name="answer",     description="Câu trả lời chính xác"),
    ResponseSchema(name="confidence", description="Độ tin cậy 0-100"),
    ResponseSchema(name="source",     description="Nguồn tham khảo"),
]

parser = StructuredOutputParser.from_response_schemas(schemas)

prompt = PromptTemplate(
    template="Trả lời câu hỏi: {question}\n{format_instructions}",
    input_variables=["question"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = prompt | llm | parser

result = chain.invoke({"question": "Python ra đời năm nào?"})
# result: {"answer": "1991", "confidence": "95", "source": "Wikipedia"}
```

---

## `CommaSeparatedListOutputParser` - Parse danh sách

```python
from langchain.output_parsers import CommaSeparatedListOutputParser

parser = CommaSeparatedListOutputParser()

prompt = PromptTemplate(
    template="Liệt kê 5 {category} phổ biến nhất.\n{format_instructions}",
    input_variables=["category"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = prompt | llm | parser

result = chain.invoke({"category": "ngôn ngữ lập trình"})
# result: ["Python", "JavaScript", "Java", "C++", "Go"]
```

---

## `OutputFixingParser` - Tự động sửa lỗi parse

```python
from langchain.output_parsers import OutputFixingParser

base_parser = PydanticOutputParser(pydantic_object=PersonInfo)

# Nếu parse thất bại, gọi LLM để sửa output và thử lại
fixing_parser = OutputFixingParser.from_llm(
    parser=base_parser,
    llm=llm,
)

chain = prompt | llm | fixing_parser
```

**Khi nào dùng**: Production, khi cần chịu lỗi cao. Tốn thêm 1 lần gọi LLM.

---

## `.with_structured_output()` - Cách hiện đại nhất

LangChain 0.3+ và các model mới hỗ trợ **native structured output** (không cần inject format vào prompt).

```python
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI


class ExtractedData(BaseModel):
    name: str = Field(description="Tên sản phẩm")
    price: float = Field(description="Giá tiền")
    currency: str = Field(description="Loại tiền tệ")


llm = ChatOpenAI(model="gpt-4o-mini")
structured_llm = llm.with_structured_output(ExtractedData)

result = structured_llm.invoke(
    "Apple iPhone 15 Pro có giá 1299 USD trên thị trường."
)

print(type(result))       # <class 'ExtractedData'>
print(result.name)        # "Apple iPhone 15 Pro"
print(result.price)       # 1299.0
print(result.currency)    # "USD"
```

**Tại sao tốt hơn**: Dùng Function Calling của model (OpenAI), ít lỗi hơn, không cần inject format instructions vào prompt.

---

## So sánh các Parser

| Parser | Khi nào dùng | Ưu điểm | Nhược điểm |
|---|---|---|---|
| `StrOutputParser` | Lấy text thuần | Đơn giản | Không có cấu trúc |
| `JsonOutputParser` | Cần dict | Linh hoạt | Có thể parse sai |
| `PydanticOutputParser` | Cần kiểu dữ liệu chặt chẽ | Có validation | Prompt dài hơn |
| `.with_structured_output()` | Model mới, cần cấu trúc | Ít lỗi nhất | Cần model hỗ trợ |
| `OutputFixingParser` | Production cần ổn định | Tự sửa lỗi | Tốn thêm token |

---

## Ví dụ thực tế: Information Extractor

```python
# parsers/product_extractor.py
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


class ProductInfo(BaseModel):
    name: str = Field(description="Tên sản phẩm")
    brand: str = Field(description="Thương hiệu")
    price: float | None = Field(default=None, description="Giá (None nếu không có)")
    features: list[str] = Field(default_factory=list, description="Danh sách tính năng")


class ProductExtractor:
    def __init__(self):
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self._chain = (
            ChatPromptTemplate.from_template(
                "Trích xuất thông tin sản phẩm từ đoạn văn sau:\n\n{text}"
            )
            | llm.with_structured_output(ProductInfo)
        )

    def extract(self, text: str) -> ProductInfo:
        return self._chain.invoke({"text": text})
```
