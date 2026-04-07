# 06 - Agents & Tools

## Khái niệm

**Agent** là AI có khả năng tự quyết định: gọi tool nào, thứ tự nào, dừng khi nào.  
Khác với Chain (luồng cố định), Agent có vòng lặp suy nghĩ - hành động - quan sát.

**Vòng lặp ReAct (Reason + Act):**

```
Câu hỏi -> [Suy nghĩ] -> [Chọn Tool] -> [Gọi Tool] -> [Quan sát kết quả] -> lặp lại -> [Trả lời cuối]
```

---

## Tool là gì?

Tool là hàm Python mà Agent có thể gọi. Agent đọc `name` và `description` để quyết định khi nào dùng tool nào.

### Tạo Tool bằng decorator `@tool`

```python
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """Lấy thời tiết hiện tại của một thành phố."""
    # Gọi API thực tế ở đây
    return f"Thời tiết tại {city}: 28°C, nắng."

@tool
def calculate(expression: str) -> float:
    """Tính toán biểu thức toán học. Ví dụ: '2 + 3 * 4'"""
    return eval(expression)  # Lưu ý: production cần dùng safer eval

print(get_weather.name)        # "get_weather"
print(get_weather.description) # docstring của hàm
print(get_weather.args)        # {"city": {"type": "string"}}
```

---

### Tạo Tool bằng `StructuredTool` (có schema rõ ràng)

```python
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field


class SearchInput(BaseModel):
    query: str = Field(description="Từ khóa tìm kiếm")
    max_results: int = Field(default=5, description="Số kết quả tối đa")


def search_database(query: str, max_results: int = 5) -> list[str]:
    # Logic tìm kiếm thực tế
    return [f"Kết quả {i}: {query}" for i in range(max_results)]


search_tool = StructuredTool.from_function(
    func=search_database,
    name="search_database",
    description="Tìm kiếm thông tin trong cơ sở dữ liệu nội bộ.",
    args_schema=SearchInput,
)
```

**Khi nào dùng**: Tool có nhiều tham số cần validation rõ ràng.

---

## Tạo Agent với `create_react_agent`

```python
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# 1. Khởi tạo tools
@tool
def get_stock_price(ticker: str) -> str:
    """Lấy giá cổ phiếu hiện tại theo mã ticker."""
    prices = {"AAPL": 175.50, "GOOGL": 140.20, "MSFT": 380.00}
    price = prices.get(ticker.upper(), "Không tìm thấy")
    return f"{ticker}: {price} USD"

@tool
def calculate(expression: str) -> str:
    """Tính toán biểu thức số học."""
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Lỗi: {e}"

tools = [get_stock_price, calculate]

# 2. Khởi tạo LLM hỗ trợ tool calling
llm = ChatOpenAI(model="gpt-4o-mini")

# 3. Tạo agent
agent = create_react_agent(llm, tools)

# 4. Chạy
response = agent.invoke({
    "messages": [("human", "Apple đắt hơn Microsoft bao nhiêu?")]
})

print(response["messages"][-1].content)
```

**Yêu cầu**: `pip install langgraph`

---

## `AgentExecutor` (API cũ, vẫn còn hoạt động)

```python
from langchain.agents import AgentExecutor, create_react_agent
from langchain import hub

# Pull prompt mẫu từ LangChain Hub
prompt = hub.pull("hwchase17/react")

agent = create_react_agent(llm, tools, prompt)

executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,     # In ra quá trình suy nghĩ
    max_iterations=5, # Giới hạn vòng lặp tránh vô hạn
    handle_parsing_errors=True,
)

result = executor.invoke({"input": "Tính tổng giá Apple và Microsoft?"})
print(result["output"])
```

---

## Built-in Tools (Community)

```bash
pip install langchain-community
```

| Tool | Import | Mục đích |
|---|---|---|
| `TavilySearchResults` | `langchain_community.tools` | Tìm kiếm web real-time |
| `WikipediaQueryRun` | `langchain_community.tools` | Tra cứu Wikipedia |
| `PythonREPLTool` | `langchain_experimental.tools` | Chạy code Python |
| `DuckDuckGoSearchRun` | `langchain_community.tools` | Tìm kiếm miễn phí |
| `ReadFileTool` | `langchain_community.tools` | Đọc file hệ thống |

```python
from langchain_community.tools import DuckDuckGoSearchRun

search_tool = DuckDuckGoSearchRun()
result = search_tool.invoke("LangChain 0.3 release notes")
```

---

## Ví dụ thực tế: Research Agent

```python
# agents/research_agent.py
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent


@tool
def format_report(content: str, title: str) -> str:
    """Định dạng nội dung thành báo cáo có cấu trúc."""
    return f"# {title}\n\n{content}"


class ResearchAgent:
    def __init__(self):
        self._tools = [
            DuckDuckGoSearchRun(),
            WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper()),
            format_report,
        ]
        self._agent = create_react_agent(
            ChatOpenAI(model="gpt-4o-mini"),
            self._tools,
        )

    def research(self, topic: str) -> str:
        response = self._agent.invoke({
            "messages": [
                ("human", f"Nghiên cứu về '{topic}' và tạo báo cáo tóm tắt.")
            ]
        })
        return response["messages"][-1].content
```

---

## Lưu ý quan trọng

| Vấn đề | Giải pháp |
|---|---|
| Agent chạy vô hạn | Đặt `max_iterations` |
| Tool bị gọi sai | Viết `description` rõ ràng, cụ thể |
| Kết quả không ổn định | Dùng `temperature=0` |
| Tool lỗi crash agent | Xử lý exception bên trong tool |
| Chi phí token cao | Giới hạn số tool, dùng model nhỏ hơn |
