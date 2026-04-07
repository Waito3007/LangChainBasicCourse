from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

load_dotenv()

template = [
    (
        "system", 
        "Bạn là một sernior Developer\n"
        "Bạn chuyên về {domain}\n"
        "Bạn sẽ trả lời một cách ngắn gọn\n"
        "Trả lời theo từng câu\n"
    ),
    (
        "human","{question}"
    )
]

llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash",
    temperature = 0
)

prompt = ChatPromptTemplate.from_messages(template)

parse = StrOutputParser()

chain = prompt | llm | parse

response = chain.invoke(
    {
        "domain" : "python",
        "question": input("Hay hoi ve thu ban chua biet o day: ")
    }
)

print(response)
