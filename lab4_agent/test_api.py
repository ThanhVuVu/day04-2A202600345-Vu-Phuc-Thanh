import os
import sys
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Load env
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

# Lấy từ .env
api_key = os.getenv("NVIDIA_API_KEY")
base_url = os.getenv("NVIDIA_BASE_URL")

if api_key and not os.getenv("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = api_key
if base_url and not os.getenv("OPENAI_BASE_URL"):
    os.environ["OPENAI_BASE_URL"] = base_url

# Init LLM (OpenAI-compatible)
llm = ChatOpenAI(
    model="openai/gpt-oss-20b",
    temperature=0.9,
    api_key=api_key,
    base_url=base_url,
)

# Run
response = llm.invoke("Xin chào?")
print(response.content)