import os

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError(
        "OPENAI_API_KEY is not set. Add it to a .env file at the project root "
        "or export it in your shell before running this script."
    )

model = ChatOpenAI(model='gpt-4o-mini', temperature=1.0, max_completion_tokens=100)

result = model.invoke("Write exactly 5 lines of poetry about cricket.")

print(result.content)
