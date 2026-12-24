# LLM API call 
# this takes plain text and returns plain text
import os
from dotenv import load_dotenv
from openai import OpenAI
from langchain_core.language_models.llms import LLM

load_dotenv()

class OpenRouterLLM(LLM):
    model: str
    @property
    def _llm_type(self) -> str:
        return "openrouter"

    def _call(self, prompt, stop=None, run_manager=None, **kwargs):
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
        )
        response = client.completions.create(
            model=self.model, prompt=prompt, stop=stop, max_tokens=500
        )
        return response.choices[0].text

llm = OpenRouterLLM(model="openrouter/free")

result = llm.invoke("Who are you are you LLM or an chat model")

print(result)