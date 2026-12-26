import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from typing import Optional
from pydantic import BaseModel, Field

load_dotenv()
llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

class review(BaseModel):
    key_themes : list[str] = Field(description='make a lsit of all key themes in the review')
    summary : str = Field(description='write the summary of the review in 2 lines')
    sentiment:Optional[list[str]] = Field(description='return sentiment either positive or negative')
    pros:Optional[list[str]]= Field(description='list pros about the product in the review')
    cons:Optional[list[str]]= Field(description='list cons about the product in the review')
    name:Optional[str]= Field(description='return the name of the reviewer')
json_schema = {
  "title": "Review",
  "type": "object",
  "properties": {
    "key_themes": {
      "type": "array",
      "items": {
        "type": "string"
      },
      "description": "Write down all the key themes discussed in the review in a list"
    },
    "summary": {
      "type": "string",
      "description": "A brief summary of the review"
    },
    "sentiment": {
      "type": "string",
      "enum": ["pos", "neg"],
      "description": "Return sentiment of the review either negative, positive or neutral"
    },
    "pros": {
      "type": ["array", "null"],
      "items": {
        "type": "string"
      },
      "description": "Write down all the pros inside a list"
    },
    "cons": {
      "type": ["array", "null"],
      "items": {
             "type": "string"
           },
           "description": "Write down all the cons inside a list"
    },
    "reviewer_name": {
      "type": ["string", "null"],
      "description": "Write name of the reviewer if mentioned"
    }
},
    "required":['key_themes','summary']
}

structued_model = llm.with_structured_output(json_schema)

result = structued_model.invoke("""I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it’s an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes everything lightning fast—whether I’m gaming, multitasking, or editing photos. The 5000mAh battery easily lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.

The S-Pen integration is a great touch for note-taking and quick sketches, though I don't use it often. What really blew me away is the 200MP camera—the night mode is stunning, capturing crisp, vibrant images even in low light. Zooming up to 100x actually works well for distant objects, but anything beyond 30x loses quality.

However, the weight and size make it a bit uncomfortable for one-handed use. Also, Samsung’s One UI still comes with bloatware—why do I need five different Samsung apps for things Google already provides? The $1,300 price tag is also a hard pill to swallow.

Pros:
Insanely powerful processor (great for gaming and productivity)
Stunning 200MP camera with incredible zoom capabilities
Long battery life with fast charging
S-Pen support is unique and useful

Cons:
Bulky and heavy—not great for one-handed use
Bloatware still exists in One UI
Expensive compared to competitors

review by marques
""")

print(result)


# we've got the output in the structured format and we can extract the data from it
# print(result['sentiment'])

# print(result['summary'])