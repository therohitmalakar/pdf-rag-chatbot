import os
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()

api_key = os.getenv("ANTHROPIC_API_KEY")


client = Anthropic(api_key=api_key)\
    
    

def generate_answer(prompt: str) -> str:
  message = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    messages=[
        {
            "role":"user",
            "content":prompt
        }
    ]
  )
  
  answer = message.content[0].text
  
  return answer


if __name__ == "__main__":
    response = generate_answer(
        "Explain what a REST API is in simple words."
    )
    
    print(response)