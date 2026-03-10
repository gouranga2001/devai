from ollama import chat
from ollama import ChatResponse


response: ChatResponse = chat(model='qwen2.5-coder:3b', messages=[
    {
    'role': 'user',
    'content': 'how to switch between 2 github ssh keys?',
  },
])


print(response['message']['content'])