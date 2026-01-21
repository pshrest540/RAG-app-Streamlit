import ollama

# This asks the model a question through code instead of the terminal
response = ollama.chat(model='llama3.2', messages=[
  {
    'role': 'user',
    'content': 'Why is a 1660 Ti a good GPU for AI?',
  },
])

print(response['message']['content'])