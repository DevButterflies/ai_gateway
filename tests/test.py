import openai

client = openai.OpenAI(api_key="sk-gateway-dev", base_url="http://127.0.0.1:4000")

response = client.chat.completions.create(
  model="openrouter/deepseek/deepseek-v4-pro",
  messages=[{"role": "user", "content": "Write a short poem"}]
)
print(response.choices[0].message.content)