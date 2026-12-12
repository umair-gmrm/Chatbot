import os

import streamlit as st
from pydantic_ai import Agent
from pydantic_ai.models.groq import GroqModel
from pydantic_ai.providers.groq import GroqProvider


GROQ_API_KEY = os.environ["GROQ_API_KEY"]

model = GroqModel(
    'qwen/qwen3.8-27b', provider=GroqProvider(api_key=GROQ_API_KEY)
)
agent = Agent(model)


st.title("Chatbot Application")

chat_input = st.chat_input("Previouse Messages: user : {} , agent: {} , current message : Hello! How can I assist you today?")

if chat_input:
    st.chat_message("user").write(chat_input)
    response = agent.run_sync(chat_input)
    # Here you can add your chatbot response logic
    st.chat_message("assistant").write(response.output)


    
