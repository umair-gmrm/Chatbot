import os
import streamlit as st
from pydantic_ai import Agent
from pydantic_ai.models.groq import GroqModel
from pydantic_ai.providers.groq import GroqProvider
from pydantic import BaseModel , Field
import json



GROQ_API_KEY = os.environ["GROQ_API_KEY"]

model = GroqModel(
    'qwen/qwen3.8-27b', provider=GroqProvider(api_key=GROQ_API_KEY)
)


agent = Agent(model , system_prompt="")



class LongTermMemoryModel(BaseModel):
    name:str | None = Field(description="Name of the user")
    birth_year: int | None = Field(description="Birth Year of the User" )
    birth_month : int | None = Field(description="Month of the User")
    birth_day : int | None = Field(description="Birth day of the User")
    profession : str | None = Field(description="Profession of the User")


def get_current_memory():
    with open("long_term_memory.json" ,mode="r") as file:
        data = json.load(file)
    return data

    
long_term_memory_agent = Agent(
    model,
    system_prompt="Extract the Infromation from the chat message accoriding to given output structure",
    output_type=LongTermMemoryModel
)




st.title("Chatbot Application")

chat_input = st.chat_input("Hello! How can I assist you today?")



if "message_history" not in st.session_state:
    st.session_state["message_history"] = []


def update_memory(memory_output:LongTermMemoryModel):
    with open("long_term_memory.json", mode="w", encoding="utf-8") as file:
        json.dump(memory_output.model_dump(), file, indent=4)



@long_term_memory_agent.instructions
def load_current_memory():
    data = get_current_memory()
    inst = f'''
    If there is any infromation already available in current memory, use that as well.
    Current Long Term Memory:
    {data}
    '''
    print(inst)
    return inst


@agent.instructions
def add_long_term_memory():
    data = get_current_memory()
    inst = f'''
    Following is the personal infromation about the user. 
    Don't ask for this infromation from user. 
    Use only if available.

    Personal Information:
    {data}
    '''
    print(inst)
    return inst
    


if chat_input:
    st.chat_message("user").write(chat_input)
    response = agent.run_sync(chat_input , 
                            message_history=st.session_state["message_history"])

    
    memory_output = long_term_memory_agent.run_sync(chat_input)

    update_memory(memory_output.output)


    st.session_state["message_history"] += response.all_messages()

    # Here you can add your chatbot response logic
    st.chat_message("assistant").write(response.output)
    st.chat_message("assistant").write(memory_output.output)


    
