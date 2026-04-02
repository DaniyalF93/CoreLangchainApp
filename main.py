# Integrate code with OpenAI API
import os
from dotenv import load_dotenv
import streamlit as st
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains.llm import LLMChain
from langchain.memory import ConversationBufferMemory


# Load .env file from project root
load_dotenv()
# Load your API key from environment
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not found")
os.environ["OPENAI_API_KEY"] = api_key


# Streamlit UI
st.title("LangChain Core App w/ OpenAI API")
input_text = st.text_input("Search the topic you want")

# Memory
person_memory = ConversationBufferMemory(
    input_key='name', memory_key='chat_history')
summary_memory = ConversationBufferMemory(
    input_key='details', memory_key='chat_history')

# Initialize Chat model
llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.8)

# Prompt Templates
prompt1 = PromptTemplate.from_template("Tell me about celebrity {name}")
prompt2 = PromptTemplate.from_template(
    "Summarize this in less than 100 words:  {details}")

chain = LLMChain(llm=llm, prompt=prompt1, verbose=True,
                 output_key='details', memory=person_memory)
chain2 = LLMChain(llm=llm, prompt=prompt2, verbose=True,
                  output_key='summed', memory=summary_memory)

parent_chain = chain | chain2


# Generate response
if input_text:
    response = parent_chain.invoke({"name": input_text})
    st.write(response)

    with st.expander('Person Name'):
        st.info(person_memory.buffer)

    with st.expander('Summary'):
        st.info(summary_memory.buffer)
