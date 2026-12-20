from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage


MAX_TURNS = 20 

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


st.title("AskBuddy - AI QnA Bot")
st.markdown("My QnA Bot with LangChain and Google Gemini!")

if st.sidebar.button("Clear chat"):
    st.session_state.messages = []
    st.rerun()


if "messages" not in st.session_state:
    st.session_state.messages = []


def to_lc_messages(msgs):

    return [
        HumanMessage(content=m["content"]) if m["role"] == "user"
        else AIMessage(content=m["content"])
        for m in msgs
    ]



for message in st.session_state.messages:
    st.chat_message(message["role"]).markdown(message["content"])


query = st.chat_input("Ask anything?")

if query:

    st.session_state.messages.append({"role": "user", "content": query})
    st.chat_message("user").markdown(query)

    recent = st.session_state.messages[-MAX_TURNS:]

    with st.chat_message("ai"):
        with st.spinner("Thinking..."):
            result = llm.invoke(to_lc_messages(recent))
        st.markdown(result.text)

    # Save the AI reply
    st.session_state.messages.append({"role": "ai", "content": result.text})