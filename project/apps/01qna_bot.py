from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
import streamlit as st

llm = ChatGoogleGenerativeAI(model = "gemini-3.5-flash-lite")

st.title("AskBuddy - AI QnA Bot")
st.markdown("My QnA Bot with LangChian and Google Gemini !")


if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    role = message["role"]
    content = message["content"]
    st.chat_message(role).markdown(content)

query = st.chat_input("Ask anything ?")

if query:
    st.session_state.messages.append({"role":"user","content":query})
    st.chat_message("user").markdown(query)
    result = llm.invoke(query)

    st.chat_message("ai").markdown(result.text)
    st.session_state.messages.append({"role":"ai","content":result.text})




# while True:
#     query = input("User :")

#     if query.lower() in ["exit","quit"]:
#         print("Goofbye !")
#         break


#     result = llm.invoke(query)

#     print(f"AI: {result.text}")


