from dotenv import load_dotenv
load_dotenv()

from pydantic import BaseModel
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from typing import Annotated

class ChatState(BaseModel):
    messages : Annotated[list,add_messages]


llm = ChatGroq(model = "openai/gpt-oss-120b")


def chatBotNode(state:ChatState) -> ChatState:
    result = llm.invoke(state.messages)
    state.messages = [result]
    return state


memory = InMemorySaver()

graph = StateGraph(ChatState)
graph.add_node("chatBot",chatBotNode)

graph.add_edge(START,"chatBot")
graph.add_edge("chatBot",END)

graph = graph.compile(checkpointer=memory)




while True:
    query = input("User: ")

    if query  == "exit":
        print("Nice to meet you !")
        break

    config = {"configurable":{"thread_id":"sk005"}}
    result = graph.invoke({"messages":[{"role":"user","content":query}]},
                     config)


    answer =  result["messages"][-1].content

    print("AI :",answer)