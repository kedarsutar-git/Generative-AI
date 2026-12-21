from dotenv import load_dotenv
load_dotenv()
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_community.utilities import GoogleSerperAPIWrapper
from langgraph.checkpoint.memory import MemorySaver

llm = ChatGroq(model = "openai/gpt-oss-120b")
search = GoogleSerperAPIWrapper()
memory = MemorySaver()

agent = create_agent(
    model = llm,
    tools = [search.run],
    system_prompt = "You are a agent and can search for any problem on google",
    checkpointer = memory
)

while True:
    query = input("User:")

    if query.lower() == "exit":
        print("Nice to meet You !")
        break

    result = agent.invoke(
        {"messages": [{"role": "user", "content": query}]},
        config={"configurable": {"thread_id": "k2005"}},
    )

    print(f"AI :{result["messages"][-1].content}\n")   

