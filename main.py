from typing import TypedDict, Annotated

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage, BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from chain import generation_chain, reflection_chain

class MessageGraph(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

REFELCT = "reflect"
GENERATE = "generate"

def generation_node(state: MessageGraph):
    return {"messages": [generation_chain.invoke({"messages": state["messages"]})]}

def reflection_node(state: MessageGraph):
    res = reflection_chain.invoke({"messages": state["messages"]})
    return {"messages": [HumanMessage(content=res.content)]}

def should_continue(state: MessageGraph):
    if len(state["messages"]) > 6:
        return END
    return REFELCT


builder = StateGraph(state_schema=MessageGraph)

builder.add_node(GENERATE, generation_node)
builder.add_node(REFELCT, reflection_node)

builder.set_entry_point(GENERATE)

builder.add_conditional_edges(GENERATE, should_continue, path_map={END:END, REFELCT:REFELCT})
builder.add_edge(REFELCT, GENERATE)

graph=builder.compile()
graph.get_graph().draw_mermaid_png(output_file_path="reflection_agent.png")


if __name__ == "__main__":
    print("Hello from [REFLECTION AGENT]")
    input = HumanMessage(
        content="""Make this tweet better:"
        @LangChainAI
        - Newly tool calling feature is seriously underrated.
        
        After a long wait, it's here- making the implementation of agents across different model's with function calling - super easy.
        
        Make a vedio covering their latest blog post"""
    )

    response = graph.invoke(input=input)
    
