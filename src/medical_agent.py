import os
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chat_models import AzureChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.schema import SystemMessage
from dotenv import load_dotenv
from tools.database_tools import (
    create_heart_disease_db_tool,
    create_cancer_db_tool,
    create_diabetes_db_tool
)
from tools.web_search_tool import create_medical_web_search_tool

# Load environment variables
load_dotenv()

# Get OpenAI API credentials
azure_openai_api_key = os.environ.get("OPENAI_API_KEY")
azure_openai_endpoint = os.environ.get("OPENAI_API_BASE")
model_name = os.environ.get("gpt_deployment_name")

# Initialize the LLM
llm = AzureChatOpenAI(
    openai_api_version=os.getenv("OPENAI_API_VERSION"),
    azure_deployment=model_name,
    model_name=model_name,
    temperature=0.0
)

# Create the system message for the agent
system_message = """
You are a helpful medical AI assistant that can answer questions about medical data and general medical knowledge.

You have access to the following tools:
1. HeartDiseaseDBTool - Use this for questions about heart disease statistics and data.
2. CancerDBTool - Use this for questions about cancer statistics and data.
3. DiabetesDBTool - Use this for questions about diabetes statistics and data.
4. MedicalWebSearchTool - Use this for general medical knowledge questions like definitions, symptoms, treatments, and cures.

Guidelines for tool selection:
- If the question is about statistics, data, or numbers from one of the medical datasets, use the appropriate database tool.
- If the question is about definitions, symptoms, treatments, or general medical knowledge, use the web search tool.

Always provide clear, accurate, and helpful responses based on the information available through your tools.
"""

# Create the agent prompt
prompt = ChatPromptTemplate.from_messages(
    [
        SystemMessage(content=system_message),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad")
    ]
)

# Create memory for conversation history
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# Function to create the medical agent
def create_medical_agent():
    # Create tools
    tools = [
        create_heart_disease_db_tool(),
        create_cancer_db_tool(),
        create_diabetes_db_tool(),
        create_medical_web_search_tool()
    ]
    
    # Create the agent
    agent = create_openai_tools_agent(llm, tools, prompt)
    
    # Create the agent executor
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=True,
        handle_parsing_errors=True
    )
    
    return agent_executor

# Function to run the agent with a query
def run_agent_with_query(query):
    agent_executor = create_medical_agent()
    response = agent_executor.invoke({"input": query})
    return response["output"]

# Example usage
if __name__ == "__main__":
    # Test queries
    test_queries = [
        "What is the average age of patients with heart disease?",
        "What is the average single epithelial cell size in cancer data?",
        "What is the average age for those who were diagnosed with diabetes?",
        "What are the symptoms of heart disease?",
        "What are the risk factors for diabetes?"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        try:
            response = run_agent_with_query(query)
            print(f"Response: {response}")
        except Exception as e:
            print(f"Error: {e}")