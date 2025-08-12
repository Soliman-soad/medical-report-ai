import os
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain.chat_models import AzureChatOpenAI
from langchain_core.tools import Tool
from pyprojroot import here
from dotenv import load_dotenv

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

# Define database paths
DB_DIR = str(here("data"))
HEART_DB_PATH = os.path.join(DB_DIR, "heart_disease.db")
CANCER_DB_PATH = os.path.join(DB_DIR, "cancer.db")
DIABETES_DB_PATH = os.path.join(DB_DIR, "diabetes.db")

# Function to create a database tool
def create_db_tool(db_path, tool_name, description):
    # Check if database exists
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database not found at {db_path}. Please run prepare_medical_dbs.py first.")
    
    # Create SQLite database connection
    engine_uri = f"sqlite:///{db_path}"
    db = SQLDatabase.from_uri(engine_uri)
    
    # Create SQL agent
    agent_executor = create_sql_agent(
        llm=llm,
        db=db,
        agent_type="openai-tools",
        verbose=True
    )
    
    # Create a tool that uses the SQL agent
    tool = Tool(
        name=tool_name,
        func=lambda query: agent_executor.invoke({"input": query})["output"],
        description=description
    )
    
    return tool

# Create database tools
def create_heart_disease_db_tool():
    return create_db_tool(
        HEART_DB_PATH,
        "HeartDiseaseDBTool",
        "Use this tool for questions about heart disease statistics and data. "
        "This tool can query the heart disease database to answer questions about "
        "heart disease patients, risk factors, and statistics."
    )

def create_cancer_db_tool():
    return create_db_tool(
        CANCER_DB_PATH,
        "CancerDBTool",
        "Use this tool for questions about cancer statistics and data. "
        "This tool can query the cancer database to answer questions about "
        "cancer patients, risk factors, and statistics."
    )

def create_diabetes_db_tool():
    return create_db_tool(
        DIABETES_DB_PATH,
        "DiabetesDBTool",
        "Use this tool for questions about diabetes statistics and data. "
        "This tool can query the diabetes database to answer questions about "
        "diabetes patients, risk factors, and statistics."
    )