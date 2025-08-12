import os
from langchain_core.tools import Tool
from langchain_community.utilities import SerpAPIWrapper
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Function to create a web search tool using SerpAPI
def create_medical_web_search_tool():
    # Check if SerpAPI key is available
    serpapi_key = os.environ.get("SERPAPI_API_KEY")
    if not serpapi_key:
        raise ValueError("SERPAPI_API_KEY environment variable not set. Please add it to your .env file.")
    
    # Initialize SerpAPI wrapper
    search = SerpAPIWrapper(serpapi_api_key=serpapi_key)
    
    # Create a tool that uses SerpAPI for web search
    tool = Tool(
        name="MedicalWebSearchTool",
        func=search.run,
        description="Use this tool for general medical knowledge questions such as definitions, "
                    "symptoms, treatments, and cures. This tool searches the web for "
                    "up-to-date medical information. Use this tool when the question is about "
                    "general medical knowledge rather than specific statistics from the databases."
    )
    
    return tool