import os 
from openai import AsyncOpenAI
from dotenv import load_dotenv
from agents import Agent, OpenAIChatCompletionsModel, Runner, RunConfig, set_tracing_disabled, enable_verbose_stdout_logging

load_dotenv()
set_tracing_disabled(True)
enable_verbose_stdout_logging()

gemini_key = os.environ.get("GEMINI_API_KEY")

if not gemini_key:
    raise ValueError("GEMINI_API_KEY is not set in the environment variables.")

gemini_client = AsyncOpenAI(
    api_key=gemini_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai"
)

config = RunConfig(
    model=OpenAIChatCompletionsModel(
        model="gemini-2.0-flash",
        openai_client=gemini_client
    )
)

agent = Agent(
    name="Gemini Agent",
    instructions="You are a helpful assistant that can answer questions and provide information.",
)

# first run with sync :
result = Runner.run_sync(
    agent,
    "What do you mean by handoffs in openai agents sdk? in detils with all the parametre covered!",
    run_config=config
)
print("CALLING AGENT SYNC")
print(result.final_output)