import os 
import asyncio
from openai import AsyncOpenAI
from dotenv import load_dotenv
from agents import Agent, OpenAIChatCompletionsModel, Runner, RunConfig, set_tracing_disabled, enable_verbose_stdout_logging, function_tool

load_dotenv()
set_tracing_disabled(True)
enable_verbose_stdout_logging()

gemini_key = os.environ.get("GEMINI_API_KEY")

if not gemini_key:
    raise ValueError("GEMINI_API_KEY is not set in the environment variables.")

gemini_client = AsyncOpenAI(
    api_key=gemini_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

config = RunConfig(
    model=OpenAIChatCompletionsModel(
        model="gemini-2.0-flash",
        openai_client=gemini_client
    )
)
@function_tool
def multiple_tool(a: int, b: int):
    return a * b
@function_tool
def addition_tool(a:int, b:int):
    return a + b
agent = Agent(
    name="Math Solver",
    instructions="You answer solve math releted question. Nothing else!",
    tools=[multiple_tool,addition_tool],
)

# run with Async:
prompt_user = "What is 234566 * 234 and then add the number 5000 in it!"
async def running_with_async():
    print("Calling agent async")
    result = await Runner.run(
        agent,
        prompt_user,
        run_config=config
    )
    print(result.final_output)

asyncio.run(running_with_async())