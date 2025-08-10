import os 
import asyncio
from openai import AsyncOpenAI
from dotenv import load_dotenv
from agents import Agent, OpenAIChatCompletionsModel, Runner, RunConfig, set_tracing_disabled, enable_verbose_stdout_logging, handoff

load_dotenv()
set_tracing_disabled(True)
enable_verbose_stdout_logging()

gemini_key = os.getenv("GEMINI_API_KEY")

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

# handoffs num1:
islamic_agent = Agent(
    name="Islamic Agent",
    handoff_description="Please provide detailed information about Islamic practices and beliefs.",
    instructions="You are a helpful assistant that can answer questions about Islamic teachings and practices.",
)
# handoffs num2:
cristianity_agent = Agent(
    name="Christianity Agent",
    handoff_description="Please provide detailed information about Christian practices and beliefs.",
    instructions="You are a helpful assistant that can answer questions about Christian teachings and practices.",
)

main_agent = Agent(
    name="Main Religious Guider",
    instructions="You are a helpful Religious Guider that can answer questions and provide information.",
    handoffs=[islamic_agent, cristianity_agent],
)

# run with Async:
async def main():
    print("Calling agent async")
    result = await Runner.run(
        starting_agent=main_agent,
        input="how to cristian do there funreal",
        run_config=config
    )
    print(result.final_output)

if __name__ == "__main__":
    asyncio.run(main())

