import os 
import asyncio
from openai import AsyncOpenAI
from dotenv import load_dotenv
from agents import (
    Agent,
    InputGuardrailTripwireTriggered, 
    OpenAIChatCompletionsModel, 
    Runner, 
    RunConfig, 
    set_tracing_disabled, 
    enable_verbose_stdout_logging, 
    input_guardrail, 
    RunContextWrapper, 
    TResponseInputItem,
    GuardrailFunctionOutput
    )
from pydantic import BaseModel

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
class OutputPy(BaseModel):
    is_python_releted: bool
    reasoning: str

input_guardrail_agent = Agent(
    name="Guardrail Agent",
    instructions="check if the user question is releted to python programming? if it is true (RETURN TRUE) and if not true (RETURN FALSE)",
    output_type=OutputPy
)

@input_guardrail
async  def input_guardrail_fn(
    ctx: RunContextWrapper,
    agent: Agent,
    input: str | list[TResponseInputItem]
) -> GuardrailFunctionOutput :
    print("Calling agent async")
    result = await Runner.run(
        input_guardrail_agent,
        input
    )
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=not result.final_output.is_python_releted
    )

main_agent = Agent(
    name="Main Agent",
    instructions="You are a python expert. you respond only python releted questions",
    input_guardrails=[input_guardrail_fn]
)
async def main():
    try:
      result = await Runner.run(
        main_agent, 
        "Hello, can you help me solve for x: 2x + 3 = 11?", 
        run_config=config
    )
      print("Guardrail didn't trip - this is unexpected")
      print(result.final_output)

    except InputGuardrailTripwireTriggered:
      print("Math homework guardrail tripped")

if __name__ == "__main__":
    asyncio.run(main())