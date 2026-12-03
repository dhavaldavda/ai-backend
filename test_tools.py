import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

if not os.environ.get("GEMINI_API_KEY"):
    raise RuntimeError("Set GEMINI_API_KEY in .env before running this")

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

MODEL = "gemini-3.5-flash-lite"

def get_weather(location: str) -> dict:
    fake = {
        "Ahmedabad": {"location": "Ahmedabad", "temperature_c": 29, "description": "Sunny and dry"},
    }
    return fake.get(location, {"location": location, "temperature_c": 25, "description": "Clear"})

get_weather_declaration = types.FunctionDeclaration (
    name="get_waeather",
    description="Get the current weather for a city. Use it when the user asks about the weather.",
    parameters={
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "The city name, for example Ahmedabad.",
            }
        },
        "required": ["location"],
    }
)

tool = types.Tool(function_declarations=[get_weather_declaration])
config = types.GenerateContentConfig(tools=[tool])

prompt = "What is the weather in Ahmedabad right now?"

response1 = client.models.generate_content(
    model=MODEL,
    contents=prompt,
    config=config
)

if not response1.function_calls:
    print("No tool call. Model replied directly:")
    print(response1.text)
else:
    call = response1.function_calls[0]
    print(f"Model wants to call: {call.name} with {dict(call.args)}")
    result = get_weather(**dict(call.args))
    print(f"Tool returned: {result}")

    history = [
    types.Content(role="user", parts=[types.Part(text=prompt)]),
    response1.candidates[0].content,
    types.Content(
        role="user",
        parts=[
            types.Part.from_function_response(name=call.name, response=result)
        ],
    ),
]

    response2 = client.models.generate_content(
        model=MODEL,
        contents=history,
        config=config
    )

    print("Final reply:")
    print(response2.text)
