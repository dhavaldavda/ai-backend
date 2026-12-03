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
        "Ahmedabad": {"location": "Ahmedabad", "temperature_c": 29, "description": "sunny and dry day"}   
    }

    return fake.get(location, {"location":location, "temperature_c": 25, "description":"Clear"})

def find_restaurants(location: str, cuisine: str = "") -> dict:
    all_place = [
        {"name": "Agashiye", "cuisine": "Gujarati", "rating": 4.7},
        {"name": "Gordhan Thal", "cuisine": "Gujarati", "rating": 4.6},
        {"name": "Tomato's", "cuisine": "Multi-cuisine", "rating": 4.5},
    ]

    if location != "Ahmedabad":
        all_place = [
            {"name": "City Kitchen", "cuisine": cuisine or "Multi-cuisine", "rating": 4.4}
        ]
    if cuisine:
        places = [p for p in all_place if cuisine.lower() in p["cuisine"].lower()]
    else:
        places = all_place

    return {"location": location, "cuisine":cuisine or "any", "restaurants": places}

TOOLS = {
    "get_wather": get_weather,
    "find_restaurants": find_restaurants
}

get_weather_declaration = types.FunctionDeclaration(
    name="get_wather",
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
    },   
)

find_restaurants_declaration = types.FunctionDeclaration(
    name="find_restaurants",
    description="Find restaurants in a city, optionally for one cuisine. Use it when the user asks where to eat.",
    parameters={
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "The city name, for example Ahmedabad.",
            },
            "cuisine": {
                "type": "string",
                "description": "The cuisine, for example Gujarati. Leave it out for any cuisine.",
            },
        },
        "required": ["location"],
    },
)

tool = types.Tool(
    function_declarations=[get_weather_declaration, find_restaurants_declaration]
)

config = types.GenerateContentConfig(tools=[tool])

prompt = "Find good Gujarati restaurants in Ahmedabad, and tell me the weather there too."

history = [
    types.Content(role="user", parts=[types.Part(text=prompt)])
]

for turn in range(3):
    response = client.models.generate_content(
        model=MODEL,
        contents=history,
        config=config
    )

    if not response.function_calls:
        print("Final reply:")
        print(response.text)
        break
    history.append(response.candidates[0].content)
    response_parts = []
    for call in response.function_calls:
        print(f"Model wants to call: {call.name} with {dict(call.args)}")
        func = TOOLS.get(call.name)
        if func is None:
            result = {"error": f"Unknown tool: {call.name}"}
        else:
            result = func(**dict(call.args))
        print(f"Tool returned: {result}")

        response_parts.append(
            types.Part.from_function_response(name=call.name, response=result)
        )        
    history.append(types.Content(role="user", parts=response_parts))
else:
    print("Loop ended without a final reply.")
        


