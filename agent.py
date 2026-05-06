from typing import TypedDict
from langgraph.graph import StateGraph, START, END
import ollama


class PatientState(TypedDict):
    patient_name: str
    symptoms: str
    physician_notes: str
    cardiologist_notes: str
    surgeon_notes: str


# LLM Helper
def ask_llm(prompt):
    response = ollama.chat(
        model='qwen2.5:3b-instruct',
        messages=[
            {
                'role': 'user',
                'content': prompt
            }
        ]
    )

    return response['message']['content']


# Physician Agent
def physician_node(state: PatientState) -> dict:
    print("General Physician examining:", state["patient_name"])

    prompt = f"""
    You are a general physician.
    Analyze these symptoms:
    {state['symptoms']}

    Give short medical observations.
    """

    notes = ask_llm(prompt)

    return {"physician_notes": notes}


# Cardiologist Agent
def cardiologist_node(state: PatientState) -> dict:
    print("Cardiologist reviewing notes")

    prompt = f"""
    You are a cardiologist.

    Physician Notes:
    {state['physician_notes']}

    Provide heart-related diagnosis and recommendations.
    """

    notes = ask_llm(prompt)

    return {"cardiologist_notes": notes}


# Surgeon Agent
def surgeon_node(state: PatientState) -> dict:
    print("Surgeon reviewing case")

    prompt = f"""
    You are a cardiac surgeon.

    Physician Notes:
    {state['physician_notes']}

    Cardiologist Notes:
    {state['cardiologist_notes']}

    Suggest final treatment decision.
    """

    notes = ask_llm(prompt)

    return {"surgeon_notes": notes}


# Graph

builder = StateGraph(PatientState)

builder.add_node("physician", physician_node)
builder.add_node("cardiologist", cardiologist_node)
builder.add_node("surgeon", surgeon_node)

builder.add_edge(START, "physician")
builder.add_edge("physician", "cardiologist")
builder.add_edge("cardiologist", "surgeon")
builder.add_edge("surgeon", END)

graph = builder.compile()


initial_state: PatientState = {
    "patient_name": "Mukesh",
    "symptoms": "Chest pain, breathing difficulty, dizziness",
    "physician_notes": "",
    "cardiologist_notes": "",
    "surgeon_notes": "",
}

final_state = graph.invoke(initial_state)

print("\n FINAL DIAGNOSIS WORKFLOW \n")

print("Physician Notes:\n", final_state["physician_notes"])
print("\nCardiologist Notes:\n", final_state["cardiologist_notes"])
print("\nSurgeon Notes:\n", final_state["surgeon_notes"])