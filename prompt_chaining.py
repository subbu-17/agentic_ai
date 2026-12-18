
import ollama

MODEL = "nemotron-3-nano:4b"


def call_llm(prompt):
    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


def notes_generator(text):

    # LLM 1: Generate structured notes
    prompt1 = f"""
    Convert the following content into structured study notes.

    Include:
    1. Important concepts
    2. Key points
    3. Definitions
    4. Examples

    Content:
    {text}
    """

    notes = call_llm(prompt1)

    print("\n===== GENERATED NOTES =====")
    print(notes)


    # LLM 2: Generate MCQs from notes
    prompt2 = f"""
    Based on the following study notes, generate
    5 multiple choice questions.

    Each question should have 4 options.
    Also provide the correct answer.

    Study Notes:
    {notes}
    """

    mcqs = call_llm(prompt2)

    print("\n===== GENERATED MCQs =====")
    print(mcqs)

    return notes, mcqs


text = input("Enter your study content: ")

notes, mcqs = notes_generator(text)
