
import ollama

MODEL = "nemotron-3-nano:4b"

def call_llm(prompt):
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    return response["message"]["content"]


def generate_answer(question):
    prompt = f"""
    Answer the following question for a technical interview.

    Question: {question}

    Give a clear and accurate explanation with an example.
    """
    return call_llm(prompt)


def evaluate_answer(question, answer):
    prompt = f"""
    You are an answer evaluator.

    Original question:
    {question}

    Generated answer:
    {answer}

    Evaluate the answer based on:
    1. Accuracy
    2. Clarity
    3. Completeness
    4. Example quality

    If the answer is good enough, respond with:
    PASS

    Otherwise, respond with:
    FAIL

    Then explain what needs improvement.

    Start your response with exactly PASS or FAIL.
    """
    return call_llm(prompt)


def optimize_answer(question, answer, feedback):
    prompt = f"""
    Improve the following answer using the evaluator's feedback.

    Question:
    {question}

    Previous answer:
    {answer}

    Evaluator feedback:
    {feedback}

    Generate a corrected and improved answer.
    """
    return call_llm(prompt)


def evaluator_optimizer(question):
    answer = generate_answer(question)

    for attempt in range(3):
        print(f"\nEvaluation attempt: {attempt + 1}")

        feedback = evaluate_answer(question, answer)
        print("\nEvaluator feedback:\n", feedback)

        if feedback.strip().upper().startswith("PASS"):
            print("\nAnswer passed evaluation!")
            break

        answer = optimize_answer(question, answer, feedback)

    return answer


question = "Explain overfitting in machine learning."

final_answer = evaluator_optimizer(question)

print("\nFINAL ANSWER:\n")
print(final_answer)

with open("improved_answer.txt", "w", encoding="utf-8") as f:
    f.write(final_answer)
