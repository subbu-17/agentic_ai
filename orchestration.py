
import ollama
import asyncio

MODEL = "nemotron-3-nano:4b"

client = ollama.AsyncClient()


async def call_llm(prompt):

    response = await client.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


# STEP 1: Generate topics
async def topic_planner(goal):

    prompt = f"""
    You are an interview preparation planner.

    User goal:
    {goal}

    Identify 5 important topics that should be
    covered for this interview.

    Return only the topic names as a numbered list.
    """

    return await call_llm(prompt)


# STEP 2: Worker 1 - Theory questions
async def theory_worker(topics):

    prompt = f"""
    Generate 5 important theory interview questions
    with short answers based on these topics:

    {topics}
    """

    return await call_llm(prompt)


# STEP 3: Worker 2 - Coding questions
async def coding_worker(topics):

    prompt = f"""
    Generate 5 coding interview questions
    based on these topics:

    {topics}

    Include a brief explanation of each question.
    """

    return await call_llm(prompt)


# STEP 4: Worker 3 - Practical questions
async def practical_worker(topics):

    prompt = f"""
    Generate 5 real-world application-based
    interview questions based on these topics.

    Include short answers.

    Topics:
    {topics}
    """

    return await call_llm(prompt)


# STEP 5: Central Orchestrator
async def orchestrator(goal):

    print("\n[Orchestrator] Understanding the goal...")

    topics = await topic_planner(goal)

    print("\n[Orchestrator] Topics identified:")
    print(topics)

    print("\n[Orchestrator] Distributing tasks to workers...")

    theory, coding, practical = await asyncio.gather(
        theory_worker(topics),
        coding_worker(topics),
        practical_worker(topics)
    )

    print("\n[Orchestrator] All workers completed.")

    print("\n[Orchestrator] Combining results...")

    final_prompt = f"""
    You are an interview preparation assistant.

    Create a structured preparation plan using
    the following outputs.

    THEORY QUESTIONS:
    {theory}

    CODING QUESTIONS:
    {coding}

    PRACTICAL QUESTIONS:
    {practical}

    Organize them into a useful interview
    preparation document.
    """

    final_result = await call_llm(final_prompt)

    return final_result


async def main():

    print("===== AI INTERVIEW PREPARATION ASSISTANT =====")

    goal = input("\nEnter your preparation goal: ")

    if not goal.strip():
        print("Please enter a valid goal.")
        return

    result = await orchestrator(goal)

    print("\n========== FINAL PREPARATION PLAN ==========")
    print(result)

    with open("interview_plan.txt", "w", encoding="utf-8") as file:
        file.write(result)

    print("\nPlan saved to interview_plan.txt")


if __name__ == "__main__":
    asyncio.run(main())
