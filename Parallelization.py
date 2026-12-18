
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


async def review_analyzer(reviews):

    prompt1 = f"""
    Analyze the sentiment of these customer reviews.

    Classify the overall sentiment as Positive,
    Negative or Neutral.

    Explain your classification.

    Reviews:
    {reviews}
    """

    prompt2 = f"""
    Extract the product features mentioned in these reviews.

    For each feature, identify whether the feedback
    is positive or negative.

    Reviews:
    {reviews}
    """

    prompt3 = f"""
    Analyze these customer reviews and suggest
    5 improvements the product manufacturer should make.

    Reviews:
    {reviews}
    """

    print("\nAnalyzing reviews simultaneously...")

    sentiment, features, suggestions = await asyncio.gather(
        call_llm(prompt1),
        call_llm(prompt2),
        call_llm(prompt3)
    )

    print("\n===== SENTIMENT ANALYSIS =====")
    print(sentiment)

    print("\n===== FEATURE ANALYSIS =====")
    print(features)

    print("\n===== IMPROVEMENT SUGGESTIONS =====")
    print(suggestions)

    return sentiment, features, suggestions


async def main():

    print("===== AI PRODUCT REVIEW ANALYZER =====")

    reviews = input("\nEnter customer reviews: ")

    if not reviews.strip():
        print("Please enter valid reviews.")
        return

    sentiment, features, suggestions = await review_analyzer(reviews)

    with open("review_analysis.txt", "w", encoding="utf-8") as file:

        file.write("SENTIMENT ANALYSIS\n\n")
        file.write(sentiment)

        file.write("\n\nFEATURE ANALYSIS\n\n")
        file.write(features)

        file.write("\n\nIMPROVEMENT SUGGESTIONS\n\n")
        file.write(suggestions)

    print("\nAnalysis saved to review_analysis.txt")


if __name__ == "__main__":
    asyncio.run(main())
