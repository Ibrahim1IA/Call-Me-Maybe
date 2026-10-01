"""Step 1: probe the SDK before writing src/llm (throwaway script).

Run with: uv run python -m scripts.explore_sdk

Answer these questions and write the answers down:
1. Length of a logits vector vs number of entries in the vocab file.
2. Type and shape of what encode returns.
3. Time of one logits call at about 50, 200 and 500 tokens.
4. Ids of the chat markers and thinking tags: one id each?
5. How spaces and newlines look in the vocab file.
6. Which other files sit next to the vocab file.
7. Does concatenating token texts rebuild a sentence with accents and
   an emoji exactly?
"""


def main() -> None:
    """Run the probes and print the answers."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
