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

Step 3 adds the consistency checks of src/llm: the vocabulary built by
Vocabulary.build must rebuild every test sentence, and exclude every
special or textless id.
"""

import statistics
import time
import unicodedata
from pathlib import Path

from src.config import DEFAULT_MODEL_NAME
from src.llm.sdk_backend import SdkBackend
from src.llm.vocabulary import Vocabulary, read_vocab_file
from src.llm.vocabulary import token_string_to_bytes, unicode_to_byte

MARKERS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")

SENTENCES = (
    "What is the sum of 2 and 3?",
    "Réservez une table à l'hôtel Mövenpick, s'il vous plaît.",
    "Ça coûte 12,50 € — très cher !",
    "Greet the user with a smile 😀 and a wave 👋",
    'He said "hello" and left.',
    "Escape this: C:\\Users\\name\\file.txt",
    "First line\nSecond line\n\nAfter a blank line",
    "\tIndented with a tab, then    four spaces.",
    "日本語のテキストと中文混合。",
    "{\"a\": 4.5e-3, \"b\": true, \"name\": \"Zoë\"}",
)


def time_logits(
    backend: SdkBackend, ids: list[int], runs: int = 3
) -> float:
    """Return the median duration of one logits call, in seconds."""
    durations: list[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        backend.next_logits(ids)
        durations.append(time.perf_counter() - start)
    return statistics.median(durations)


def check_markers(backend: SdkBackend, vocab: Vocabulary) -> None:
    """Print the id of each marker and check it is one excluded id."""
    for marker in MARKERS:
        ids = backend.encode(marker)
        single = len(ids) == 1 and ids[0] in vocab.excluded_ids
        status = "OK" if single else "FAIL"
        print(f"  [{status}] {marker!r} -> {ids}")


def check_reconstruction(
    backend: SdkBackend, vocab: Vocabulary, vocab_path: Path
) -> int:
    """Rebuild each sentence from its tokens; return the failure count.

    Two checks per sentence. Bytes: concatenating the raw bytes of the
    tokens must give the sentence, which validates the byte table.
    Text: concatenating Vocabulary.text_of must give it too, unless a
    token is a UTF-8 fragment (excluded on purpose, a documented limit).
    The tokenizer normalizes its input to NFC, so the expected text is
    the NFC form of the sentence, not the sentence itself.
    """
    table = unicode_to_byte()
    token_of_id = {
        token_id: token
        for token, token_id in read_vocab_file(vocab_path).items()
    }
    failures = 0
    for sentence in SENTENCES:
        expected = unicodedata.normalize("NFC", sentence)
        ids = backend.encode(sentence)
        raw = b"".join(
            token_string_to_bytes(token_of_id[token_id], table) or b""
            for token_id in ids
        )
        texts = [vocab.text_of(token_id) for token_id in ids]
        fragments = [i for i, text in zip(ids, texts) if text is None]
        rebuilt = "".join(text for text in texts if text is not None)
        if raw.decode("utf-8", errors="replace") != expected:
            failures += 1
            print(f"  [FAIL] bytes differ: {sentence!r}")
        elif fragments:
            print(f"  [LIMIT] {len(ids):3d} tokens  {sentence!r}")
            print(f"          UTF-8 fragments {fragments}, text gives "
                  f"{rebuilt!r}")
        elif rebuilt != expected:
            failures += 1
            print(f"  [FAIL] text differs: {sentence!r} -> {rebuilt!r}")
        else:
            print(f"  [OK]   {len(ids):3d} tokens  {sentence!r}")
    return failures


def check_exclusions(vocab: Vocabulary, vocab_entries: int) -> None:
    """Every id beyond the vocab file is excluded; count the others."""
    beyond = set(range(vocab_entries, vocab.size))
    fragments = len(vocab.excluded_ids - beyond)
    status = "OK" if beyond <= vocab.excluded_ids else "FAIL"
    print(f"  [{status}] ids {vocab_entries}..{vocab.size - 1} "
          f"({len(beyond)}) all excluded")
    print(f"  excluded in total: {len(vocab.excluded_ids)}, of which "
          f"{fragments} UTF-8 fragments inside the vocab file")


def main() -> None:
    """Run the probes and print the answers."""
    start = time.perf_counter()
    backend = SdkBackend.load(DEFAULT_MODEL_NAME)
    print(f"Loaded in {time.perf_counter() - start:.1f} s")

    vocab_path = Path(backend.vocab_path())
    print(f"Vocab file: {vocab_path}")
    neighbours = sorted(path.name for path in vocab_path.parent.iterdir())
    print(f"Next to it: {neighbours}")

    # The logits size comes from one call on a short input, as at startup.
    logits_size = len(backend.next_logits(backend.encode("Here")))
    vocab_entries = len(read_vocab_file(vocab_path))
    print(f"Logits: {logits_size}, vocab file entries: {vocab_entries}")

    start = time.perf_counter()
    vocab = Vocabulary.build(vocab_path, logits_size)
    print(f"Vocabulary.build: {time.perf_counter() - start:.2f} s")

    print("Special markers:")
    check_markers(backend, vocab)
    print("Exclusions:")
    check_exclusions(vocab, vocab_entries)
    print("Reconstruction:")
    failures = check_reconstruction(backend, vocab, vocab_path)
    print(f"  {len(SENTENCES) - failures}/{len(SENTENCES)} sentences rebuilt")

    text = "The quick brown fox jumps over the lazy dog. " * 100
    all_ids = backend.encode(text)
    print("Logits call time:")
    for n in (50, 200, 500):
        print(f"  {n} tokens: {time_logits(backend, all_ids[:n]):.3f} s")


if __name__ == "__main__":
    main()
