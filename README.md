*This project has been created as part of the 42 curriculum by <login>.*

# call me maybe

## Description

`call me maybe` turns natural-language requests into typed function
calls with a small language model (Qwen/Qwen3-0.6B). Given
"What is the sum of 2 and 3?" and a catalogue of functions, it does not
answer 5: it outputs

```json
{"prompt": "What is the sum of 2 and 3?", "name": "fn_add_numbers",
 "parameters": {"a": 2.0, "b": 3.0}}
```

Each request goes through two constrained generations:

1. **selection**: the model writes one function name, and can only
   write a name from the catalogue;
2. **extraction**: the model writes the arguments object of that
   function, and can only write JSON that matches its schema.

Constrained decoding makes the output valid by construction: every
result parses and matches the schema, whatever the model "wants" to say.
The model only decides *which* valid output is the best one.

## Instructions

Requirements: Python 3.10+ and [`uv`](https://docs.astral.sh/uv/).
The first run downloads the model weights (about 1.2 GB) from Hugging
Face.

```sh
make install      # uv sync: creates .venv with numpy, pydantic, llm_sdk
make run          # processes data/input/ into data/output/function_calls.json
make debug        # same run under pdb, with --debug (every decoding step)
make test         # pytest
make lint         # flake8 + mypy with the subject's flags
make lint-strict  # flake8 + mypy --strict
make clean        # removes caches
```

The program itself:

```sh
uv run python -m src [--functions_definition FILE] [--input FILE] \
                     [--output FILE] [--debug]
```

| Option | Default |
|---|---|
| `--functions_definition` | `data/input/functions_definition.json` |
| `--input` | `data/input/function_calling_tests.json` |
| `--output` | `data/output/function_calls.json` |
| `--debug` | off: prints each step (forced text, chosen token, the model's top 5 before masking) and full tracebacks |

## Example usage

```sh
uv run python -m src
```

```text
[1/11] 'What is the sum of 2 and 3?' -> fn_add_numbers(a=2.0, b=3.0)
[3/11] 'Greet shrek' -> fn_greet(name='shrek')
[9/11] 'Replace all numbers in "Hello 34 I\'m 233 years old" with NUMBERS'
       -> fn_substitute_string_with_regex(source_string="Hello 34 I'm 233 years old",
                                          regex='\\d+', replacement='NUMBERS')
[10/11] "Replace all vowels in 'Programming is fun' with asterisks"
       -> fn_substitute_string_with_regex(source_string='Programming is fun',
                                          regex='([aeiou])', replacement='*')
Loaded 5 function(s) and 11 prompt(s); wrote 11 result(s) to data/output/function_calls.json
```

With other files, for instance the evaluation set of functions the
project was never tuned on:

```sh
uv run python -m src \
  --functions_definition tests/eval/custom_functions.json \
  --input tests/eval/custom_prompts.json \
  --output data/output/custom_calls.json
uv run python -m scripts.measure_accuracy \
  tests/eval/custom_expected.json data/output/custom_calls.json
```

## Algorithm explanation

### Grammar pieces

The output of each generation is described by a `SequenceGrammar`: a
sequence of small immutable automata (`src/constraints/pieces.py`) that
read **characters**, not tokens:

| Piece | Accepts |
|---|---|
| `FixedText` | a fixed segment: `{"a": `, `, "b": `, `}` |
| `NameChoice` | exactly one name of a closed set (the function names) |
| `NumberPiece` | a JSON number (json.org automaton); `integer` refuses `.` and `e` |
| `StringPiece` | a JSON string, with every RFC 8259 escape, `\uXXXX` included |
| `BooleanPiece` | `true` or `false` |

Every transition returns a new piece, so trying a token can never
corrupt the current state. Every piece has a length bound (256
characters per string, 32 per number, 2 exponent digits), so every
grammar is finite and every generation ends on its own.

The arguments grammar of `fn_add_numbers(a: number, b: number)` is:

```text
FixedText('{"a": ')  NumberPiece  FixedText(', "b": ')  NumberPiece  FixedText('}')
```

`SequenceGrammar.advance_char` tries the current piece first; when it
refuses a character and is complete, the next piece gets it. That is
how a single token such as `3,` can finish a number and start the next
fixed segment.

### Vocabulary

Qwen3 uses byte-level BPE: `vocab.json` (from `get_path_to_vocab_file`)
stores each token as bytes disguised as printable characters (`Ġ` is a
space). `src/llm/vocabulary.py` rebuilds GPT-2's byte table, converts
every token back to its bytes, then to its UTF-8 text. Ids without text
are excluded: special tokens (`<|...|>`), the 293 ids absent from
`vocab.json`, and tokens that are only a fragment of a multi-byte
character.

### Decoding loop

`ConstrainedGenerator.generate` (`src/decoding.py`) repeats until the
grammar is complete:

1. if the grammar has **forced text** (a fixed segment, the opening
   quote of a string, the rest of the only remaining function name), it
   is appended without calling the model;
2. otherwise the model gives the logits of the next token;
3. `MaskComputer` computes the boolean mask of tokens whose **whole
   text** the grammar accepts;
4. refused tokens get `-inf`, and the best remaining token is chosen
   (greedy argmax; an all-false mask raises an error instead of picking
   id 0);
5. the grammar advances with that token's text.

### Making the mask fast

A naive mask tests 151 936 tokens with the grammar at every step. Three
optimizations give exactly the same mask:

- **inside a string**, a token without quote, backslash or control
  character is accepted iff it fits in the remaining length: one
  vectorized numpy expression. Only the ~1 % of tokens containing a
  quote or a backslash go through the grammar;
- **first-character index**: tokens are grouped by their first
  character, and a whole group is skipped when the grammar refuses that
  character (inside a number, only digits, `.`, `e`, `-`, `,` and `}`
  survive);
- **LRU cache per grammar state**: the selection grammar and the
  arguments grammar of a function go through the same states for every
  prompt, so those masks are computed once per run.

`tests/test_mask_fast_paths.py` checks the optimized masks against the
reference definition on every state of a grammar.

### Prompts

Prompts use Qwen3's chat format with thinking disabled. The selection
context lists the catalogue (signature and description of every
function) and ends with an opening quote, where the name grammar takes
over. The extraction context only contains the chosen function,
after three few-shot user/assistant turns that use **fictitious
functions** (`fn_replace_all`, `fn_power`) found in no input file, so
nothing depends on the provided examples (a test checks it).

## Design decisions

- **Two generations instead of one.** Selecting and extracting are
  different tasks; the extraction prompt only needs the chosen schema,
  which keeps it short (the SDK has no key/value cache, so every
  context token is paid at every step).
- **Character-level grammar.** A token boundary is not a grammar
  boundary; reading characters lets one grammar serve any tokenizer.
- **Canonical key order and spacing.** Keys are forced in schema order,
  so the model never spends a call on structure; only the space after
  each colon is left to the model (see "Lost minus signs").
- **Greedy decoding.** The mask guarantees validity; sampling would only
  add randomness.
- **No post-processing of values.** Values are exactly what the model
  wrote under the grammar; the only conversion is JSON `number` to
  Python `float` (`integer` to `int`).
- **Tolerant definitions file.** `description` and `returns` are
  optional and extra keys are ignored. A function whose parameter type
  is not supported (e.g. `array`) is skipped with a warning; the other
  functions still work.
- **Failure policy.** Decoding is greedy, so a retry would produce the
  same text. A prompt that fails is left out of the output and reported
  with its cause; it never stops the other prompts. The output file is
  written atomically (temporary file, then rename).
- **Special markers in requests.** A request containing `<|im_end|>` must
  not close its own chat turn: content from the input files is encoded
  in parts cut after every `<`, so the tokenizer never sees a whole
  marker, while the model still sees the exact characters.
- **`llm_sdk` is used only through its public methods** and is never
  modified. It is the only module that imports torch indirectly.

## Performance analysis

Measured on a 4-core CPU without GPU, with
`scripts/measure_accuracy.py`:

| Evaluation set | Prompts | Correct function | Fully correct call | Processing time |
|---|---|---|---|---|
| Subject prompts (`data/input`) | 11 | 11 / 11 | 10 / 11 identical, 11 / 11 equivalent | 139 s |
| Subject + varied prompts, same functions (`tests/eval/standard_*`) | 31 | 31 / 31 | 29 / 31 identical, 31 / 31 equivalent | 349 s |
| Unseen functions (`tests/eval/custom_*`) | 15 | 15 / 15 | 15 / 15 | 120 s |

Model loading adds about 10 to 15 seconds.

- **Reliability**: 100 % of the outputs are valid JSON and match the
  schema, by construction. `tests/test_generation.py` checks it with a
  model that returns random logits: 1 000 generations, all valid.
- **Speed**: the 11 subject prompts take 139 s (2 min 29 s with model
  loading), about 10 model calls per prompt. An earlier version took
  582 s, then 240 s; the mask optimizations above removed the masking
  cost. The remaining time is the model's forward passes: the SDK has
  no key/value cache and recomputes the whole context at each step, so
  every token of the prompt (few-shot examples included) costs time at
  every step.
- **Accuracy**: the function is always right (57 / 57). "Equivalent"
  counts regexes that differ from the expected text but give the same
  substitution: `([aeiou])` instead of `[aeiouAEIOU]` on
  "Programming is fun" (no uppercase vowel), `\s+` instead of `" "` on
  "a b c". Applying every generated substitution gives the expected
  string. The functions of `tests/eval/custom_functions.json` (integer,
  boolean, three-string and negative-number cases) were never used to
  tune the prompts.

## Challenges faced

- **Tokens that are not text on their own.** Some tokens are only half
  of a multi-byte UTF-8 character ("👋" is `[61804, 233]`). The grammar
  reads characters, so these fragments are excluded (1 448 of them).
  Cost: a character that only exists as fragments cannot be generated;
  accented letters, CJK characters and most emoji are whole tokens and
  work.
- **The logits are longer than the vocabulary.** 151 936 logits for
  151 643 entries in `vocab.json`: the size is measured with one model
  call at startup instead of being assumed.
- **Masking was the first bottleneck**, not the model: testing every
  token with the grammar dominated the run. The vectorized string path,
  the first-character index and the state cache fixed it.
- **Numbers that overflow.** `1e999` is valid JSON but becomes `inf`,
  which JSON cannot store. The exponent is limited to two digits, so it
  cannot happen.
- **Lost minus signs.** "Add 7 and -3" gave `b = 3`. The debug trace
  showed why: the forced segment `{"a": ` ended with a space token,
  while the tokenizer writes `: -3` as `:`, ` -`, `3`. After an isolated
  space token the model is in a state it rarely saw, and `3` beat `-`.
  The space after each colon is now mandatory but left to the model, so
  it merges with the value's first token (` -`, ` "`); every negative
  number in the evaluation sets is now right.
- **Regular expressions from words.** The small model tends to anchor
  patterns (`^[aeiouAEIOU]$`, which matches nothing in a sentence) or
  to copy the text instead of a pattern. Rules alone in the system
  message did not help; few-shot turns (real user/assistant turns, on
  fictitious functions) did, without any value post-processing.

## Testing strategy

- **Unit tests** (`pytest`, 50 tests): every piece and its bounds,
  the sequence grammar (tokens spanning two pieces, forced text), the
  input loaders (missing file, invalid JSON, invalid UTF-8, BOM, wrong
  structure, duplicate names, unsupported types), atomic writing, the
  prompts, the protection against special markers.
- **Validity without the model**: a fake backend with random logits
  runs 1 000 generations; each one parses, matches the schema and stays
  within its length bound.
- **Mask equivalence**: optimized and cached masks are compared with
  the reference definition on every state of a grammar.
- **Accuracy**: `tests/eval/` holds two evaluation sets with expected
  calls, one of them on functions the prompts were never tuned on;
  `scripts/measure_accuracy.py` compares a results file with them.
- **Static checks**: `flake8` and `mypy --strict` pass.

## Resources

- [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-0.6B) and its
  chat template (thinking switch).
- [RFC 8259](https://www.rfc-editor.org/rfc/rfc8259) and
  [json.org](https://www.json.org/): JSON number and string grammar.
- [GPT-2 `encoder.py`](https://github.com/openai/gpt-2/blob/master/src/encoder.py):
  the byte-to-unicode table of byte-level BPE.
- Willard & Louf, [*Efficient Guided Generation for Large Language
  Models*](https://arxiv.org/abs/2307.09702) (2023): constrained
  decoding with automata.
- [Pydantic](https://docs.pydantic.dev/) and
  [NumPy](https://numpy.org/doc/) documentation.

### How AI was used

- **Planning and explanations**: an AI assistant helped split the
  project into steps and explained byte-level BPE and constrained
  decoding; every design choice was then checked against the code and
  tests.
- **Review and fixes**: an AI assistant (Claude) reviewed the finished
  code and its fixes were reviewed and kept by hand: default output
  path, removal of examples tied to the provided functions, bounded
  exponent, tolerant definitions loader, protection against special
  markers, vectorized and cached masks, and the evaluation sets.
- **Not delegated**: understanding the grammar, the decoding loop and
  the measurements; every part of the code can be explained and
  modified live.
