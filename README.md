*This project has been created as part of the 42 curriculum by iissoufo.*

# call me maybe

## Description

`call me maybe` is a Python tool that translates natural-language requests into structured, type-safe JSON function calls using a small local language model (`Qwen/Qwen3-0.6B`).

Instead of answering a prompt in free text (for example, replying `"5"` to `"What is the sum of 2 and 3?"`), the program selects the appropriate function from a catalogue and extracts its typed arguments:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {
    "a": 2.0,
    "b": 3.0
  }
}
```

Small language models frequently produce malformed JSON or invent parameter names when guided by prompting alone. To guarantee **100% valid, schema-compliant JSON**, this project uses **constrained decoding**: at every generation step, tokens that would violate JSON syntax or the expected parameter types are masked out (`-inf` logits) before selecting the next token.

## Instructions

### Requirements

- Python 3.10+
- [`uv`](https://docs.astral.sh/uv/) package manager
- The `llm_sdk/` directory placed at the root of the repository alongside `src/`

### Installation & Execution

```sh
make install      # Install dependencies (numpy, pydantic, llm-sdk) via uv sync
make run          # Run on default data/input/ files and write data/output/function_calls.json
make debug        # Run under pdb with --debug enabled
make lint         # Run flake8 and mypy with project flags
make clean        # Remove __pycache__, .mypy_cache, and .pytest_cache
```

You can also run the module directly with custom file paths:

```sh
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json \
  --debug
```

| Flag | Default | Description |
|---|---|---|
| `--functions_definition` | `data/input/functions_definition.json` | Path to the JSON array of available functions |
| `--input` | `data/input/function_calling_tests.json` | Path to the JSON array of input prompts |
| `--output` | `data/output/function_calls.json` | Destination path for generated function calls |
| `--debug` | `False` | Print each chosen token and full tracebacks on unexpected errors |

## Example usage

Running `make run` on the default dataset produces:

```text
Loading model Qwen/Qwen3-0.6B...
Vocabulary ready: 151936 tokens.
[1/11] 'What is the sum of 2 and 3?' -> fn_add_numbers(a=2.0, b=3.0)
[2/11] 'What is the sum of 265 and 345?' -> fn_add_numbers(a=265.0, b=345.0)
[3/11] 'Greet shrek' -> fn_greet(name='shrek')
[4/11] 'Greet john' -> fn_greet(name='john')
[5/11] "Reverse the string 'hello'" -> fn_reverse_string(s='hello')
[6/11] "Reverse the string 'world'" -> fn_reverse_string(s='world')
[7/11] 'What is the square root of 16?' -> fn_get_square_root(a=16.0)
[8/11] 'Calculate the square root of 144' -> fn_get_square_root(a=144.0)
[9/11] 'Replace all numbers in "Hello 34 I\'m 233 years old" with NUMBERS' -> fn_substitute_string_with_regex(source_string="Hello 34 I'm 233 years old", regex='\\d+', replacement='NUMBERS')
[10/11] "Replace all vowels in 'Programming is fun' with asterisks" -> fn_substitute_string_with_regex(source_string='Programming is fun', regex='[aeiou]', replacement='*')
[11/11] "Substitute the word 'cat' with 'dog' in 'The cat sat on the mat with another cat'" -> fn_substitute_string_with_regex(source_string='The cat sat on the mat with another cat', regex='cat', replacement='dog')
Loaded 5 function(s) and 11 prompt(s); wrote 11 result(s) to data/output/function_calls.json
  Model calls: <<MODEL_CALLS>>, elapsed: <<ELAPSED>>s
```

## Project Structure

```text
src/
├── __main__.py      # CLI parser (argparse) and top-level error handling
├── constraints.py    # Strict JSON prefix validation and schema-typed parsing
├── errors.py         # Custom exception hierarchy (CallMeMaybeError)
├── io_files.py      # JSON loading, schema validation, and output writing
├── llm.py           # BPE vocabulary decoding and Pydantic wrapper for Small_LLM_Model
├── models.py         # Pydantic models for config, inputs, and outputs
└── pipeline.py      # ChatML prompt formatting and two-step constrained decoding
```

## Algorithm explanation

### 1. Vocabulary Reconstruction (`src/llm.py`)

`Qwen/Qwen3-0.6B` uses byte-level Byte-Pair Encoding (BPE). In `vocab.json`, raw UTF-8 bytes are mapped to printable Unicode characters (for example, a leading space `0x20` is stored as `Ġ`).

At startup, `Vocabulary.build()`:
1. Queries the model once with a warmup token to measure the exact length of the logits vector (`151936`).
2. Inverts GPT-2's `byte_to_unicode()` mapping table to convert every token string back into raw bytes and decodes it as UTF-8.
3. Marks special control tokens (`<|...|>`) and incomplete multi-byte UTF-8 fragments as `None` so they can never be generated inside JSON values.

### 2. Two-Step Constrained Generation (`src/pipeline.py`)

Each prompt is processed in two separate constrained passes using Qwen3's non-thinking ChatML format (`<think>\n\n</think>\n\n`):

1. **Function Selection (`select_function`)**:
   - The prompt lists the signature and description of every available function, ending the assistant turn with an opening quote `"`.
   - At each step, `_pick_next_token()` filters the vocabulary so only tokens that keep the generated string a valid prefix of at least one `"<function_name>"` target are allowed.
   - Generation stops once a complete quoted function name is formed.

2. **Argument Extraction (`extract_arguments`)**:
   - Knowing the exact chosen function schema, a second prompt asks the model to generate the JSON arguments object.
   - Only the opening of the object, `{"param_1":`, is injected deterministically into the token context. Everything after it is still generated by the model: the values, the following keys (`, "param_2":`) and the closing `}`. The mask leaves almost no freedom on those separator tokens (they can only spell the key exactly as written in the schema), but each of them is still one model call.
   - For each parameter value, `check_field()` validates the growing field `' <value>'` followed by the expected delimiter (`', "next_param":'` or `'}'`).
   - Because a single BPE token can close one value and start the next key (e.g., `", "` or `": "`), `check_field()` detects when `next_sep` is completely matched and returns any trailing space as a `carry` string passed directly into the next parameter.

### 3. Strict JSON Suffix-Completion Validation (`src/constraints.py`)

Rather than maintaining custom state machines or regular expressions, `constraints.py` delegates RFC 8259 compliance directly to Python's `json.loads()` via `_parse_strict()` (which rejects leading or trailing whitespace):

- **`boolean`**: Checks exact membership in `("true", "false")` when complete, or prefix matching against `"true"` and `"false"` while typing.
- **`integer`**: Allows a lone `"-"` while incomplete, and otherwise verifies `type(_parse_strict(raw)) is int` (within a 32-character bound).
- **`number`**: Tests `raw` (when complete) or `(raw, raw + "0")` (when incomplete, allowing unfinished decimals or exponents like `"1."` or `"1e+"` to complete into `"1.0"` or `"1e+0"`), verifying a finite `int` or `float` (within a 32-character bound).
- **`string`**: Checks that `raw` starts with `"` and probes completion suffixes `('"', 'n"', '0000"', '000"', '00"', '0"')` with `_parse_strict()`, validating open strings, trailing backslashes (`\`), and partial Unicode escapes (`\uXXXX`) up to 256 content characters.

### 4. Logit Masking

In `_pick_next_token()`, a boolean mask is built across the vocabulary for the current prefix. Disallowed tokens have their logit set to `-np.inf`, and `np.argmax` greedily selects the highest-probability valid token.

## Design decisions

- **Two-step pipeline instead of single-pass JSON generation**: Separating function selection from argument extraction keeps the extraction prompt short and focused on a single schema. Because `llm_sdk` runs full forward passes without a key-value cache, shorter contexts directly reduce inference time.
- **Suffix probing with `json.loads` over custom automata**: Probing partial prefixes by appending minimal valid JSON suffixes to `_parse_strict()` guarantees strict RFC 8259 compliance (including escape sequences, control character rejection, and finite numeric bounds) in ~60 lines of self-contained Python.
- **Unforced space after colons**: The injected prefix stops right after the colon of the first key (`{"param_1":`), and later keys are generated under the mask up to their colon, so the model always generates the leading space of a value itself. This preserves natural BPE token boundaries such as `' -'` for negative numbers or `' "'` for strings.
- **Generic few-shot examples**: `EXTRACTION_EXAMPLES` uses a fictitious function (`fn_replace`) absent from `functions_definition.json` so prompt engineering generalizes to unseen evaluation schemas without hardcoding.
- **Prompt injection protection**: `_encode_safe()` splits input strings after every `<` character before tokenization so user requests containing literal `<|im_end|>` markers cannot prematurely close chat turns.
- **Graceful error isolation**: Input errors raise descriptive `CallMeMaybeError` exceptions with file paths and line/index locations, while per-prompt runtime failures are logged to `stderr` without aborting the remaining prompts.

## Performance analysis

Measured on the 11-prompt evaluation set (`data/input/`) with `make run`:

- **Reliability**: **100% (11/11)** valid, parseable JSON outputs matching the target schema types (`float` for `number`, `str` for `string`).
- **Accuracy**: **100% (11/11)** correct function selection and accurate argument extraction across arithmetic, string manipulation, and regex tasks.
- **Speed**: **<<ELAPSED>> seconds** total for the 11 prompts (**<<MODEL_CALLS>>** model calls, each one a forward pass) on <<HARDWARE>>, to be compared with the 300-second (5-minute) limit. Two costs dominate: one full forward pass per generated token, because `llm_sdk` exposes no key-value cache, and building the mask in pure Python over the whole vocabulary (about 152k tokens) at every step. Both grow linearly with the number of prompts.

## Challenges faced

- **Multi-byte UTF-8 token fragments & logits size mismatch**: The model outputs `151936` logits while `vocab.json` defines `151643` entries, and some BPE tokens represent partial UTF-8 byte sequences. Measuring logits size at startup and filtering out non-decodable tokens prevented `UnicodeDecodeError` and out-of-bounds indexing.
- **Validating incomplete JSON tokens**: Mid-generation tokens can leave a string ending on a single backslash (`"abc\`) or a partial Unicode escape (`"abc\u00`), or leave a number ending on a decimal point (`12.`). Probing candidate suffixes (`'n"'`, `'0000"'`, `'0"'`, etc.) with `_parse_strict()` solved partial prefix validation cleanly without writing a custom lexer.
- **Negative numbers and BPE token merges**: Forcing a standalone space token after `:` caused Qwen3's tokenizer to split `": -3"` unnaturally, leading the model to drop minus signs. Leaving the space after `:` under model control allowed natural tokens like `' -'` to be selected reliably.
- **Cross-token field separators**: BPE tokens frequently span punctuation boundaries (such as `", "` closing a string and starting the next parameter). Handling separator prefixes and carrying over trailing spaces in `check_field()` avoided duplicate keys or missing spaces between parameters.
- **Regex extraction with a 0.6B model**: Without examples, `Qwen3-0.6B` tended to copy descriptive words (like `"vowels"`) instead of regex patterns. Adding two compact few-shot turns on a fictitious function (`fn_replace`) resolved this cleanly.

## Known limitations

- Only the parameter types `string`, `number`, `integer` and `boolean` are supported. A function that declares another type is skipped with a warning on `stderr`.
- An `enum` (list of allowed values) in a parameter definition is not enforced: only the type is constrained.
- Tokens that are only a fragment of a multi-byte UTF-8 character are never allowed (see section 1). A rare character that the tokenizer splits into several byte-level tokens (for example some emoji or non-Latin characters) may therefore not be reproducible inside a string value.
- A prompt that fails is reported on `stderr` and is omitted from the output file, because the output format has no place for an error entry.

## Testing strategy

- **End-to-end dataset validation**: Verified all 11 prompts in `data/input/function_calling_tests.json` against `data/input/functions_definition.json`, checking JSON validity, exact output keys (`prompt`, `name`, `parameters`), Python runtime types, and total runtime (< 300s).
- **Edge-case checks**: Tested missing files, malformed JSON, invalid UTF-8, duplicate function names, functions with unsupported parameter types (skipped with a warning on `stderr`), negative numbers, escaped quotes/backslashes/Unicode escapes inside strings, and prompts containing `<|im_end|>`.
- **Static analysis**: Verified code style and strict static typing via `make lint` (`flake8` and `mypy` with `--warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs`).

## Resources

- [Qwen/Qwen3-0.6B on Hugging Face](https://huggingface.co/Qwen/Qwen3-0.6B) — Model architecture and ChatML template specification.
- [RFC 8259 — The JavaScript Object Notation (JSON) Data Interchange Format](https://www.rfc-editor.org/rfc/rfc8259) — Syntax rules for JSON numbers, strings, and escapes.
- [OpenAI GPT-2 `encoder.py`](https://github.com/openai/gpt-2/blob/master/src/encoder.py) — Reference `bytes_to_unicode` mapping for byte-level BPE vocabularies.
- Willard & Louf, [*Efficient Guided Generation for Large Language Models*](https://arxiv.org/abs/2307.09702) (2023) — Theoretical background on logit masking and constrained decoding.
- [Pydantic v2 Documentation](https://docs.pydantic.dev/) & [NumPy Documentation](https://numpy.org/doc/)

### How AI was used
- **Debugging & edge cases**: AI helped diagnose separator duplication across multi-parameter JSON objects (`check_field` carry-over logic) and BPE space-merging behavior.
