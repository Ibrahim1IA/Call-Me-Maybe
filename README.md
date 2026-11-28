*This project has been created as part of the 42 curriculum by <login>.*

# call me maybe

## Description

The program turns natural-language requests into function calls. It
uses two constrained generations:

1. choose one function name from the catalogue;
2. extract its arguments as a JSON object.

The grammar is compiled from the function schema, so the model can only
produce a syntactically valid call. The argument parser converts number
literals to floats, and a small normalization layer handles two common
natural-language regex/replacement forms.

## Instructions

Requirements: Python 3.10+ and `uv`.

```sh
make install
make run
```

`make run` uses these defaults:

```text
--functions_definition data/input/functions_definition.json
--input data/input/function_calling_tests.json
--output data/output/function_calls.json
```

The same command can be run directly with the virtual environment:

```sh
.venv/bin/python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

## Example usage

```sh
make run
```

Excerpt of the final run:

```text
[3/11] 'Greet shrek' -> fn_greet(name='shrek')
[9/11] 'Replace all numbers in "Hello 34 I\'m 233 years old" with NUMBERS'
       -> fn_substitute_string_with_regex(source_string="Hello 34 I'm 233 years old",
                                          regex='\\d+', replacement='NUMBERS')
[10/11] "Replace all vowels in 'Programming is fun' with asterisks"
       -> fn_substitute_string_with_regex(source_string='Programming is fun',
                                          regex='[aeiou]', replacement='*')
Loaded 5 function(s) and 11 prompt(s); wrote 11 result(s)
  Model calls: 95, elapsed: 240.71s
```

## Algorithm explanation

The arguments grammar is a sequence of immutable pieces:

- `FixedText` for JSON keys and separators;
- `NameChoice` for the function name;
- `NumberPiece` for the json.org number automaton;
- `StringPiece` for JSON strings, escapes and length bounds;
- `BooleanPiece` for `true` and `false`.

`SequenceGrammar` consumes one character at a time and may cross a piece
boundary inside a single token. At each decoding step the generator:

1. appends forced text when the grammar has no choice;
2. otherwise gets the model logits;
3. computes the mask of tokens whose whole text the grammar accepts;
4. applies `-inf` to refused tokens and takes a greedy argmax;
5. advances the grammar with the chosen token text.

Every piece has a finite length bound, so every generation ends on its
own. Two fast mask paths avoid constructing a grammar object for every
character of every vocabulary token: one for a string body and one for a
function-name prefix. Tokens that may cross a piece boundary still use
the generic transition.

## Design decisions

- Two separate generations were kept: selecting a function and
  extracting its arguments are different tasks, and the second prompt
  only needs the chosen schema.
- JSON keys are emitted in schema order with canonical spacing, which
  makes the grammar smaller and the output deterministic.
- Decoding is greedy. The mask guarantees validity; it does not try to
  improve the model's ranking.
- A failed prompt is reported and skipped; it never stops the others.
- JSON numbers are converted to Python floats, as required by the
  `number` parameter type.
- Two natural-language forms are normalized after generation: a vowel
  regex written as `aeiou` becomes `[aeiou]`, and an asterisk
  replacement written as `asterisks` becomes `*`.
- `llm_sdk` is used only through its public API and is never modified.

## Performance analysis

Final run on the 11 subject prompts:

- **11 / 11** correct functions and **11 / 11** fully correct calls;
- **240.71 s** of prompt processing (about 4 min 01 s), 4 min 27 s wall
  time including model loading;
- **95 model calls**, or 8.6 calls per prompt;
- about **21.9 s per prompt** on average.

The three substitutions dominate the extraction time: numbers ~56 s,
vowels ~28 s and cat/dog ~41 s in the profiled run. Selection takes
about a quarter of the total and extraction the rest.

Before the final optimizations the same 11 prompts took **582 s**. The
main gains came from:

- a compact selection prompt without redundant rules and examples;
- fast mask paths for string bodies and function names, which removed
  millions of pydantic model constructions per run;
- keeping the model loaded once for the whole run.

The remaining cost is dominated by the SDK's full forward pass at every
step: the SDK has no key/value cache, so each context is recomputed from
scratch.

## Challenges faced

**Tokens that are not text on their own.** Qwen3 uses byte-level BPE:
vocab.json stores each token as raw bytes disguised as printable
characters ("Ġ" is a space, "Ċ" a newline). Some tokens are only a
fragment of a multi-byte UTF-8 character: "👋" is tokenized as
`[61804, 233]`, and neither half decodes on its own. The grammar reads
characters, so it cannot judge half a character.

Decision: such fragments are excluded, like the special tokens and the
ids absent from vocab.json (1 741 excluded ids out of 151 936, of which
1 448 fragments). The cost: a character that exists only as byte
fragments, such as "👋", can never be generated inside a string value;
common accented letters, CJK characters and many emoji ("😀") are whole
tokens and work. The alternative, letting the grammar consume bytes and
wait for a complete character, would have made masking and the
generation loop much more complex for a rare case.
`scripts/explore_sdk.py` checks both levels: ten test sentences rebuild
exactly from token bytes, and from token texts except where a fragment
is involved.

**Measuring before assuming.** The logits vector (151 936 entries) is
longer than vocab.json (151 643 entries), so the vocabulary size is
measured with one logits call at startup. Without a cache in the SDK,
every avoided model call and every context token saved matters. The
final profile showed that masking, not the forward pass, was the first
bottleneck; the dedicated fast paths cut it drastically before spending
time on prompt length.

## Testing strategy

- Unit tests for every piece and for the sequence grammar.
- A random fake model checks 1 000 generations: every result parses,
  matches the schema and stays within its length bound.
- End-to-end tests with a fake backend cover the pipeline.
- Accuracy is measured on the 11 subject prompts with a temporary
  expected-calls file that is not versioned.
- Final checks: `pytest`, `flake8` and `mypy --strict`.

## Resources

- Qwen3 model card and tokenizer files.
- RFC 8259, JSON number and string grammar.
- GPT-2 byte-level BPE encoder reference.
- Pydantic and NumPy documentation.

### How AI was used

