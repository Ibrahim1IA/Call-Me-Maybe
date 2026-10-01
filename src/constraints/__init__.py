"""Grammar pieces: they decide which text keeps the output valid.

This package never imports src.llm nor src.decoding: validity does not
depend on the model, and every piece can be tested without it.
"""
