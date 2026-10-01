"""Interface shared by every grammar piece."""

from collections.abc import Hashable

from pydantic import BaseModel, ConfigDict


class Piece(BaseModel):
    """One immutable grammar piece, together with its current state.

    A piece is both the rule ("a JSON number of at most N characters")
    and the position inside it ("after '-4.'"). Every transition returns
    a new piece and nothing is ever mutated, so a rejected trial can
    never corrupt the current state. Frozen pydantic models are also
    hashable, which the mask cache needs.

    Pieces read text one character at a time (str), never whole tokens:
    a token boundary is not a grammar boundary.
    """

    model_config = ConfigDict(frozen=True)

    def advance(self, char: str) -> "Piece | None":
        """Consume one character.

        Args:
            char: A single character.

        Returns:
            The new piece, or None if char cannot extend a valid prefix.
        """
        raise NotImplementedError

    def is_complete(self) -> bool:
        """Return True if the text consumed so far is a whole value.

        Example for a number: True after "4", False after "4." or "-".
        """
        raise NotImplementedError

    def forced_text(self) -> str | None:
        """Return the text that must come next, when there is no choice.

        Returns:
            The rest of a fixed segment, or the rest of the only
            remaining candidate name; None as soon as a choice exists.
        """
        raise NotImplementedError

    def closing_text(self) -> str:
        """Return the shortest text that makes this piece complete.

        Used for forced closing when the token budget is exhausted. Must
        be "" when the piece is already complete.
        """
        raise NotImplementedError

    def cache_key(self) -> Hashable:
        """Return what the set of allowed next tokens depends on.

        Two pieces with the same key must allow exactly the same tokens.
        Leave out counters that are far from their limit: "inside a
        string, 3 characters written" and "... 4 characters written"
        should share one key, or the mask cache never hits.
        """
        raise NotImplementedError
