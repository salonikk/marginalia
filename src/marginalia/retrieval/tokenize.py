import re

# Runs of letters or digits, in any script. Underscores and punctuation split tokens.
_TOKEN = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())
