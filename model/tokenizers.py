"""SMILES and English tokenization."""

import re

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIAL_TOKENS = [PAD, SOS, EOS, UNK]

SMILES_PATTERN = (
    r"(\[[^\]]+\]"
    r"|Br|Cl"
    r"|B|C|N|O|S|P|F|I"
    r"|b|c|n|o|s|p"
    r"|\(|\)"
    r"|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$"
    r"|%[0-9]{2}"
    r"|[0-9])"
)
SMILES_REGEX = re.compile(SMILES_PATTERN)

WORD_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*|[(),;:.\[\]]")


def tokenize_smiles(smiles: str) -> list[str]:
    tokens = SMILES_REGEX.findall(smiles)
    if "".join(tokens) != smiles:
        raise ValueError(f"lossy tokenization of {smiles!r}")
    return tokens


def tokenize_text(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())