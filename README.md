# Text-to-Molecule Transformer

An encoder-decoder transformer built from scratch in PyTorch that generates
chemical structures from English descriptions.

```
"a compound comprising a benzene ring core carrying a carboxylic acid
 substituent ... a conjugate acid of a benzoate"

                        ↓

                 c1ccccc1C(=O)O
```

![exact match](Exact_match.png)

Scaled dot-product attention, multi-head folding, causal and padding masks,
sinusoidal positional encoding, and layer normalisation are implemented
directly. No `nn.MultiheadAttention`, no `nn.TransformerEncoderLayer`.

## Results

ChEBI-20 test set, beam search (k=5), n=300 random sample.

| | Transformer¹ | MolT5-Base¹ | **This model** |
|---|---|---|---|
| Validity ↑ | 0.906 | 0.772 | **0.947** |
| Exact match ↑ | 0.000 | **0.081** | 0.030 |
| Levenshtein ↓ | 57.66 | 24.46 | **23.46** |
| MACCS Tanimoto ↑ | 0.480 | 0.721 | **0.767** |

¹ Published baselines from Edwards et al. (2022) and subsequent work. The
Transformer baseline's hyperparameters and training budget are not specified
in the source, so this is a comparison to reported numbers rather than a
controlled ablation.

8.6M parameters, trained in ~6 hours on an M-series MacBook GPU.

## Where the model fails

![close match](Close_Match.png)

This tetrasaccharide scores **MACCS 1.000** and is **not** the correct
molecule. Every substructure the fingerprint tests for is present — four
pyranose rings, the acetamido group, the fucose methyls — but the glycosidic
linkages differ.

Of seven test molecules scoring a perfect MACCS match, only three were
actually correct. MACCS is a bag of substructures and is largely blind to
connectivity. The model is strong at identifying *which* fragments a
description implies and weaker at *how they connect*, and the fingerprint
metric rewards exactly the half it does well. Exact match at 0.030 is the
stricter and more honest number.

## Method

| Stage | Detail |
|---|---|
| Data | ChEBI-20, 26,407 / 3,301 / 3,300 splits (Edwards et al.) |
| Filtering | Molecules >160 SMILES tokens dropped (3.4%); descriptions truncated at 96 words |
| SMILES tokenizer | Regex preserving two-letter elements (`Cl`, `Br`) and bracket atoms (`[C@@H]`, `[N+]`) |
| Vocabularies | 4,315 English (min freq 10) / 260 SMILES |
| Architecture | 4 layers, d_model 256, 8 heads, d_ff 1024, pre-norm |
| Training | AdamW 3e-4, batch 32 with length bucketing, 30 epochs |
| Augmentation | 5× random SMILES enumeration (25,521 → 126,736 pairs) |
| Decoding | Beam search k=5, length penalty 1.0 |

### Ablations

| | Validity | Exact | MACCS |
|---|---|---|---|
| Greedy | 0.850 | 0.013 | 0.696 |
| + beam search | 0.910 | 0.013 | 0.692 |
| + 5× augmentation, greedy | 0.917 | 0.023 | 0.741 |
| + 5× augmentation, beam | **0.947** | **0.030** | **0.767** |

![loss curves](augmentation_comparison.png)

Augmentation is the larger effect. Beam search alone raises validity by
fixing syntax but leaves MACCS flat — it produces better-formed versions of
the same wrong molecules. Only after augmentation does beam search improve
MACCS, because the model's probability estimates become well enough
calibrated for search over them to find better candidates.

Length bucketing cut padding from 57% to 0.1% of each batch, roughly halving
epoch time.

## Repository

```
config.py                  hyperparameters, device selection
app.py                     Gradio demo
model/
  attention.py             MultiHeadAttention — serves all three attention modules
  embedding.py             token embedding, sinusoidal positional encoding
  layers.py                feed-forward, encoder layer, decoder layer
  transformer.py           masks, encode, decode, output projection
  tokenizers.py            SMILES regex, English word tokenizer
  generate.py              beam search
01_architecture.ipynb      full walkthrough, tokenizer through deployment
```

The notebook is sectioned to match the transformer computation graph —
§1.2.1.3 in the notebook is §1.2.1.3 on the diagram. The same
`MultiHeadAttention` class serves encoder self-attention, decoder
self-attention, and source-attention; they differ only in what feeds the
query versus the key and value, and which mask applies.

## Setup

```bash
conda create -n chem-transformer python=3.11 -y
conda activate chem-transformer
pip install -r requirements.txt
```

Run the demo locally:

```bash
python app.py          # http://127.0.0.1:7860
```

![demo](gradio_app.png)

ChEBI-20 downloads automatically in §6. Training checkpoints are not
included in the repo.

## Limitations

- Connectivity errors dominate at three or more ring systems
- 3.4% of ChEBI-20 excluded by the length filter
- Metrics computed on a 300-molecule random sample, not the full 3,197
- The English encoder is trained from scratch; the clearest failure cases are
  comprehension failures, so pretrained text embeddings would likely help most

## References

Edwards et al., *Translation between Molecules and Natural Language*, EMNLP 2022.
Edwards et al., *Text2Mol: Cross-Modal Molecule Retrieval with Natural Language Queries*, EMNLP 2021.
Bjerrum, *SMILES Enumeration as Data Augmentation for Neural Network Modeling of Molecules*, 2017.
