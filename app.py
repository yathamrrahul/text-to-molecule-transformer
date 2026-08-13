"""Gradio demo: English description -> molecular structure."""

import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw, rdMolDescriptors
import gradio as gr

from model.transformer import Transformer
from model.tokenizers import SPECIAL_TOKENS, PAD
from model.generate import generate_beam

RDLogger.DisableLog("rdApp.*")

device = torch.device("cpu")
ckpt = torch.load("deploy.pt", map_location=device, weights_only=False)

src_itos, tgt_itos = ckpt["src_itos"], ckpt["tgt_itos"]
src_stoi = {w: i for i, w in enumerate(src_itos)}
tgt_stoi = {t: i for i, t in enumerate(tgt_itos)}
cfg = ckpt["config"]

model = Transformer(
    src_vocab=len(src_itos),
    tgt_vocab=len(tgt_itos),
    d_model=cfg["d_model"],
    n_heads=cfg["n_heads"],
    d_ff=cfg["d_ff"],
    n_layers=cfg["n_layers"],
    dropout=0.0,
    max_len=cfg["max_len"],
    pad_idx=0,
).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()


def predict(description, beam_size):
    if not description.strip():
        return None, "Enter a description.", ""

    smi = generate_beam(
        model, description, src_stoi, tgt_stoi, tgt_itos,
        device, beam_size=int(beam_size),
    )

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None, f"`{smi}`", "RDKit could not parse this output."

    img = Draw.MolToImage(mol, size=(500, 400))
    formula = rdMolDescriptors.CalcMolFormula(mol)
    info = (
        f"**Formula:** {formula}  \n"
        f"**Atoms:** {mol.GetNumAtoms()}  \n"
        f"**Rings:** {rdMolDescriptors.CalcNumRings(mol)}"
    )
    return img, f"`{smi}`", info


EXAMPLES = [
    ["The molecule is a compound comprising a benzene ring core carrying a carboxylic acid substituent. It has a role as an antimicrobial food preservative, an EC 3.1.1.3 (triacylglycerol lipase) inhibitor, an EC 1.13.11.33 (arachidonate 15-lipoxygenase) inhibitor, a plant metabolite, a human xenobiotic metabolite, an algal metabolite and a drug allergen. It is a conjugate acid of a benzoate.", 5],
    ["The molecule is a dihydroxy monocarboxylic acid that is 10-hydroxydecanoic acid in which the pro-R hydrogen beta to the carboxy group is replaced by a hydroxy group. It is an omega-hydroxy fatty acid, a dihydroxy monocarboxylic acid, a medium-chain fatty acid and a (3R)-3-hydroxy fatty acid. It derives from a 10-hydroxycapric acid.", 5],
    ["The molecule is a fatty acid amide resulting from the formal condensation of the carboxy group of octadecanoic acid with the amino group of glycine. It has a role as a human metabolite. It is a N-acylglycine 18:0 and a fatty amide. It derives from an octadecanoic acid. It is a conjugate acid of a N-octadecanoylglycinate.", 5],
    ["The molecule is the D-enantiomer of glucitol (also known as D-sorbitol). It has a role as a sweetening agent, a laxative, a metabolite, a cathartic, a human metabolite, a food humectant, a Saccharomyces cerevisiae metabolite, an Escherichia coli metabolite and a mouse metabolite. It is an enantiomer of a L-glucitol.", 5],
    ["The molecule is a branched amino tetrasaccharide consisting of N-acetyl-beta-D-glucosamine having two alpha-L-fucosyl residues at the 3- and 6-positions.", 5],
]

DESCRIPTION = """
An encoder-decoder transformer built from scratch in PyTorch — attention,
masking, and positional encoding implemented directly rather than using
`nn.MultiheadAttention`.

Trained on ChEBI-20 (26,407 molecule-description pairs) with 5x SMILES
augmentation. 8.6M parameters, ~6 hours on a laptop GPU.

**Test results** (n=300, beam k=5): validity 0.947, MACCS Tanimoto 0.767,
exact match 0.030.

The model is strong at identifying which chemical fragments a description
implies, and weaker at how they connect. Of seven test molecules scoring a
perfect MACCS fingerprint match, only three were actually the correct
molecule — fingerprint metrics are largely blind to connectivity.

The last example below is one such case: every substructure correct, the
glycosidic linkages wrong.
"""

with gr.Blocks(title="Text to Molecule") as demo:
    gr.Markdown("# Text to Molecule")
    gr.Markdown(DESCRIPTION)

    with gr.Row():
        with gr.Column():
            desc_in = gr.Textbox(
                label="Chemical description",
                placeholder="The molecule is a ...",
                lines=4,
            )
            beam_in = gr.Slider(1, 10, value=5, step=1, label="Beam size")
            go = gr.Button("Generate", variant="primary")

        with gr.Column():
            img_out = gr.Image(label="Structure", type="pil")
            smi_out = gr.Markdown(label="SMILES")
            info_out = gr.Markdown()

    gr.Examples(examples=EXAMPLES, inputs=[desc_in, beam_in])

    go.click(predict, [desc_in, beam_in], [img_out, smi_out, info_out])
    desc_in.submit(predict, [desc_in, beam_in], [img_out, smi_out, info_out])

if __name__ == "__main__":
    demo.launch()