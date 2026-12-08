"""The code encoder loop end to end on a tiny random-init encoder: sites -> examples -> train ->
export -> CPU inference -> learned detector. No download, no GPU; a few seconds."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers import py

from faultline.eval.labels import CompetitionLabel, Issue, NotebookLabel
from faultline.eval.notebooks import LabeledNotebook
from faultline.model.dataset import TYPES, augment, build_examples, read_jsonl, write_jsonl
from faultline.model.sites import context_prefix, notebook_sites, site_label_vector

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

LEAKY = """
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
df = pd.read_csv('train.csv')
X, y = df.drop(columns=['y']), df['y']
X = StandardScaler().fit_transform(X)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2)
model = LogisticRegression().fit(X_tr, y_tr)
print(model.score(X_te, y_te))
"""
CLEAN = """
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
df = pd.read_csv('train.csv')
X, y = df.drop(columns=['y']), df['y']
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y)
model = LogisticRegression().fit(X_tr, y_tr)
print(model.score(X_te, y_te))
"""
PREP = "data.leakage.preprocessing_before_split"


def comp() -> CompetitionLabel:
    return CompetitionLabel(split_type="random", task="binary", metric="auc", stratify=True, reason="r")


def labeled(code: str, issues: list[Issue], competition: str, name: str) -> LabeledNotebook:
    return LabeledNotebook(
        competition, f"{name}/nb.py", py(code), NotebookLabel(validation="random", issues=issues), comp()
    )


def corpus(n_groups: int = 6) -> list[LabeledNotebook]:
    out = []
    for g in range(n_groups):
        out.append(
            labeled(LEAKY, [Issue(type=PREP, line=8, note="scaler before split")], f"c{g}", f"leaky{g}")
        )
        out.append(labeled(CLEAN, [], f"c{g}", f"clean{g}"))
    return out


def tiny_tokenizer(texts: list[str]):  # type: ignore[no-untyped-def]
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.WordLevelTrainer(special_tokens=["<pad>", "<unk>", "<s>", "</s>"])
    tok.train_from_iterator(texts, trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>", cls_token="<s>", sep_token="</s>"
    )


def test_sites_carry_context_and_site_labels() -> None:
    nb = labeled(LEAKY, [Issue(type=PREP, line=8, note="x")], "c", "n")
    sites = notebook_sites(nb.src, nb.competition_label)
    assert any(s.line == 8 and s.kind == "transform" for s in sites)
    assert all(s.text.startswith(context_prefix(nb.competition_label)) for s in sites)
    assert "<metric:auc>" in sites[0].text and "<stratify>" in sites[0].text
    vec = site_label_vector(sites, [8])
    assert vec[[s.line for s in sites].index(8)] == 1


def test_examples_round_trip_and_augmentation(tmp_path: Path) -> None:
    nbs = corpus(2)
    ex = build_examples(nbs)
    assert ex[0].labels[PREP] == 1 and ex[1].labels[PREP] == 0 and ex[0].rule_pred[PREP] == 1
    extra = augment(nbs, copies=1)
    assert extra and all(e.group in {"c0", "c1"} for e in extra)
    assert any(e.labels["data.leakage.feature_selection_full"] == 1 for e in extra)
    path = tmp_path / "ex.jsonl"
    write_jsonl(ex + extra, path)
    back = read_jsonl(path)
    assert len(back) == len(ex) + len(extra) and back[0].site_labels[PREP] == ex[0].site_labels[PREP]


def test_train_export_infer_loop(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    from transformers import RobertaConfig

    from faultline.detectors.learned import LearnedDetector
    from faultline.model.export import export
    from faultline.model.infer import EncoderModel
    from faultline.model.train import TrainConfig, build_model, evaluate, train

    examples = build_examples(corpus())
    tokenizer = tiny_tokenizer([s.text for e in examples for s in e.sites])
    config = RobertaConfig(
        vocab_size=tokenizer.vocab_size + 8, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=400, pad_token_id=tokenizer.pad_token_id,
    )  # fmt: skip
    model = build_model("tiny", len(TYPES), config=config)
    cfg = TrainConfig(base="tiny", epochs=2, lr=1e-3, batch_notebooks=4, max_tokens=128, fp16=False)
    ckpt = tmp_path / "ckpt"
    result = train(examples, ckpt, cfg, tokenizer=tokenizer, model=model, log=lambda *_: None)
    assert set(result["policies"]) <= {"rules", "model", "either", "both"}
    saved = json.loads((ckpt / "config.json").read_text())
    assert saved["types"] == list(TYPES) and (ckpt / "head.safetensors").exists()
    report = evaluate(examples, ckpt, cfg)
    assert report["examples"] == len(examples) and 0.0 <= report["micro"]["policy"] <= 1.0
    assert report["per_type"][PREP]["rules_f1"] == 1.0  # the rules get the scaler; the policy can't do worse
    assert report["per_type"][PREP]["policy_f1"] >= report["per_type"][PREP]["rules_f1"] - 1e-9

    onnx_dir = tmp_path / "onnx"
    hashes = export(ckpt, onnx_dir, quantize=True)
    assert {"model.onnx", "model.int8.onnx", "tokenizer.json", "config.json"} <= set(hashes)
    enc = EncoderModel.load(onnx_dir)
    preds = enc.predict(examples[0].sites and py(LEAKY) or py(LEAKY), "<split:random>")
    assert {p.type for p in preds} == set(TYPES) and all(0.0 <= p.probability <= 1.0 for p in preds)
    det = LearnedDetector(enc, "<split:random>")
    findings = det.detect(py(LEAKY))
    assert all(f.evidence.rule_id == "model.encoder_v2" for f in findings)
    assert all(enc.policies[f.type] in ("model", "either") for f in findings)

    (onnx_dir / "config.json").write_text("{}", encoding="utf-8")  # tampering is refused
    with pytest.raises(ValueError, match="MANIFEST"):
        EncoderModel.load(onnx_dir)
