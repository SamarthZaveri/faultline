"""Phase 4 v2: FaultLine's own code encoder (fine-tuned UniXcoder/CodeBERT, ~125M parameters).

Pipeline: `sites` (code windows around every split / fit / statistic / evaluation site, with the
competition context as a text prefix) -> `dataset` (examples from the hand labels plus injected
faults, train only) -> `train` (torch + transformers, GPU) -> `export` (ONNX, int8) -> `infer`
(onnxruntime on CPU, no torch at scan time). `detectors.learned` turns predictions into findings.

Only the `dl` extra needs torch/transformers; scanning with a trained model needs onnxruntime and
the tokenizer files shipped next to it.
"""
