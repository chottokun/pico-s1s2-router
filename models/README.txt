PicoIntent-JA-90 (90,912 params, 1024-dim, SentencePiece Unigram vocab=3,072)
- pico_intent_ja_90.safetensors : PyTorch / SafeTensors weights (~358 KiB / 366,216 bytes)
- pico_intent_ja_sp.model       : SentencePiece tokenizer (~277 KiB / 283,239 bytes)
- pico_intent_ja_90_general_fp32.onnx : General distilled ONNX Runtime FP32 model (~647 KiB / 662,414 bytes)
- PROVENANCE.json                : Artifact provenance and training metadata
- SHA256SUMS.txt                 : SHA-256 checksums for integrity verification

Provenance: Independently pretrained on JA Wikipedia (60k sentences, MLM) & distilled from
cl-nagoya/ruri-v3-310m on JSNLI, inspired by NeuML's English Atto architecture.
Bundled directly in ./models/ (CC BY-SA 4.0; see ./models/LICENSE-WEIGHTS.txt).
