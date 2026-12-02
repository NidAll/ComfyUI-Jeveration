# Sources and prior art

| source | licence | what to borrow | claim vs reproduced here |
|---|---|---|---|
| [Carol-lyh/Jeveration](https://github.com/Carol-lyh/Jeveration) @ cf74be3 | Apache-2.0 | model, prompts, random state, dense assembly, decoders | reference code; read, not run here |
| [arXiv 2611.24738](https://arxiv.org/abs/2611.24738) | arXiv | metrics: GenEval 0.74, NYUv2 mIoU 67.7, 78 ms on H200 | claimed |
| [messerschmit666/Jeveration_ComfyUI](https://huggingface.co/messerschmit666/Jeveration_ComfyUI) | Apache-2.0 | fp32 LoRA merge before rounding; sinusoid order caveat; T2I-only core patch | int8 ConvRot code KL ≤ 0.09: claimed |
| [Meshwa/Jeveration-GGUF](https://huggingface.co/Meshwa/Jeveration-GGUF) | Apache-2.0 | two-pass prefix/decision forward; code-KL quant table; imatrix needs the real forward | Q4_K_M KL 0.085, Q8_0 0.014: claimed |
| [linoyts/Jeveration-int8-ONNX](https://huggingface.co/linoyts/Jeveration-int8-ONNX) | Apache-2.0 | weight-only int8 block 32 keeps 92–96 % codes | claimed |
