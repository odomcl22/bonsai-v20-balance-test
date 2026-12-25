# Bonsai V20 Balance · experimental GGUF

A training-free edit of Ternary Bonsai 2.5 for testing how the final feed-forward layer affects answer selection. The release contains the V20 language model and its optional image projector. Created using Bonsai by Prism ML. [Original model card](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)

## Run the test

Use the Prism build of llama.cpp with PTQ1_0 and Prism Hadamard support. The test below uses four CPU threads on Apple Silicon. [Pinned Prism runtime and downloads](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b12368-cefef7c)

Download all four numbered GGUF files into one directory. Pass the **first shard** to the runtime. It opens the other three automatically. The transfer folder also contains the same tensors in one combined file. With llama-completion from the pinned release on your PATH, run from the model directory:

```bash
# Combined copy
bash test-text.sh

# Four-shard download
bash test-text.sh Bonsai-V20-Balance-PTQ1_0-00001-of-00004.gguf
```

The script asks for the sum of 2 and 3. The expected answer is `5`. Set `PRISM_BIN` to the absolute path of the downloaded llama-completion executable if needed. For interactive text, use the pinned release's llama-cli with `-m` and the same model path. For images, supply the accompanying `Bonsai-2.5-V11-mmproj-Q4_1.gguf` with `--mmproj` in Prism's multimodal client.

## What changed

- The V20 checkpoint inherits a compact 64-block dense architecture with 26,266,852,864 stored parameters, variable feed-forward widths and packed ternary weights. The underlying model uses both recurrent and attention blocks.
- Starting from V19, we used earlier activation traces to identify cases where the final layer overturned an answer. We made 30,720 exchanges between signed ternary entries and zeros in the down projection of block 63. This changed 61,440 weights and preserved the scale and signed counts of each affected group. The procedure used direct edits without gradient training or adapters.
- The 5,450,437,280-byte V20 research checkpoint uses a custom 210-byte format for 1,024 weights. This export expands its scale codes to Prism PTQ1_0, which stores 28 bytes per 128 weights. It pads narrower feed-forward matrices with zeros to the 17,408-channel width expected by the published runtime. The tokenizer, active channels and their decoded weights are preserved. The combined language GGUF is **5,946,820,960 bytes**. The separate 314,914,016-byte projector uses Q4_1 for encoder matrices and Q6_K for merger matrices.
- The export source is included as `export_v20.py`. Given the research checkpoint and NumPy, run `python3 export_v20.py Bonsai-V20-Balance.b20 output.gguf`. It verifies the source digest before exporting.

## Local evaluation

These are scores from the original V20 checkpoint study. The first two rows use the same 48 questions with the choices displayed in different orders.

| Measure | Original Bonsai | V19 | V20 Balance |
|---|---:|---:|---:|
| Highest-ranked letter, original order | 16/48 | 18/48 | 20/48 |
| Highest-ranked letter, choices shifted two places | 24/48 | 24/48 | 24/48 |
| Correct short answer, exact completed reply | 4/16 | 4/16 | 4/16 |

The original-order gain was eight percentage points over original Bonsai. All seven changed letter choices from V19 moved to C. Rotating the options erased the advantage. In a later fresh comparison V20 scored 25/48 on short answers against 23/48 for original Bonsai, and both ranked 51/96 rotated choices correctly. Treat the model as an experiment in raw weight editing. The small evaluation and sensitivity to option order limit claims about general reasoning.

## Distribution

Use the numbered files as GitHub **Release assets**. Put README.md, test-text.sh, export_v20.py, LICENSE and NOTICE.txt in the repository. Download the release assets alongside the script for testing. The checksum manifest accompanying each distribution covers that version's files. Run `shasum -a 256 -c SHA256SUMS` from the matching directory.

To reproduce the four uploadable shards from the combined transfer copy with Prism's tools:

```bash
mkdir -p github-release
llama-gguf-split --split-max-size 1500M Bonsai-V20-Balance-PTQ1_0.gguf github-release/Bonsai-V20-Balance-PTQ1_0
```

The model is distributed with the upstream Apache 2.0 license and attribution notice. This is a community modification. [License](LICENSE) · [Upstream notice](NOTICE.txt)

## Export verification

An independent comparison decoded the P210 source and the PTQ1_0 export with their respective native decoders. Across all 851 tensors, every active value matched and every added entry was zero. The exported file contains 629,145,600 zero-padding entries. Source checkpoint SHA-256 is `79768c6a41a8939c9caf0c5c4111ded8384c2291b86771f465c3f15bbbd856ca`.
