# Urdu GPT from Scratch

A character-level GPT trained from scratch on classical Urdu prose. It started from Andrej Karpathy's nanoGPT lecture code and grew into a controlled ablation study and a retrieval-augmented Q&A model.

## Highlights

- **60+ seeded ablation runs** under one fixed evaluation protocol (character-level train/val split, full-val-set loss, bits per character), with 2–3 seeds per change.
- **RoPE** is the clearest win (−0.016 val loss across all seeds). RMSNorm and nanoGPT init help slightly. GELU and weight tying are neutral, and SwiGLU hurts (it overfits sooner).
- **A smaller model generalises better on ~1M characters:** with RoPE + RMSNorm, 6 layers and width 192, the model reaches val loss **1.4542** (2.098 bpc) against 1.5048 for the 10.8M baseline, with **4x fewer parameters (10.8M → 2.7M)**.
- **Retrieval Q&A:** BM25 passages are placed in the prompt, and a pointer/copy head lifts answer-word F1 from 0.096 (no retrieval) to **0.165** on 886 unseen questions. That is still below a simple extractive BM25 baseline (0.202); the full analysis is in [RAG_RESULTS](experiments/RAG_RESULTS.md).

![val loss vs params](experiments/plots/phase2_val_vs_params.png)

## Repository layout

```
shakespeare/     original lecture code: bigram.py, gpt.py, gpt.ipynb (tiny Shakespeare)
urdu/            gpt_urdu.ipynb (Urdu pretraining), finetune_qa_v2.ipynb (Q&A fine-tuning)
experiments/     train.py (one flag per architecture choice), rag.py (retrieval Q&A with an in-house BM25),
                 phase scripts, RESULTS.md, RAG_RESULTS.md, RESEARCH_NOTES.md, runs/*.json, logs/, plots/
data/            all text data (table below)
plots/           notebook loss curves
checkpoints/     trained models, not tracked by git
```

| file in `data/` | what it is | used by |
|---|---|---|
| `urdu_books_pretrain.txt` | *Aab-e-Hayat* (Muhammad Husain Azad) + *Bagh-o-Bahar* (Mir Amman), ~1.1M characters; also defines the vocabulary | pretraining, fine-tuning |
| `urdu_qa_train.txt` | 7,920 Q&A pairs | Q&A fine-tuning |
| `urdu_qa_val.txt` | 886 Q&A pairs, never seen in training in any wording | Q&A test |
| `urdu_qa_original.txt` | the original 2,400 Q&A pairs (source of the two files above) | - |
| `shakespeare_pretrain.txt` | tiny Shakespeare | lecture code |
| `shakespeare_generated_sample.txt` | sample output of the Shakespeare model | - |

## Reproduce

```bash
pip install torch numpy matplotlib   # Python 3.10+, CUDA GPU
python experiments/train.py --run r00_baseline --note "baseline"          # 10.8M baseline
python experiments/train.py --run best --note "RoPE+RMSNorm 2.7M" --pos rope --norm rmsnorm \
       --n_layer 6 --n_embd 192 --n_head 3 --max_iters 20000 --patience 6  # 2.7M best model
bash experiments/phase2a.sh   # one-change-at-a-time ablations; phase2b/2c/3a are the later phases
```

Every run appends a row to `experiments/RESULTS.md` and writes its config and loss curve to `experiments/runs/<run>.json`.
Run the notebooks from their own folder; they read `../data/` and `../checkpoints/`.

## Credits

- Base code: [karpathy/ng-video-lecture](https://github.com/karpathy/ng-video-lecture) from the *Neural Networks: Zero to Hero* series. The original history is kept in this repo.
- Both Urdu books are 19th-century works in the public domain.

## License

MIT
