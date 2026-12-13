# naive-bayes-from-scratch

Gaussian, Multinomial, and Bernoulli Naive Bayes implemented from first principles in Go (standard library only) — no ML library, just Bayes' theorem, the conditional-independence assumption, log-space scoring, and Laplace smoothing. Part of a first-principles machine-learning lab series: the math is the point.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## The idea

```
P(c | x)  proportional to  P(c) * prod_j P(x_j | c)
```

Features are assumed independent given the class ("naive"), which makes training a matter of counting. The three variants differ only in the event model for `P(x_j | c)`:

| Variant | Feature type | Model |
|---|---|---|
| Gaussian | continuous | per-class mean/variance, `N(mu, var)` |
| Multinomial | counts (word counts) | smoothed `theta_cj`, score `sum x_j log theta_cj` |
| Bernoulli | binary presence | `p_cj^x (1-p_cj)^(1-x)` — absence is evidence too |

All scoring is in log space with log-sum-exp normalization, so long documents don't underflow. Laplace (add-alpha) smoothing keeps unseen feature/class pairs from vetoing a class with probability zero.

## Quick start

```bash
go run ./cmd/naive-bayes
go test ./...
```

Requires Go 1.23+. No third-party dependencies.

## Example output (real run, deterministic synthetic data)

Datasets are seeded simulations: iris-like Gaussian blobs (3 classes x 100, 4 features) and spam/ham word counts (2 x 200 documents, 12-word vocabulary), 70/30 train/test split. Full output in `examples/output.txt`.

```
== Gaussian NB (iris-like blobs) ==
test accuracy: 0.9667 (90 samples)
  class0   [36 0 0]  precision 1.000 recall 1.000
  class1   [0 26 1]  precision 0.929 recall 0.963
  class2   [0 2 25]  precision 0.962 recall 0.926

== Multinomial NB (spam/ham word counts) ==
test accuracy: 0.9833 (120 samples)
  ham      [67 0]  precision 0.971 recall 1.000
  spam     [2 51]  precision 1.000 recall 0.962

== Bernoulli NB (word presence) ==
test accuracy: 0.9333 (120 samples)
  ham      [63 4]  precision 0.940 recall 0.940
  spam     [4 49]  precision 0.925 recall 0.925
```

Multinomial beating Bernoulli on word counts (0.9833 vs 0.9333) reproduces the classic McCallum & Nigam (1998) finding on this toy data: counts carry more signal than presence alone.

## Hand-checked posteriors (in tests)

- Gaussian: classes `{-1,1}` vs `{1,3}` (mu 0/2, var 1) give `P(class0 | x=0) = 1/(1+e^-2) = 0.880797`.
- Multinomial: theta `[5/6, 1/6]` vs `[1/6, 5/6]` give `P(class0 | [1,0]) = 5/6`.
- Bernoulli: `p=[0.8,0.4]` vs `[0.2,0.8]` give `P(class0 | [1,0]) = 0.48/0.52 = 0.923077`.

## Project structure

```
cmd/naive-bayes/    demo CLI (all three variants + confusion matrices)
internal/nb/        gaussian.go, multinomial.go, bernoulli.go,
                    metrics.go, dataset.go, nb.go (log-sum-exp, priors)
docs/RESEARCH.md    background and references
examples/output.txt real demo output
```

## Caveats

Naive Bayes posteriors are overconfident — the independence assumption double-counts evidence — so `PredictProba` is a ranking score, not a calibrated probability. Synthetic-data accuracies demonstrate mechanics, not real-world performance. See `docs/RESEARCH.md`.

## References

McCallum & Nigam (1998), Zhang (2004), Murphy (2012), Rennie et al. (2003), scikit-learn Naive Bayes docs — full list in `docs/RESEARCH.md`.

## License

MIT
