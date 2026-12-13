# Research notes — Naive Bayes from scratch

## The model
Naive Bayes applies Bayes' theorem with the "naive" assumption
that features are conditionally independent given the class:

    P(c | x) proportional to P(c) * prod_j P(x_j | c)

The assumption is usually false, yet the classifier is fast,
needs little data, and often works remarkably well — Zhang (2004)
analyzes why, showing the decision can stay optimal even when
independence is violated, because what matters is the ranking of
posteriors, not their calibration. Murphy's *Machine Learning: A
Probabilistic Perspective* (2012, ch. 3) gives the standard
generative treatment.

## Three event models implemented here
- **Gaussian NB** — continuous features, per-class mean/variance.
  Variance smoothing (adding a fraction of the largest feature
  variance) follows scikit-learn's `GaussianNB`.
- **Multinomial NB** — count features such as word counts;
  McCallum & Nigam (1998) compared it against the multi-variate
  Bernoulli model for text classification and found multinomial
  usually better with larger vocabularies.
- **Bernoulli NB** — binary presence features; absent features
  contribute evidence through (1 - p) terms, unlike multinomial.

## Numerical details
- **Log space**: products of many small probabilities underflow
  double precision; all scoring sums logs and normalizes with
  log-sum-exp.
- **Laplace (add-alpha) smoothing**: unseen feature/class
  combinations get probability alpha/(total + alpha*V) instead of
  zero, which would otherwise veto a class entirely.
- **Priors**: empirical class frequencies.

## Caveats
Posteriors are notoriously overconfident (the independence
assumption double-counts evidence), so treat `PredictProba` as a
ranking score, not a calibrated probability. Correlated features
hurt more than the textbook suggests in some domains; discriminative
models (logistic regression) usually win given enough data.

## Datasets here
Both demo datasets are synthetic and deterministic (seeded):
iris-like Gaussian blobs (3 classes, 4 features) and spam/ham word
counts over a 12-word vocabulary drawn from class-conditional word
distributions. They demonstrate mechanics, not real-world accuracy.

## References
- McCallum A, Nigam K (1998). A comparison of event models for
  Naive Bayes text classification. AAAI-98 Workshop on Learning
  for Text Categorization.
  https://www.cs.cmu.edu/~knigam/papers/multinomial-aaaiws98.pdf
- Zhang H (2004). The optimality of Naive Bayes. FLAIRS 2004.
  https://www.cs.unb.ca/~hzhang/publications/FLAIRS04ZhangH.pdf
- Murphy KP (2012). Machine Learning: A Probabilistic Perspective.
  MIT Press. https://probml.github.io/pml-book/book1.html
- scikit-learn documentation: Naive Bayes.
  https://scikit-learn.org/stable/modules/naive_bayes.html
- Rennie JDM et al. (2003). Tackling the poor assumptions of Naive
  Bayes text classifiers. ICML 2003.
  https://people.csail.mit.edu/jrennie/papers/icml03-nb.pdf
