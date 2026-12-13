// Package nb implements Naive Bayes classifiers from first
// principles: Gaussian, Multinomial, and Bernoulli variants, all
// scoring in log space to avoid floating-point underflow.
package nb

import "math"

// LogSumExp computes log(sum(exp(xs))) stably.
func LogSumExp(xs []float64) float64 {
	max := math.Inf(-1)
	for _, x := range xs {
		if x > max {
			max = x
		}
	}
	if math.IsInf(max, -1) {
		return max
	}
	sum := 0.0
	for _, x := range xs {
		sum += math.Exp(x - max)
	}
	return max + math.Log(sum)
}

// SoftmaxFromLogScores converts unnormalized log posteriors into
// probabilities that sum to 1.
func SoftmaxFromLogScores(logScores []float64) []float64 {
	lse := LogSumExp(logScores)
	out := make([]float64, len(logScores))
	for i, s := range logScores {
		out[i] = math.Exp(s - lse)
	}
	return out
}

// ArgMax returns the index of the largest value (first on ties).
func ArgMax(xs []float64) int {
	best := 0
	for i := 1; i < len(xs); i++ {
		if xs[i] > xs[best] {
			best = i
		}
	}
	return best
}

// ClassCounts returns per-class sample counts for labels 0..nClasses-1.
func ClassCounts(y []int, nClasses int) []int {
	counts := make([]int, nClasses)
	for _, c := range y {
		counts[c]++
	}
	return counts
}

// LogPriors computes log class priors with optional Laplace
// smoothing alpha (alpha=0 gives empirical frequencies).
func LogPriors(y []int, nClasses int, alpha float64) []float64 {
	counts := ClassCounts(y, nClasses)
	out := make([]float64, nClasses)
	denom := float64(len(y)) + alpha*float64(nClasses)
	for c := range out {
		out[c] = math.Log((float64(counts[c]) + alpha) / denom)
	}
	return out
}
