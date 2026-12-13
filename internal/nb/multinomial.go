package nb

import "math"

// MultinomialNB models count features (e.g. word counts in a
// document): P(x | c) proportional to prod_j theta_cj^x_j with
// theta estimated by Laplace (add-alpha) smoothing:
// theta_cj = (count_cj + alpha) / (total_c + alpha * V).
// This is the classic text-classification model of
// McCallum & Nigam (1998).
type MultinomialNB struct {
	NClasses int
	Alpha    float64
	LogPrior []float64
	LogTheta [][]float64 // [class][feature]
}

// NewMultinomialNB creates a model with Laplace alpha (default 1).
func NewMultinomialNB(nClasses int, alpha float64) *MultinomialNB {
	if alpha <= 0 {
		alpha = 1
	}
	return &MultinomialNB{NClasses: nClasses, Alpha: alpha}
}

// Fit estimates smoothed feature probabilities per class.
func (m *MultinomialNB) Fit(X [][]float64, y []int) {
	nFeat := len(X[0])
	m.LogPrior = LogPriors(y, m.NClasses, 0)
	counts := make([][]float64, m.NClasses)
	totals := make([]float64, m.NClasses)
	for c := range counts {
		counts[c] = make([]float64, nFeat)
	}
	for i, x := range X {
		for j, v := range x {
			counts[y[i]][j] += v
			totals[y[i]] += v
		}
	}
	m.LogTheta = make([][]float64, m.NClasses)
	for c := 0; c < m.NClasses; c++ {
		m.LogTheta[c] = make([]float64, nFeat)
		denom := totals[c] + m.Alpha*float64(nFeat)
		for j := range counts[c] {
			m.LogTheta[c][j] = math.Log((counts[c][j] + m.Alpha) / denom)
		}
	}
}

// LogScores returns log P(c) + sum_j x_j * log theta_cj.
func (m *MultinomialNB) LogScores(x []float64) []float64 {
	out := make([]float64, m.NClasses)
	for c := 0; c < m.NClasses; c++ {
		s := m.LogPrior[c]
		for j, v := range x {
			if v != 0 {
				s += v * m.LogTheta[c][j]
			}
		}
		out[c] = s
	}
	return out
}

// Predict returns the most probable class for x.
func (m *MultinomialNB) Predict(x []float64) int { return ArgMax(m.LogScores(x)) }

// PredictProba returns normalized posterior probabilities.
func (m *MultinomialNB) PredictProba(x []float64) []float64 {
	return SoftmaxFromLogScores(m.LogScores(x))
}
