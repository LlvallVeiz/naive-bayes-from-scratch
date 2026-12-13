package nb

import "math"

// BernoulliNB models binary presence/absence features:
// P(x | c) = prod_j p_cj^x_j (1-p_cj)^(1-x_j), with p estimated by
// Laplace smoothing. Unlike the multinomial model, absent features
// also contribute evidence.
type BernoulliNB struct {
	NClasses int
	Alpha    float64
	LogPrior []float64
	LogP     [][]float64 // log p_cj
	Log1mP   [][]float64 // log (1 - p_cj)
}

// NewBernoulliNB creates a model with Laplace alpha (default 1).
func NewBernoulliNB(nClasses int, alpha float64) *BernoulliNB {
	if alpha <= 0 {
		alpha = 1
	}
	return &BernoulliNB{NClasses: nClasses, Alpha: alpha}
}

// Fit estimates smoothed presence probabilities. Inputs are
// binarized at > 0.
func (m *BernoulliNB) Fit(X [][]float64, y []int) {
	nFeat := len(X[0])
	m.LogPrior = LogPriors(y, m.NClasses, 0)
	counts := ClassCounts(y, m.NClasses)
	present := make([][]float64, m.NClasses)
	for c := range present {
		present[c] = make([]float64, nFeat)
	}
	for i, x := range X {
		for j, v := range x {
			if v > 0 {
				present[y[i]][j]++
			}
		}
	}
	m.LogP = make([][]float64, m.NClasses)
	m.Log1mP = make([][]float64, m.NClasses)
	for c := 0; c < m.NClasses; c++ {
		m.LogP[c] = make([]float64, nFeat)
		m.Log1mP[c] = make([]float64, nFeat)
		for j := range present[c] {
			p := (present[c][j] + m.Alpha) / (float64(counts[c]) + 2*m.Alpha)
			m.LogP[c][j] = math.Log(p)
			m.Log1mP[c][j] = math.Log(1 - p)
		}
	}
}

// LogScores returns log P(c) + sum_j [x_j log p + (1-x_j) log(1-p)].
func (m *BernoulliNB) LogScores(x []float64) []float64 {
	out := make([]float64, m.NClasses)
	for c := 0; c < m.NClasses; c++ {
		s := m.LogPrior[c]
		for j, v := range x {
			if v > 0 {
				s += m.LogP[c][j]
			} else {
				s += m.Log1mP[c][j]
			}
		}
		out[c] = s
	}
	return out
}

// Predict returns the most probable class for x.
func (m *BernoulliNB) Predict(x []float64) int { return ArgMax(m.LogScores(x)) }

// PredictProba returns normalized posterior probabilities.
func (m *BernoulliNB) PredictProba(x []float64) []float64 {
	return SoftmaxFromLogScores(m.LogScores(x))
}
