package nb

import "math"

// GaussianNB models each feature within a class as an independent
// Gaussian: P(x_j | c) = N(mu_cj, var_cj). Variance smoothing adds
// VarSmoothing * max(feature variance) to every variance, the same
// trick scikit-learn uses to avoid division by zero.
type GaussianNB struct {
	NClasses     int
	VarSmoothing float64
	LogPrior     []float64
	Mean         [][]float64 // [class][feature]
	Var          [][]float64 // [class][feature]
}

// NewGaussianNB creates a model with default variance smoothing 1e-9.
func NewGaussianNB(nClasses int) *GaussianNB {
	return &GaussianNB{NClasses: nClasses, VarSmoothing: 1e-9}
}

// Fit estimates per-class means and (population) variances.
func (m *GaussianNB) Fit(X [][]float64, y []int) {
	nFeat := len(X[0])
	m.LogPrior = LogPriors(y, m.NClasses, 0)
	m.Mean = make([][]float64, m.NClasses)
	m.Var = make([][]float64, m.NClasses)
	counts := ClassCounts(y, m.NClasses)
	for c := 0; c < m.NClasses; c++ {
		m.Mean[c] = make([]float64, nFeat)
		m.Var[c] = make([]float64, nFeat)
	}
	for i, x := range X {
		for j, v := range x {
			m.Mean[y[i]][j] += v
		}
	}
	for c := 0; c < m.NClasses; c++ {
		for j := range m.Mean[c] {
			m.Mean[c][j] /= float64(counts[c])
		}
	}
	for i, x := range X {
		for j, v := range x {
			d := v - m.Mean[y[i]][j]
			m.Var[y[i]][j] += d * d
		}
	}
	// Global feature variance for smoothing scale.
	globalMean := make([]float64, nFeat)
	for _, x := range X {
		for j, v := range x {
			globalMean[j] += v
		}
	}
	for j := range globalMean {
		globalMean[j] /= float64(len(X))
	}
	maxVar := 0.0
	globalVar := make([]float64, nFeat)
	for _, x := range X {
		for j, v := range x {
			d := v - globalMean[j]
			globalVar[j] += d * d
		}
	}
	for j := range globalVar {
		globalVar[j] /= float64(len(X))
		if globalVar[j] > maxVar {
			maxVar = globalVar[j]
		}
	}
	eps := m.VarSmoothing * maxVar
	for c := 0; c < m.NClasses; c++ {
		for j := range m.Var[c] {
			m.Var[c][j] = m.Var[c][j]/float64(counts[c]) + eps
		}
	}
}

// LogScores returns log P(c) + sum_j log N(x_j; mu_cj, var_cj).
func (m *GaussianNB) LogScores(x []float64) []float64 {
	out := make([]float64, m.NClasses)
	for c := 0; c < m.NClasses; c++ {
		s := m.LogPrior[c]
		for j, v := range x {
			variance := m.Var[c][j]
			d := v - m.Mean[c][j]
			s += -0.5*math.Log(2*math.Pi*variance) - d*d/(2*variance)
		}
		out[c] = s
	}
	return out
}

// Predict returns the most probable class for x.
func (m *GaussianNB) Predict(x []float64) int { return ArgMax(m.LogScores(x)) }

// PredictProba returns normalized posterior probabilities.
func (m *GaussianNB) PredictProba(x []float64) []float64 {
	return SoftmaxFromLogScores(m.LogScores(x))
}
