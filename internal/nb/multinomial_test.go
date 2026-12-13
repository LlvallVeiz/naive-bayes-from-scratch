package nb

import (
	"math"
	"testing"
)

// Hand check: vocab size 2, alpha=1.
// Class 0 docs [3,0],[1,0] -> counts [4,0], theta = [5/6, 1/6].
// Class 1 docs [0,2],[0,2] -> counts [0,4], theta = [1/6, 5/6].
// Equal priors. Doc [1,0]: P(0|doc) = (5/6)/(5/6+1/6) = 5/6.
func TestMultinomialHandPosterior(t *testing.T) {
	m := NewMultinomialNB(2, 1)
	m.Fit([][]float64{{3, 0}, {1, 0}, {0, 2}, {0, 2}}, []int{0, 0, 1, 1})
	if math.Abs(math.Exp(m.LogTheta[0][0])-5.0/6.0) > 1e-12 {
		t.Fatalf("theta00 = %v", math.Exp(m.LogTheta[0][0]))
	}
	p := m.PredictProba([]float64{1, 0})
	if math.Abs(p[0]-5.0/6.0) > 1e-9 {
		t.Fatalf("posterior %v want 5/6", p)
	}
	// Unseen-in-class word still gets smoothed probability, not zero.
	if math.Exp(m.LogTheta[0][1]) <= 0 {
		t.Fatal("smoothing failed: zero probability")
	}
}

func TestMultinomialSpamAccuracy(t *testing.T) {
	X, y := WordCounts(200, 42)
	xTr, xTe, yTr, yTe := Split(X, y, 0.3, 7)
	m := NewMultinomialNB(2, 1)
	m.Fit(xTr, yTr)
	var pred []int
	for _, x := range xTe {
		pred = append(pred, m.Predict(x))
	}
	acc := Accuracy(yTe, pred)
	if acc < 0.95 {
		t.Fatalf("multinomial accuracy %.4f < 0.95", acc)
	}
	t.Logf("multinomial accuracy %.4f", acc)
}
