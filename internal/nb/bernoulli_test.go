package nb

import (
	"math"
	"testing"
)

// Hand check: alpha=1.
// Class 0 docs [1,0],[1,0],[1,1] -> p = [(3+1)/5, (1+1)/5] = [0.8, 0.4].
// Class 1 docs [0,1] x3        -> p = [(0+1)/5, (3+1)/5] = [0.2, 0.8].
// Equal priors. x=[1,0]: lik0 = 0.8*(1-0.4)=0.48,
// lik1 = 0.2*(1-0.8)=0.04, P(0|x) = 0.48/0.52 = 0.9230769...
func TestBernoulliHandPosterior(t *testing.T) {
	m := NewBernoulliNB(2, 1)
	m.Fit([][]float64{{1, 0}, {1, 0}, {1, 1}, {0, 1}, {0, 1}, {0, 1}},
		[]int{0, 0, 0, 1, 1, 1})
	p := m.PredictProba([]float64{1, 0})
	want := 0.48 / 0.52
	if math.Abs(p[0]-want) > 1e-9 {
		t.Fatalf("posterior %v want %v", p, want)
	}
}

func TestBernoulliSpamAccuracy(t *testing.T) {
	X, y := WordCounts(200, 42)
	xTr, xTe, yTr, yTe := Split(X, y, 0.3, 7)
	m := NewBernoulliNB(2, 1)
	m.Fit(xTr, yTr)
	var pred []int
	for _, x := range xTe {
		pred = append(pred, m.Predict(x))
	}
	acc := Accuracy(yTe, pred)
	if acc < 0.90 {
		t.Fatalf("bernoulli accuracy %.4f < 0.90", acc)
	}
	t.Logf("bernoulli accuracy %.4f", acc)
}

// Absence is evidence: a doc with only ham words present and all
// spam words absent must lean ham more under Bernoulli than a doc
// where absence carries no signal would suggest.
func TestBernoulliAbsenceEvidence(t *testing.T) {
	X, y := WordCounts(200, 42)
	m := NewBernoulliNB(2, 1)
	m.Fit(X, y)
	doc := make([]float64, len(SpamVocab))
	doc[5] = 1 // only "meeting"
	if m.Predict(doc) != 0 {
		t.Fatal("meeting-only doc should be ham")
	}
}
