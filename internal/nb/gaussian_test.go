package nb

import (
	"math"
	"testing"
)

// Hand check: class 0 = {-1, 1} -> mu 0, var 1. Class 1 = {1, 3}
// -> mu 2, var 1. Equal priors. At x=0 the log-likelihoods differ
// by (0-2)^2/2 = 2, so P(class0|x=0) = 1/(1+e^-2) = 0.880797...
func TestGaussianHandPosterior(t *testing.T) {
	m := NewGaussianNB(2)
	m.VarSmoothing = 0
	m.Fit([][]float64{{-1}, {1}, {1}, {3}}, []int{0, 0, 1, 1})
	if m.Mean[0][0] != 0 || m.Mean[1][0] != 2 {
		t.Fatalf("means %v %v", m.Mean[0], m.Mean[1])
	}
	if math.Abs(m.Var[0][0]-1) > 1e-12 || math.Abs(m.Var[1][0]-1) > 1e-12 {
		t.Fatalf("vars %v %v", m.Var[0], m.Var[1])
	}
	p := m.PredictProba([]float64{0})
	want := 1 / (1 + math.Exp(-2))
	if math.Abs(p[0]-want) > 1e-9 {
		t.Fatalf("posterior %v want %v", p, want)
	}
	if m.Predict([]float64{0}) != 0 || m.Predict([]float64{2}) != 1 {
		t.Fatal("predictions at class means wrong")
	}
}

func TestGaussianBlobsAccuracy(t *testing.T) {
	X, y := GaussianBlobs(100, 42)
	xTr, xTe, yTr, yTe := Split(X, y, 0.3, 7)
	m := NewGaussianNB(3)
	m.Fit(xTr, yTr)
	var pred []int
	for _, x := range xTe {
		pred = append(pred, m.Predict(x))
	}
	acc := Accuracy(yTe, pred)
	if acc < 0.90 {
		t.Fatalf("gaussian blob accuracy %.4f < 0.90", acc)
	}
	t.Logf("gaussian accuracy %.4f", acc)
}

func TestGaussianPosteriorSumsToOne(t *testing.T) {
	X, y := GaussianBlobs(20, 1)
	m := NewGaussianNB(3)
	m.Fit(X, y)
	p := m.PredictProba(X[0])
	sum := p[0] + p[1] + p[2]
	if math.Abs(sum-1) > 1e-9 {
		t.Fatalf("posterior sum %v", sum)
	}
}
