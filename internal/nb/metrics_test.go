package nb

import (
	"math"
	"testing"
)

func TestConfusionAndAccuracy(t *testing.T) {
	yTrue := []int{0, 0, 1, 1, 1}
	yPred := []int{0, 1, 1, 1, 0}
	cm := ConfusionMatrix(yTrue, yPred, 2)
	want := [][]int{{1, 1}, {1, 2}}
	for i := range want {
		for j := range want[i] {
			if cm[i][j] != want[i][j] {
				t.Fatalf("cm %v want %v", cm, want)
			}
		}
	}
	if math.Abs(Accuracy(yTrue, yPred)-0.6) > 1e-12 {
		t.Fatalf("accuracy %v", Accuracy(yTrue, yPred))
	}
	prec, rec := PrecisionRecall(cm)
	// class0: precision 1/2, recall 1/2; class1: precision 2/3, recall 2/3.
	if math.Abs(prec[0]-0.5) > 1e-12 || math.Abs(rec[1]-2.0/3.0) > 1e-12 {
		t.Fatalf("prec %v rec %v", prec, rec)
	}
}

func TestLogSumExpStability(t *testing.T) {
	// Naive exp(1000) overflows; log-sum-exp must not.
	got := LogSumExp([]float64{1000, 1000})
	want := 1000 + math.Log(2)
	if math.Abs(got-want) > 1e-9 {
		t.Fatalf("lse %v want %v", got, want)
	}
	p := SoftmaxFromLogScores([]float64{1000, 999})
	if math.Abs(p[0]+p[1]-1) > 1e-12 || p[0] <= p[1] {
		t.Fatalf("softmax %v", p)
	}
}

func TestSplitDeterministicAndSized(t *testing.T) {
	X, y := GaussianBlobs(50, 3)
	xTr, xTe, yTr, yTe := Split(X, y, 0.3, 7)
	if len(xTe) != 45 || len(xTr) != 105 || len(yTe) != 45 || len(yTr) != 105 {
		t.Fatalf("split sizes train %d test %d", len(xTr), len(xTe))
	}
	_, xTe2, _, _ := Split(X, y, 0.3, 7)
	if xTe[0][0] != xTe2[0][0] {
		t.Fatal("split not deterministic for same seed")
	}
}

func TestLogPriors(t *testing.T) {
	// 3 of class 0, 1 of class 1, no smoothing.
	lp := LogPriors([]int{0, 0, 0, 1}, 2, 0)
	if math.Abs(math.Exp(lp[0])-0.75) > 1e-12 || math.Abs(math.Exp(lp[1])-0.25) > 1e-12 {
		t.Fatalf("priors %v", lp)
	}
}
