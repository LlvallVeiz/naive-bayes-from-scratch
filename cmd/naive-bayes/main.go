// Command naive-bayes runs the three from-scratch Naive Bayes
// variants on deterministic synthetic datasets and prints test
// accuracy plus confusion matrices.
package main

import (
	"fmt"

	"github.com/LlvallVeiz/naive-bayes-from-scratch/internal/nb"
)

func report(name string, yTest, yPred []int, nClasses int, labels []string) {
	fmt.Printf("\n== %s ==\n", name)
	fmt.Printf("test accuracy: %.4f (%d samples)\n", nb.Accuracy(yTest, yPred), len(yTest))
	cm := nb.ConfusionMatrix(yTest, yPred, nClasses)
	prec, rec := nb.PrecisionRecall(cm)
	fmt.Println("confusion matrix (rows=actual, cols=predicted):")
	for c := 0; c < nClasses; c++ {
		fmt.Printf("  %-8s %v  precision %.3f recall %.3f\n", labels[c], cm[c], prec[c], rec[c])
	}
}

func main() {
	fmt.Println("Naive Bayes from scratch — Gaussian / Multinomial / Bernoulli")
	fmt.Println("All scoring in log space; Laplace smoothing alpha=1 where applicable.")

	// Gaussian: iris-like blobs, 3 classes x 100, 70/30 split.
	X, y := nb.GaussianBlobs(100, 42)
	xTr, xTe, yTr, yTe := nb.Split(X, y, 0.3, 7)
	gnb := nb.NewGaussianNB(3)
	gnb.Fit(xTr, yTr)
	var pred []int
	for _, x := range xTe {
		pred = append(pred, gnb.Predict(x))
	}
	report("Gaussian NB (iris-like blobs)", yTe, pred, 3, []string{"class0", "class1", "class2"})
	probe := []float64{5.0, 3.4, 1.5, 0.2}
	fmt.Printf("probe %v -> class %d, posterior %v\n", probe, gnb.Predict(probe), round3(gnb.PredictProba(probe)))

	// Multinomial + Bernoulli: spam/ham word counts, 2x200 docs.
	X2, y2 := nb.WordCounts(200, 42)
	xTr2, xTe2, yTr2, yTe2 := nb.Split(X2, y2, 0.3, 7)
	mnb := nb.NewMultinomialNB(2, 1)
	mnb.Fit(xTr2, yTr2)
	pred = pred[:0]
	for _, x := range xTe2 {
		pred = append(pred, mnb.Predict(x))
	}
	report("Multinomial NB (spam/ham word counts)", yTe2, pred, 2, []string{"ham", "spam"})

	bnb := nb.NewBernoulliNB(2, 1)
	bnb.Fit(xTr2, yTr2)
	pred = pred[:0]
	for _, x := range xTe2 {
		pred = append(pred, bnb.Predict(x))
	}
	report("Bernoulli NB (word presence)", yTe2, pred, 2, []string{"ham", "spam"})

	// A hand-readable spammy document: free x2, win, cash, click.
	doc := make([]float64, len(nb.SpamVocab))
	doc[0], doc[1], doc[2], doc[4] = 2, 1, 1, 1
	fmt.Printf("\ndoc {free:2 win:1 cash:1 click:1} -> multinomial class %d posterior %v\n",
		mnb.Predict(doc), round3(mnb.PredictProba(doc)))
}

func round3(xs []float64) []string {
	out := make([]string, len(xs))
	for i, v := range xs {
		out[i] = fmt.Sprintf("%.3f", v)
	}
	return out
}
