package nb

// ConfusionMatrix returns counts[actual][predicted].
func ConfusionMatrix(yTrue, yPred []int, nClasses int) [][]int {
	cm := make([][]int, nClasses)
	for i := range cm {
		cm[i] = make([]int, nClasses)
	}
	for i := range yTrue {
		cm[yTrue[i]][yPred[i]]++
	}
	return cm
}

// Accuracy is the fraction of correct predictions.
func Accuracy(yTrue, yPred []int) float64 {
	if len(yTrue) == 0 {
		return 0
	}
	correct := 0
	for i := range yTrue {
		if yTrue[i] == yPred[i] {
			correct++
		}
	}
	return float64(correct) / float64(len(yTrue))
}

// PrecisionRecall returns per-class precision and recall.
func PrecisionRecall(cm [][]int) (precision, recall []float64) {
	n := len(cm)
	precision = make([]float64, n)
	recall = make([]float64, n)
	for c := 0; c < n; c++ {
		predTotal, actualTotal := 0, 0
		for i := 0; i < n; i++ {
			predTotal += cm[i][c]
			actualTotal += cm[c][i]
		}
		if predTotal > 0 {
			precision[c] = float64(cm[c][c]) / float64(predTotal)
		}
		if actualTotal > 0 {
			recall[c] = float64(cm[c][c]) / float64(actualTotal)
		}
	}
	return precision, recall
}
