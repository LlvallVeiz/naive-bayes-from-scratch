package nb

import "math/rand"

// Split shuffles indices deterministically (seeded) and splits
// X/y into train/test with the given test fraction.
func Split(X [][]float64, y []int, testFrac float64, seed int64) (xTrain, xTest [][]float64, yTrain, yTest []int) {
	rng := rand.New(rand.NewSource(seed))
	idx := rng.Perm(len(X))
	nTest := int(float64(len(X)) * testFrac)
	for i, id := range idx {
		if i < nTest {
			xTest = append(xTest, X[id])
			yTest = append(yTest, y[id])
		} else {
			xTrain = append(xTrain, X[id])
			yTrain = append(yTrain, y[id])
		}
	}
	return
}

// GaussianBlobs makes a synthetic 3-class, 4-feature dataset in the
// spirit of Iris: class means separated along the first features,
// unit-ish Gaussian noise. Deterministic for a given seed.
func GaussianBlobs(nPerClass int, seed int64) ([][]float64, []int) {
	rng := rand.New(rand.NewSource(seed))
	means := [][]float64{
		{5.0, 3.4, 1.5, 0.2},
		{5.7, 2.9, 3.8, 1.2},
		{6.3, 3.0, 5.0, 1.8},
	}
	sds := []float64{0.45, 0.40, 0.60, 0.40}
	var X [][]float64
	var y []int
	for c, mu := range means {
		for i := 0; i < nPerClass; i++ {
			row := make([]float64, len(mu))
			for j := range mu {
				row[j] = mu[j] + rng.NormFloat64()*sds[j]
			}
			X = append(X, row)
			y = append(y, c)
		}
	}
	return X, y
}

// SpamVocab is the toy vocabulary for the text datasets.
var SpamVocab = []string{"free", "win", "cash", "prize", "click",
	"meeting", "project", "lunch", "report", "schedule", "offer", "urgent"}

// WordCounts makes synthetic spam(1)/ham(0) documents as word-count
// vectors. Each document draws 8 tokens from a class-conditional
// word distribution (spam leans on the first five words, ham on
// the middle five; "offer"/"urgent" appear in both).
func WordCounts(nPerClass int, seed int64) ([][]float64, []int) {
	rng := rand.New(rand.NewSource(seed))
	probs := [][]float64{
		{0.03, 0.03, 0.03, 0.03, 0.04, 0.16, 0.16, 0.12, 0.16, 0.14, 0.05, 0.05}, // ham
		{0.18, 0.15, 0.15, 0.13, 0.13, 0.03, 0.03, 0.03, 0.03, 0.03, 0.06, 0.05}, // spam
	}
	var X [][]float64
	var y []int
	for c := 0; c < 2; c++ {
		for i := 0; i < nPerClass; i++ {
			row := make([]float64, len(SpamVocab))
			for t := 0; t < 8; t++ {
				r := rng.Float64()
				acc := 0.0
				for j, p := range probs[c] {
					acc += p
					if r < acc {
						row[j]++
						break
					}
				}
			}
			X = append(X, row)
			y = append(y, c)
		}
	}
	return X, y
}
