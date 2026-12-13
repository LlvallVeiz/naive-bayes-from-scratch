.PHONY: build test vet fmt demo

build:
	go build -o naive-bayes ./cmd/naive-bayes

test:
	go test ./...

vet:
	go vet ./...

fmt:
	gofmt -l .

demo: build
	./naive-bayes
